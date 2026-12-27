from __future__ import annotations

import threading
import time
from dataclasses import dataclass

from ben_assistant.capabilities import CapabilityRegistry, ExecutionContext
from ben_assistant.models import ActionRequest, ActionResult, WorkflowPlan, WorkflowResult
from ben_assistant.response import AssistantResponse, ResponseType


class ResourceLocks:
    def __init__(self) -> None:
        self._locks: dict[str, threading.RLock] = {}
        self._guard = threading.Lock()

    def for_name(self, name: str) -> threading.RLock:
        with self._guard:
            return self._locks.setdefault(name or "none", threading.RLock())


class WorkflowExecutor:
    def __init__(self, registry: CapabilityRegistry, context: ExecutionContext, locks: ResourceLocks | None = None) -> None:
        self.registry = registry
        self.context = context
        self.locks = locks or ResourceLocks()

    def execute(self, plan: WorkflowPlan, cancel_event: threading.Event | None = None) -> WorkflowResult:
        results: list[ActionResult] = []
        for request in plan.actions:
            if cancel_event and cancel_event.is_set():
                return WorkflowResult(plan, results, cancelled=True)
            capability = self.registry.resolve(request.action)
            if capability is None:
                result = ActionResult(False, request.action, error_code="unsupported_action", message=f"Unsupported action: {request.action}")
            else:
                lock = self.locks.for_name(capability.resource_lock)
                started = time.monotonic()
                with lock:
                    result = self.registry.execute(request, self.context)
                result.duration_ms = max(result.duration_ms, (time.monotonic() - started) * 1000.0)
            results.append(result)
            if not result.success and plan.stop_on_failure:
                break
        return WorkflowResult(plan, results)


@dataclass(frozen=True)
class ResponsePolicy:
    style: str = "minimal"
    channel: str = "voice"


class ResponseAggregator:
    def aggregate(self, workflow: WorkflowResult, policy: ResponsePolicy) -> str:
        return self.aggregate_response(workflow, policy).display_text

    def aggregate_response(self, workflow: WorkflowResult, policy: ResponsePolicy) -> AssistantResponse:
        results = workflow.results
        if workflow.cancelled:
            return AssistantResponse("Cancelled.", response_type=ResponseType.INFORMATION)
        if not results:
            return AssistantResponse("I couldn't complete that.", response_type=ResponseType.ERROR)
        if len(results) == 1:
            specialized = _response_from_result(results[0], policy)
            if specialized is not None:
                return specialized
        failures = [item for item in results if not item.success]
        information = [item for item in results if item.success and _is_information(item)]
        successes = [item for item in results if item.success and item not in information]

        if policy.style == "minimal" and policy.channel == "voice" and not failures and not information:
            return AssistantResponse("", should_speak=False, response_type=ResponseType.ACTION)
        parts: list[str] = []
        if failures:
            parts.append(_clean(failures[0].message) or "I couldn't complete part of that.")
        if information:
            parts.extend(_clean(item.message) for item in information if _clean(item.message))
        if successes and (policy.style != "minimal" or len(results) > 1 or policy.channel != "voice"):
            parts.extend(_clean(item.message) for item in successes if _clean(item.message))
        if not parts:
            text = "Done." if policy.channel != "voice" else ""
            return AssistantResponse(text, should_speak=bool(text), response_type=ResponseType.ACTION)
        if failures and (information or successes) and len(parts) >= 2:
            text = f"{parts[0].rstrip('.')} but {parts[1][0].lower() + parts[1][1:] if parts[1] else ''}" + ("." if not parts[1].endswith(".") else "")
            return AssistantResponse(text, response_type=ResponseType.ERROR)
        if policy.style == "natural" and len(parts) > 1:
            text = " ".join(parts[:3])
        else:
            text = "\n".join(parts) if policy.style == "detailed" else " ".join(parts)
        return AssistantResponse(
            text,
            should_speak=bool(information or failures or policy.channel != "voice"),
            response_type=ResponseType.INFORMATION if information else ResponseType.ACTION,
        )


def _is_information(result: ActionResult) -> bool:
    return bool(result.data.get("information")) or result.action in {
        "battery_status", "time_status", "date_status", "current_song", "spotify_status",
        "listening_status", "capabilities", "repeat_last_response", "news_fetch", "news_followup",
        "profile_status", "profile_activate",
        "web_research", "web_research_followup",
    }


def _clean(text: str) -> str:
    return " ".join(str(text or "").strip().split())


def _response_from_result(result: ActionResult, policy: ResponsePolicy) -> AssistantResponse | None:
    display_text = str(result.data.get("display_text") or result.message or "")
    speech_text = str(result.data.get("speech_text") or result.message or "")
    sources = list(result.data.get("sources") or [])
    information = _is_information(result)
    if not result.success:
        return AssistantResponse(
            display_text,
            speech_text=speech_text,
            should_speak=True,
            response_type=ResponseType.ERROR,
            sources=sources,
            error_code=result.error_code,
            error_message=result.message,
        )
    if information:
        return AssistantResponse(
            display_text,
            speech_text=speech_text,
            should_speak=True,
            response_type=ResponseType.INFORMATION,
            sources=sources,
        )
    if policy.channel == "voice" and policy.style == "minimal":
        return AssistantResponse("", should_speak=False, response_type=ResponseType.ACTION)
    return AssistantResponse(display_text, response_type=ResponseType.ACTION)
