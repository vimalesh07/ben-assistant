from __future__ import annotations

import time
import re
from dataclasses import dataclass
from typing import Any, Callable

from ben_assistant.capabilities import (
    CapabilityRegistry,
    ExecutionContext,
    arguments_for_action,
    build_default_registry,
)
from ben_assistant.compound_parser import parse_compound_command
from ben_assistant.extended_commands import parse_extended_command
from ben_assistant.booking import BookingService, parse_booking_command
from ben_assistant.browser_session import BrowserSessionManager
from ben_assistant.comparison import ComparisonService, parse_comparison
from ben_assistant.confirmation import is_cancel, is_confirmation
from ben_assistant.latency import LatencyTrace
from ben_assistant.models import ActionRequest, WorkflowPlan
from ben_assistant.news import NewsService, parse_news_command
from ben_assistant.profiles import ProfileManager, parse_profile_command
from ben_assistant.web_research import WebResearchService, parse_web_command
from ben_assistant.workflow import ResponseAggregator, ResponsePolicy, WorkflowExecutor
from ben_assistant.response import AssistantResponse, ResponseType
from ben_assistant.speech_resolution import SpeechIntentResolver, TranscriptResolution
from ben_assistant.task_context import TaskContextManager
from ben_assistant.youtube_controller import YouTubeController
from ben_assistant.whatsapp_desktop import WhatsAppDesktopController
from ben_assistant.productivity import ProductivityService
from ben_assistant.routines import RoutineService


@dataclass(frozen=True)
class PipelineResponse:
    display_text: str
    speech_text: str = ""
    should_speak: bool | None = None
    response_type: ResponseType = ResponseType.CONVERSATION
    sources: tuple[dict[str, Any], ...] = ()
    priority: int = 0
    error_code: str = ""
    action: str = "unknown"
    confirmation_required: bool = False
    latency_ms: float = 0.0

    def __post_init__(self) -> None:
        if self.should_speak is None:
            object.__setattr__(self, "should_speak", bool(self.display_text))
        if self.should_speak and not self.speech_text:
            object.__setattr__(self, "speech_text", self.display_text)

    @property
    def text(self) -> str:
        return self.display_text

    def assistant_response(self) -> AssistantResponse:
        return AssistantResponse(
            display_text=self.display_text,
            speech_text=self.speech_text,
            should_speak=bool(self.should_speak),
            response_type=self.response_type,
            sources=list(self.sources),
            priority=self.priority,
            error_code=self.error_code,
        )


class TranscriptDeduplicator:
    def __init__(self, window_seconds: float = 2.0) -> None:
        self.window_seconds = max(0.0, window_seconds)
        self._seen: dict[str, float] = {}

    def is_duplicate(self, text: str, now: float | None = None) -> bool:
        normalized = " ".join(str(text or "").lower().split())
        if not normalized:
            return False
        current = time.monotonic() if now is None else now
        previous = self._seen.get(normalized)
        self._seen = {key: value for key, value in self._seen.items() if current - value <= self.window_seconds}
        self._seen[normalized] = current
        return previous is not None and current - previous <= self.window_seconds


class AssistantPipeline:
    def __init__(
        self,
        *,
        parser: Callable[[str], dict[str, object]],
        spotify: Any,
        chrome: Any,
        app: Any,
        memory: Any,
        system_operations: dict[str, Callable[..., Any]],
        registry: CapabilityRegistry | None = None,
        news: NewsService | None = None,
        profiles: ProfileManager | None = None,
        research: WebResearchService | None = None,
        conversational_matcher: Callable[[str], tuple[str | None, str | None]] | None = None,
        conversational_handler: Callable[..., str] | None = None,
        agent_router: Callable[..., Any] | None = None,
        agent_executor: Callable[..., str] | None = None,
        brain: Callable[..., str | None] | None = None,
        brain_backend: str = "none",
        brain_model: str | None = None,
        logger: Any = None,
        default_response_style: str | None = None,
        intent_resolver: SpeechIntentResolver | None = None,
    ) -> None:
        self.parser = parser
        self.memory = memory
        self.registry = registry or build_default_registry()
        self.profiles = profiles or ProfileManager(memory)
        self.news = news or NewsService(chrome=chrome)
        self.research = research or WebResearchService(chrome=chrome)
        self.tasks = TaskContextManager(memory)
        self.browser = BrowserSessionManager(chrome, memory)
        self.youtube = YouTubeController(self.browser, self.tasks, logger=logger)
        prefer_native_whatsapp = chrome.__class__.__module__.startswith("ben_assistant.")
        self.whatsapp = WhatsAppDesktopController(
            self.tasks,
            logger=logger,
            prefer_native=prefer_native_whatsapp,
        )
        self.booking = BookingService(self.browser, self.tasks)
        self.comparison = ComparisonService(self.research, self.tasks)
        self.productivity = ProductivityService(memory, app)
        self.routines = RoutineService(self.profiles, self.productivity)
        self.context = ExecutionContext(
            spotify=spotify,
            chrome=chrome,
            app=app,
            memory=memory,
            news=self.news,
            profiles=self.profiles,
            research=self.research,
            tasks=self.tasks,
            browser=self.browser,
            youtube=self.youtube,
            whatsapp=self.whatsapp,
            booking=self.booking,
            comparison=self.comparison,
            productivity=self.productivity,
            routines=self.routines,
            system_operations=system_operations,
        )
        self.executor = WorkflowExecutor(self.registry, self.context)
        self.aggregator = ResponseAggregator()
        self.conversational_matcher = conversational_matcher
        self.conversational_handler = conversational_handler
        self.agent_router = agent_router
        self.agent_executor = agent_executor
        self.brain = brain
        self.brain_backend = brain_backend
        self.brain_model = brain_model
        self.logger = logger
        self.default_response_style = default_response_style
        self.deduplicator = TranscriptDeduplicator()
        self.last_response: PipelineResponse | None = None
        self.last_information_kind = ""
        self.intent_resolver = intent_resolver or SpeechIntentResolver(parser)
        self.last_resolution: TranscriptResolution | None = None

    def process(
        self,
        raw_text: str,
        *,
        normalized_text: str | None = None,
        channel: str = "text",
        response_style: str | None = None,
        allow_pending_confirmation: bool = False,
        deduplicate: bool = False,
    ) -> PipelineResponse:
        trace = LatencyTrace()
        text = " ".join(str(normalized_text if normalized_text is not None else raw_text).strip().split())
        if not text:
            return PipelineResponse("I didn't catch that.")
        if deduplicate and self.deduplicator.is_duplicate(text):
            return PipelineResponse("", action="duplicate", latency_ms=trace.elapsed_ms())
        speech_pending = self.memory.recall("speech_clarification")
        pending = self.memory.recall("pending_workflow_confirmation")
        if speech_pending and is_cancel(text):
            self.memory.remember("speech_clarification", None)
            return PipelineResponse("Cancelled.", action="cancel_pending", latency_ms=trace.elapsed_ms())
        if speech_pending and is_confirmation(text):
            self.memory.remember("speech_clarification", None)
            request = ActionRequest(
                str(speech_pending.get("action") or "unknown"),
                dict(speech_pending.get("arguments") or {}),
                source_text=str(speech_pending.get("source_text") or ""),
            )
            if self.registry.resolve(request.action) is None:
                return PipelineResponse("That clarified action is no longer available.", action="invalid", latency_ms=trace.elapsed_ms())
            return self._execute(WorkflowPlan([request], name="speech_clarified"), channel, response_style, trace)
        if speech_pending:
            self.memory.remember("speech_clarification", None)
        if pending and is_cancel(text):
            self.memory.remember("pending_workflow_confirmation", None)
            return PipelineResponse("Cancelled.", action="cancel_pending", latency_ms=trace.elapsed_ms())
        if pending and is_confirmation(text):
            self.memory.remember("pending_workflow_confirmation", None)
            plan = _plan_from_dict(pending)
            return self._execute(plan, channel, response_style, trace)
        if pending:
            return PipelineResponse("Please say yes or cancel.", action="confirmation_pending", confirmation_required=True, latency_ms=trace.elapsed_ms())
        if is_cancel(text):
            if self.booking.active_draft:
                self.booking.cancel()
            return PipelineResponse("Cancelled. Standing by." if channel == "voice" else "Cancelled.", action="cancel_pending", latency_ms=trace.elapsed_ms())

        pre_extended = self._contextual_voice_recovery(text, channel) or parse_extended_command(text)
        parsed_preview = self.parser(text)
        parsed_preview_action = str(parsed_preview.get("action") or "unknown")
        parsed_preview_capability = self.registry.resolve(parsed_preview_action)
        registered_non_booking_command = bool(
            parsed_preview_capability is not None
            and parsed_preview_capability.pack != "BookingPack"
            and not parse_booking_command(text)
        )
        booking_task = self.tasks.latest({"booking"})
        booking_confirmation = is_confirmation(text) or text.lower().strip(" .?!") in {"open it", "show me"}
        booking_decline = text.lower().strip(" .?!") in {"no", "no thanks", "not now"}
        if (
            self.booking.active_session is not None
            and booking_task is not None
            and not booking_task.missing_slots
            and booking_decline
        ):
            self.booking.pause()
            return PipelineResponse(
                "Booking paused. Your preferences are saved.",
                action="booking_pause",
                latency_ms=trace.elapsed_ms(),
            )
        if (
            self.booking.active_draft is not None
            and booking_task is not None
            and booking_task.completion_state == "in_progress"
            and booking_task.missing_slots
            and not self.booking.active_session.paused
            and not parse_booking_command(text)
            and not registered_non_booking_command
            and pre_extended is None
            and self.booking.accepts_followup(text)
        ):
            _draft, prompt = self.booking.update(text)
            return PipelineResponse(prompt, action="booking_collect", confirmation_required=True, latency_ms=trace.elapsed_ms())

        if (
            self.booking.active_session is not None
            and self.booking.active_session.state in {
                "AWAITING_MOVIE_SELECTION",
                "AWAITING_LANGUAGE_SELECTION",
                "AWAITING_SHOW_SELECTION",
            }
            and not parse_booking_command(text)
            and not registered_non_booking_command
            and pre_extended is None
        ):
            selected, prompt = self.booking.choose_provider_option(text)
            return PipelineResponse(
                prompt or "Choose one of the numbered BookMyShow options.",
                action="booking_select_option" if selected else "booking_option_required",
                confirmation_required=not selected,
                latency_ms=trace.elapsed_ms(),
            )

        if self.booking.active_session is not None:
            booking_state = self.booking.active_session.state
            if (
                booking_state == "AWAITING_SEAT_SELECTION"
                and not parse_booking_command(text)
                and not registered_non_booking_command
                and pre_extended is None
            ):
                result = self.booking.propose_seats(text)
                return PipelineResponse(
                    str(result or self.booking.last_message or "Choose exact seat labels."),
                    action="booking_seat_proposal",
                    confirmation_required=bool(result),
                    latency_ms=trace.elapsed_ms(),
                )
            confirmation_steps = {
                "AWAITING_SHOW_CONFIRMATION": (self.booking.confirm_show, "booking_open_seat_map"),
                "AWAITING_SEAT_CONFIRMATION": (self.booking.confirm_seats, "booking_confirm_seats"),
                "AWAITING_CHECKOUT_CONFIRMATION": (self.booking.confirm_checkout_review, "booking_checkout_review"),
            }
            if (
                booking_state in confirmation_steps
                and not parse_booking_command(text)
                and not registered_non_booking_command
                and pre_extended is None
            ):
                if booking_confirmation:
                    handler, action = confirmation_steps[booking_state]
                    result = handler()
                    return PipelineResponse(
                        str(result or self.booking.last_message), action=action,
                        response_type=ResponseType.INFORMATION if result else ResponseType.ERROR,
                        latency_ms=trace.elapsed_ms(),
                    )
                if booking_decline:
                    self.booking.pause()
                    return PipelineResponse("Booking paused. Your choices are saved.", action="booking_pause", latency_ms=trace.elapsed_ms())
                return PipelineResponse("Please say yes or no.", action="booking_confirmation_required", confirmation_required=True, latency_ms=trace.elapsed_ms())

        if (
            self.booking.active_draft is not None
            and booking_task is not None
            and not booking_task.missing_slots
            and booking_confirmation
            and self.booking.active_session.state in {"AWAITING_HANDOFF_CONFIRMATION", "UNAVAILABLE"}
        ):
            result = self.booking.confirm_handoff()
            if result:
                return PipelineResponse(str(result), action="booking_confirm_handoff", latency_ms=trace.elapsed_ms())
            return PipelineResponse(
                self.booking.last_message or "I couldn't focus BookMyShow.",
                action="booking_confirm_handoff",
                response_type=ResponseType.ERROR,
                latency_ms=trace.elapsed_ms(),
            )

        if (
            self.booking.active_session is not None
            and booking_task is not None
            and booking_task.completion_state == "in_progress"
            and not self.booking.active_session.paused
            and not booking_confirmation
            and not parse_booking_command(text)
            and pre_extended is None
            and self.booking.active_session.state in {
                "AWAITING_HANDOFF_CONFIRMATION", "AWAITING_CORRECTION",
                "AWAITING_MOVIE_SELECTION", "UNAVAILABLE",
            }
            and _looks_like_booking_revision(text)
        ):
            _draft, prompt = self.booking.update(text)
            return PipelineResponse(prompt, action="booking_update", confirmation_required=True, latency_ms=trace.elapsed_ms())

        reference = self._resolve_context_reference(text, channel, response_style, allow_pending_confirmation, trace)
        if reference is not None:
            return reference

        if parse_booking_command(text) and not registered_non_booking_command:
            _draft, prompt = self.booking.begin(raw_text)
            if (
                self.booking.active_session is not None
                and self.booking.active_session.state == "AWAITING_HANDOFF_CONFIRMATION"
            ):
                provider_prompt = self.booking.confirm_handoff()
                if provider_prompt:
                    prompt = str(provider_prompt)
            return PipelineResponse(prompt, action="booking_collect", confirmation_required=True, latency_ms=trace.elapsed_ms())

        comparison = parse_comparison(text)
        if comparison:
            request = ActionRequest(
                "comparison",
                {"subject_a": comparison.subject_a, "subject_b": comparison.subject_b},
                source_text=text,
            )
            return self._handle_plan(WorkflowPlan([request]), channel, response_style, allow_pending_confirmation, trace)

        extended = self._active_media_command(text) or pre_extended
        if extended:
            action, arguments = extended
            return self._handle_plan(
                WorkflowPlan([ActionRequest(action, arguments, source_text=text)]),
                channel, response_style, allow_pending_confirmation, trace,
            )

        profile_command = parse_profile_command(text)
        if profile_command:
            action, target = profile_command
            request = ActionRequest(action, arguments_for_action(action, target), source_text=text)
            response = self._handle_plan(WorkflowPlan([request]), channel, response_style, allow_pending_confirmation, trace)
            if action == "profile_activate" and not response.confirmation_required:
                self._run_profile_workflow(channel, response_style)
            return response

        web_command = parse_web_command(
            text,
            has_context=self.last_information_kind == "research" and self.research.last_answer is not None,
        )
        if web_command and web_command[0] == "web_search_visible":
            action, arguments = web_command
            return self._handle_plan(
                WorkflowPlan([ActionRequest(action, arguments, source_text=text)]),
                channel,
                response_style,
                allow_pending_confirmation,
                trace,
            )

        resolution = self.intent_resolver.resolve(raw_text, normalized_hint=text)
        self.last_resolution = resolution
        self._remember_resolution(resolution)
        self._log_resolution(resolution)
        selected = resolution.selected
        if resolution.clarification_required and selected is not None:
            prompt = f"Did you mean {selected.matched_phrase or resolution.interpreted_transcript}?"
            self.memory.remember(
                "speech_clarification",
                {
                    "action": selected.action,
                    "arguments": selected.arguments,
                    "prompt": prompt,
                    "source_text": resolution.raw_transcript,
                },
            )
            return PipelineResponse(
                prompt,
                action="clarification_pending",
                confirmation_required=True,
                latency_ms=trace.elapsed_ms(),
            )
        if selected is not None and selected.action in {"news_fetch", "news_followup"}:
            self.last_information_kind = "research" if selected.action == "news_followup" else "news"
            richer_news = parse_news_command(raw_text)
            selected_arguments = (
                richer_news[1]
                if richer_news and richer_news[0] == selected.action
                else selected.arguments
            )
            request = ActionRequest(selected.action, selected_arguments, source_text=resolution.interpreted_transcript)
            return self._handle_plan(
                WorkflowPlan([request]),
                channel,
                response_style,
                allow_pending_confirmation,
                trace,
            )

        news_command = parse_news_command(text)
        if news_command:
            action, arguments = news_command
            self.last_information_kind = (
                "research"
                if arguments.get("operation") == "research" or arguments.get("explain_first")
                else "news"
            )
            return self._handle_plan(WorkflowPlan([ActionRequest(action, arguments, source_text=text)]), channel, response_style, allow_pending_confirmation, trace)

        compound = parse_compound_command(text, self.parser)
        if compound:
            trace.mark("intent_selected")
            return self._handle_plan(compound, channel, response_style or "natural", allow_pending_confirmation, trace)

        if selected is not None:
            action = selected.action
            selected_arguments = selected.arguments
        else:
            parsed = self.parser(text)
            action = str(parsed.get("action") or "unknown")
            selected_arguments = arguments_for_action(action, parsed.get("target")) if action != "unknown" else {}
        if action != "unknown":
            trace.mark("intent_selected")
            request = ActionRequest(action, selected_arguments, source_text=resolution.interpreted_transcript or text)
            return self._handle_plan(WorkflowPlan([request]), channel, response_style, allow_pending_confirmation, trace)

        if web_command:
            action, arguments = web_command
            if action == "web_research" and self.research.last_visible_query and re.match(
                r"^(?:read reliable sources|search this)", text.lower()
            ):
                arguments["question"] = self.research.last_visible_query
            self.last_information_kind = "research"
            return self._handle_plan(
                WorkflowPlan([ActionRequest(action, arguments, source_text=text)]),
                channel,
                response_style,
                allow_pending_confirmation,
                trace,
            )

        if self.conversational_matcher and self.conversational_handler:
            intent, payload = self.conversational_matcher(text)
            if intent:
                reply = self.conversational_handler(intent, payload, memory=self.memory)
                self._remember_exchange(raw_text, reply)
                return PipelineResponse(reply, action=f"conversation.{intent}", latency_ms=trace.elapsed_ms())

        if self.agent_router and self.agent_executor:
            plan = self.agent_router(text, self.memory, backend=self.brain_backend, model=self.brain_model, logger=self.logger)
            if plan and getattr(plan, "actions", None):
                requests = [
                    ActionRequest(
                        _agent_capability_name(item),
                        _agent_arguments(item),
                        source_text=text,
                        step_id=str(index),
                    )
                    for index, item in enumerate(plan.actions, start=1)
                ]
                return self._handle_plan(
                    WorkflowPlan(
                        requests,
                        stop_on_failure=False,
                        name=f"agent_response:{str(getattr(plan, 'spoken_response', '') or '')}",
                    ),
                    channel,
                    "natural" if len(requests) > 1 else response_style,
                    allow_pending_confirmation,
                    trace,
                )

        reply = None
        if self.brain:
            try:
                reply = self.brain(
                    text,
                    backend=self.brain_backend,
                    model=self.brain_model,
                    context=self.memory.recall("conversation_context", []),
                    preferences=self.memory.preferences(),
                )
            except Exception as exc:
                if self.logger:
                    self.logger.info("Brain backend failed: %s", exc)
        reply = reply or _useful_local_fallback(text)
        self._remember_exchange(raw_text, reply)
        return PipelineResponse(reply, action="conversation.fallback", latency_ms=trace.elapsed_ms())

    def _handle_plan(self, plan: WorkflowPlan, channel: str, style: str | None, allow_pending: bool, trace: LatencyTrace) -> PipelineResponse:
        unsupported = [request.action for request in plan.actions if self.registry.resolve(request.action) is None]
        if unsupported:
            return PipelineResponse(f"Unsupported action: {unsupported[0]}", action="invalid", latency_ms=trace.elapsed_ms())
        confirmation = [request for request in plan.actions if self.registry.require(request.action).requires_confirmation]
        if confirmation:
            prompt = _confirmation_prompt(confirmation[0])
            if allow_pending:
                self.memory.remember("pending_workflow_confirmation", _plan_to_dict(plan))
            else:
                prompt += " Run this in interactive or voice mode to confirm it."
            return PipelineResponse(prompt, action=confirmation[0].action, confirmation_required=True, latency_ms=trace.elapsed_ms())
        return self._execute(plan, channel, style, trace)

    def _active_media_command(self, text: str) -> tuple[str, dict[str, Any]] | None:
        normalized = text.lower().strip(" .?!")
        if normalized in {"play the first result", "play first result", "play the top result"}:
            media = self.tasks.latest({"youtube", "spotify"})
            return ("youtube_play_top_result", {}) if media and media.task_type == "youtube" else ("play_top_result", {})
        mapping = {
            "continue playing": "resume",
            "resume it": "resume",
            "play it": "resume",
            "pause that": "pause",
            "pause it": "pause",
            "next one": "next",
            "make it louder": "volume",
            "close it": "close",
            "minimize it": "minimize",
        }
        operation = mapping.get(normalized)
        if not operation:
            return None
        media = self.tasks.latest({"youtube", "spotify"})
        if media and media.task_type == "youtube":
            return {
                "resume": ("youtube_resume", {}),
                "pause": ("youtube_pause", {}),
                "next": ("youtube_next", {}),
                "volume": ("youtube_unmute", {}),
                "close": ("youtube_close", {}),
                "minimize": ("chrome_minimize", {}),
            }[operation]
        return {
            "resume": ("resume", {}),
            "pause": ("pause", {}),
            "next": ("next", {}),
            "volume": ("increase_volume", {}),
            "close": ("close_spotify", {}),
            "minimize": ("spotify_minimize", {}),
        }[operation]

    def _contextual_voice_recovery(
        self,
        text: str,
        channel: str,
    ) -> tuple[str, dict[str, Any]] | None:
        if channel != "voice":
            return None
        normalized = text.lower().strip(" .?!,")
        pause_variants = {
            "bas",
            "bass",
            "ad bas",
            "at bas",
            "past the video",
            "pass the video",
            "pause the video",
        }
        if normalized not in pause_variants:
            return None
        media = self.tasks.latest({"youtube", "spotify"})
        if media is None:
            return None
        return ("youtube_pause", {}) if media.task_type == "youtube" else ("pause", {})

    def _resolve_context_reference(
        self,
        text: str,
        channel: str,
        style: str | None,
        allow_pending: bool,
        trace: LatencyTrace,
    ) -> PipelineResponse | None:
        normalized = text.lower().strip(" .?!")
        is_open_source = bool(re.match(r"^open (?:its|the|that|first|original) source$", normalized))
        news_index = re.match(r"^open (?:the )?(first|second|third|\d+)(?: news| story| headline)?$", normalized)
        if not is_open_source and not news_index:
            return None
        task = self.tasks.resolve(text)
        if task is None:
            return PipelineResponse("Which result do you mean?", action="clarification_pending", confirmation_required=True)
        index = 0
        if news_index:
            token = news_index.group(1)
            index = {"first": 0, "second": 1, "third": 2}.get(token, max(0, int(token) - 1) if token.isdigit() else 0)
        elif task.selected_item is not None:
            index = task.selected_item
        items = task.source_references or task.result_items
        if index >= len(items):
            return PipelineResponse("That result is no longer available.", action="browser_open_result")
        tab = self.browser.open_result_in_new_tab(items[index], "source", task.task_id)
        if tab is None:
            return PipelineResponse("I couldn't open that source.", action="browser_open_result", response_type=ResponseType.ERROR)
        task.managed_browser_tabs.append(tab.tab_id)
        task.selected_item = index
        self.tasks.update(task)
        return PipelineResponse("Opened the source in a new tab.", action="browser_open_result")

    def _execute(self, plan: WorkflowPlan, channel: str, style: str | None, trace: LatencyTrace) -> PipelineResponse:
        trace.mark("action_started")
        workflow = self.executor.execute(plan)
        trace.mark("action_completed")
        active_style = style or self.default_response_style or self.profiles.active().response_style
        aggregated = self.aggregator.aggregate_response(workflow, ResponsePolicy(active_style, channel))
        reply = aggregated.display_text
        if workflow.success and plan.name.startswith("agent_response:"):
            planned_reply = plan.name.removeprefix("agent_response:").strip()
            if planned_reply:
                reply = planned_reply
                aggregated = AssistantResponse(
                    planned_reply,
                    response_type=ResponseType.INFORMATION,
                )
        if reply:
            self.memory.remember("last_spoken_response", reply)
        for request, result in zip(plan.actions, workflow.results):
            if result.success:
                self._remember_action(request)
        response = PipelineResponse(
            reply,
            speech_text=aggregated.speech_text,
            should_speak=aggregated.should_speak,
            response_type=aggregated.response_type,
            sources=tuple(aggregated.sources),
            error_code=aggregated.error_code,
            action=plan.actions[-1].action if plan.actions else "unknown",
            latency_ms=trace.elapsed_ms(),
        )
        self.last_response = response
        return response

    def _remember_action(self, request: ActionRequest) -> None:
        target = next(iter(request.arguments.values()), request.action) if request.arguments else request.action
        if request.action.startswith("chrome_"):
            action_type = "chrome_action"
        elif request.action.startswith("youtube_"):
            action_type = "youtube_action"
        elif request.action in {"open_app", "close_app"}:
            action_type = f"app_{request.action}"
            self.tasks.create(
                "application",
                request.source_text or request.action,
                normalized_intent=request.action,
                collected_slots=dict(request.arguments),
                completion_state="completed" if request.action == "close_app" else "in_progress",
            )
        elif request.action in {"battery_status", "time_status", "date_status"}:
            return
        elif request.action.startswith("news_"):
            action_type = "news"
        else:
            action_type = "spotify_action" if request.action not in {"lock_computer", "sleep_computer", "set_system_volume", "mute_system_volume", "unmute_system_volume"} else "system_action"
        self.memory.remember_action(action_type, target)
        if request.action.startswith("youtube_"):
            self.memory.remember("active_media_provider", "youtube")
            self.memory.remember("last_media_action", request.action)
        elif request.action in {
            "play", "search_and_play", "play_top_result", "pause", "resume", "next",
            "previous", "increase_volume", "decrease_volume", "mute", "unmute",
        }:
            context = self.tasks.create(
                "spotify",
                request.source_text or request.action,
                normalized_intent=request.action,
                collected_slots=dict(request.arguments),
            )
            self.memory.remember("active_media_provider", "spotify")
            self.memory.remember("active_spotify_context", context.task_id)
            self.memory.remember("last_media_action", request.action)

    def _remember_exchange(self, user: str, assistant: str) -> None:
        self.memory.append_exchange(user, assistant)

    def _remember_resolution(self, resolution: TranscriptResolution) -> None:
        self.memory.remember(
            "last_transcript_resolution",
            {
                "raw_transcript": resolution.raw_transcript,
                "normalized_transcript": resolution.normalized_transcript,
                "interpreted_transcript": resolution.interpreted_transcript,
                "selected_intent": resolution.selected.canonical if resolution.selected else "",
                "selected_action": resolution.selected.action if resolution.selected else "unknown",
                "confidence": resolution.confidence,
                "correction_reason": resolution.correction_reason,
            },
        )

    def _log_resolution(self, resolution: TranscriptResolution) -> None:
        if not self.logger:
            return
        self.logger.info("Raw transcript: %s", resolution.raw_transcript)
        self.logger.info("Normalized transcript: %s", resolution.normalized_transcript)
        self.logger.info("Interpreted transcript: %s", resolution.interpreted_transcript)
        self.logger.info(
            "Intent candidates: %s",
            [
                {"intent": item.canonical, "score": round(item.score, 3), "source": item.source}
                for item in resolution.candidates[:5]
            ],
        )
        if resolution.selected:
            self.logger.info(
                "Selected intent: %s action=%s arguments=%s confidence=%.3f",
                resolution.selected.canonical,
                resolution.selected.action,
                resolution.selected.arguments,
                resolution.selected.score,
            )
        if resolution.clarification_required:
            self.logger.info("Clarification reason: %s", resolution.clarification_reason)

    def _run_profile_workflow(self, channel: str, style: str | None) -> None:
        profile = self.profiles.active()
        steps = self.profiles.workflow_for(profile)
        if not steps:
            return
        plan = WorkflowPlan([ActionRequest(step["action"], step["arguments"]) for step in steps], stop_on_failure=False, name=f"profile:{profile.id}")
        self.executor.execute(plan)


def _confirmation_prompt(request: ActionRequest) -> str:
    if request.action == "lock_computer":
        return "Locking the system - say 'cancel' if that's wrong."
    if request.action == "sleep_computer":
        return "Putting the computer to sleep - say 'cancel' if that's wrong."
    if request.action == "close_app":
        return f"Close {request.arguments.get('name', 'that application')}? Say yes to confirm or cancel."
    if request.action == "whatsapp_send":
        contact = request.arguments.get("contact", "that contact")
        message = request.arguments.get("message", "")
        return f'Send "{message}" to {contact}? Say yes to confirm or cancel.'
    if request.action == "whatsapp_send_file":
        return f"Send {request.arguments.get('path', 'that file')} to {request.arguments.get('contact', 'that contact')}? Say yes to confirm or cancel."
    if request.action == "whatsapp_reply_send":
        return f'Reply "{request.arguments.get("message", "")}" in the current verified chat? Say yes to confirm or cancel.'
    return "This action needs confirmation. Say yes to continue or cancel."


def _useful_local_fallback(text: str) -> str:
    normalized = " ".join(str(text or "").lower().split())
    words = normalized.split()
    if words and len(set(words)) == 1:
        normalized = words[0]
    if "inspiration" in normalized:
        return "Start smaller than feels impressive, then finish that piece. Momentum is usually more useful than motivation."
    if "consistency" in normalized:
        return "Consistency reduces the cost of restarting. Small repeatable work compounds because you preserve context and improve the process each time."
    if "study session" in normalized or "study plan" in normalized:
        return "Pick one outcome, work for 25 focused minutes, take a five-minute break, then review what you can recall without notes."
    if "coding project" in normalized:
        return "Build a small local tool you will actually use: a file organizer, voice-command dashboard, or offline task tracker. Keep the first version finishable in a weekend."
    if "movies and anime" in normalized:
        return "Both can deliver serious visual storytelling. Movies are usually compact experiences; anime also supports long serialized worlds, so the better choice depends on the pace and commitment you want."
    return "I can help with that, but the local conversational model is not enabled. Try asking for a plan, comparison, explanation, or web research."


def _plan_to_dict(plan: WorkflowPlan) -> dict[str, Any]:
    return {"name": plan.name, "stop_on_failure": plan.stop_on_failure, "actions": [{"action": item.action, "arguments": item.arguments, "source_text": item.source_text, "step_id": item.step_id} for item in plan.actions]}


def _plan_from_dict(data: dict[str, Any]) -> WorkflowPlan:
    return WorkflowPlan(
        [ActionRequest(str(item["action"]), dict(item.get("arguments") or {}), str(item.get("source_text") or ""), str(item.get("step_id") or "")) for item in data.get("actions", [])],
        stop_on_failure=bool(data.get("stop_on_failure", True)),
        name=str(data.get("name") or "confirmed"),
    )


def _looks_like_booking_revision(text: str) -> bool:
    normalized = " ".join(str(text or "").lower().split())
    return bool(
        re.search(
            r"\b(?:actually|change|make it|instead|not .+[-—–]|any theatre|"
            r"no theatre preference|whichever is available|tickets?|seats?|"
            r"today|tomorrow|weekend|monday|tuesday|wednesday|thursday|friday|"
            r"saturday|sunday|morning|afternoon|evening|night|\d{1,2}\s*(?:am|pm)|"
            r"multiplex|cinema|theatre)\b",
            normalized,
        )
    )


def _agent_capability_name(action: Any) -> str:
    module = str(action.module)
    name = str(action.action).lower()
    mapping = {
        ("spotify", "open"): "open_spotify", ("spotify", "close"): "close_spotify",
        ("spotify", "play"): "play", ("spotify", "pause"): "pause", ("spotify", "next"): "next",
        ("spotify", "previous"): "previous", ("spotify", "set_volume"): "set_volume",
        ("spotify", "like_current"): "like_song", ("spotify", "get_status"): "spotify_status",
        ("spotify", "play_playlist"): "play_playlist", ("chrome", "open"): "chrome_open",
        ("chrome", "close"): "chrome_close", ("chrome", "maximize"): "chrome_maximize",
        ("chrome", "minimize"): "chrome_minimize", ("chrome", "search"): "chrome_search",
        ("whatsapp", "open_whatsapp"): "whatsapp_desktop_open", ("whatsapp", "close_whatsapp"): "whatsapp_desktop_close",
        ("whatsapp", "send_message"): "chrome_whatsapp_message_self", ("system", "get_battery"): "battery_status",
        ("system", "get_time"): "time_status", ("system", "get_date"): "date_status",
        ("system", "lock_pc"): "lock_computer", ("system", "sleep_pc"): "sleep_computer",
        ("system", "mute_system"): "mute_system_volume", ("system", "set_system_volume"): "set_system_volume",
        ("app", "open_app"): "open_app", ("app", "close_app"): "close_app",
        ("memory", "update_preference"): "remember_preference",
        ("spotify", "open_spotify"): "open_spotify", ("spotify", "close_spotify"): "close_spotify",
        ("spotify", "play_song"): "play", ("spotify", "status"): "spotify_status",
        ("spotify", "spotify_status"): "spotify_status", ("spotify", "like_song"): "like_song",
        ("chrome", "open_chrome"): "chrome_open", ("chrome", "close_chrome"): "chrome_close",
        ("chrome", "chrome_search"): "chrome_search", ("whatsapp", "open"): "whatsapp_desktop_open",
        ("whatsapp", "close"): "whatsapp_desktop_close", ("whatsapp", "message_self"): "chrome_whatsapp_message_self",
        ("whatsapp", "send"): "chrome_whatsapp_message_self", ("system", "battery_status"): "battery_status",
        ("system", "time_status"): "time_status", ("system", "date_status"): "date_status",
        ("system", "lock_computer"): "lock_computer", ("system", "sleep_computer"): "sleep_computer",
        ("system", "mute_system_volume"): "mute_system_volume", ("system", "set_volume"): "set_system_volume",
        ("app", "open"): "open_app", ("app", "close"): "close_app",
    }
    if module == "spotify" and name == "shuffle":
        return "shuffle_on" if bool(getattr(action, "parameters", {}).get("state", True)) else "shuffle_off"
    if module == "spotify" and name == "repeat":
        mode = str(getattr(action, "parameters", {}).get("mode") or "on").lower()
        return {"off": "repeat_off", "track": "repeat_track", "playlist": "repeat_playlist", "album": "repeat_playlist", "context": "repeat_playlist"}.get(mode, "repeat_on")
    return mapping.get((module, name), name)


def _agent_arguments(action: Any) -> dict[str, Any]:
    capability = _agent_capability_name(action)
    params = dict(getattr(action, "parameters", {}) or {})
    if capability in {"play", "play_playlist", "chrome_search", "search_and_play", "search"}:
        value = next((params.get(key) for key in ("query", "song", "track", "playlist", "name", "text", "q") if params.get(key) not in {None, ""}), "")
        return {"query": str(value)} if value else {}
    if capability in {"set_volume", "set_system_volume"}:
        value = next((params.get(key) for key in ("level", "value", "percent") if params.get(key) is not None), 50)
        return {"level": int(value)}
    if capability in {"open_app", "close_app"}:
        value = next((params.get(key) for key in ("name", "app", "target") if params.get(key)), "")
        return {"name": str(value)}
    if capability == "chrome_whatsapp_message_self":
        return {"text": str(params.get("text") or params.get("message") or "")}
    if capability == "remember_preference":
        return {"key": str(params.get("key") or ""), "value": params.get("value")}
    return params
