from __future__ import annotations

import collections
from datetime import datetime
import json
import mimetypes
import platform
import queue
import secrets
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from ben_assistant.agent_executor import execute_agent_plan
from ben_assistant.agent_router import route_agent_command
from ben_assistant.app_controller import AppController
from ben_assistant.brain import generate_reply
from ben_assistant.chrome_controller import ChromeController
from ben_assistant.command_parser import parse_command
from ben_assistant.config import BenConfig
from ben_assistant.conversational_intents import handle_intent, match_intent
from ben_assistant.logger import get_logger
from ben_assistant.memory import LearningMemory
from ben_assistant.models import ActionResult, WorkflowPlan
from ben_assistant.news import NewsService, RssNewsProvider
from ben_assistant.pipeline import AssistantPipeline, PipelineResponse
from ben_assistant.response import AssistantResponse, ResponseType
from ben_assistant.spotify_controller import SpotifyController
from ben_assistant.system_status import (
    battery_charge_response,
    date_response,
    lock_computer,
    mute_system_volume,
    set_system_volume,
    sleep_computer,
    time_response,
    unmute_system_volume,
)


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _looks_like_error_text(text: str) -> bool:
    lowered = str(text or "").lower()
    return any(
        phrase in lowered
        for phrase in (
            "couldn't",
            "could not",
            "can't",
            "cannot",
            "didn't",
            "unsupported action",
            "failed",
            "unavailable",
        )
    )


def _sanitize_activity_text(text: str, limit: int = 240) -> str:
    cleaned = " ".join(str(text or "").split())
    if len(cleaned) > limit:
        return cleaned[: limit - 1] + "…"
    return cleaned


def _format_capability_description(cap: Any) -> str:
    if cap.help_text:
        return str(cap.help_text)
    if cap.success_message:
        return str(cap.success_message)
    if cap.information_action:
        return f"Queries and reports {cap.name.replace('_', ' ')}."
    return f"Executes {cap.name.replace('_', ' ')}."


class _DesktopHudBridge:
    """Adapter connecting VoiceStateMachine events cleanly to BenDesktopBackend."""

    def __init__(self, backend: "BenDesktopBackend") -> None:
        self._backend = backend

    def update(self, state: str, text: str = "", module: str = "") -> None:
        self._backend.handle_voice_hud_event(state, text, module)

    def log(self, text: str, level: str = "info", module: str = "") -> None:
        self._backend.handle_voice_log(text, level, module)


class BenDesktopBackend:
    """Thread-safe coordinator connecting BEN's real backend pipeline and voice runtime to the Desktop UI."""

    def __init__(
        self,
        *,
        config: BenConfig | None = None,
        memory: LearningMemory | None = None,
        controller: SpotifyController | None = None,
        chrome_controller: ChromeController | None = None,
        app_controller: AppController | None = None,
        pipeline: AssistantPipeline | None = None,
        brain_backend: str = "none",
        brain_model: str | None = None,
        logger=None,
    ) -> None:
        self.config = config or BenConfig.from_env()
        self.logger = logger or get_logger()
        memory_path = str(Path(__file__).resolve().parent / "memory.json")
        self.memory = memory or LearningMemory(path=memory_path)
        self.memory.ensure_session()
        self.controller = controller or SpotifyController(logger=self.logger)
        self.chrome_controller = chrome_controller or ChromeController(logger=self.logger)
        self.app_controller = app_controller or AppController(logger=self.logger)
        self.brain_backend = brain_backend
        self.brain_model = brain_model

        if pipeline is not None:
            self.pipeline = pipeline
        else:
            self.pipeline = AssistantPipeline(
                parser=parse_command,
                spotify=self.controller,
                chrome=self.chrome_controller,
                app=self.app_controller,
                memory=self.memory,
                system_operations={
                    "battery": battery_charge_response,
                    "time": time_response,
                    "date": date_response,
                    "lock": lock_computer,
                    "sleep": sleep_computer,
                    "mute": mute_system_volume,
                    "unmute": unmute_system_volume,
                    "set_volume": set_system_volume,
                },
                conversational_matcher=match_intent,
                conversational_handler=handle_intent,
                agent_router=route_agent_command,
                agent_executor=execute_agent_plan,
                brain=generate_reply,
                brain_backend=brain_backend,
                brain_model=brain_model,
                logger=self.logger,
                default_response_style=self.config.response_style,
                news=NewsService(
                    provider=RssNewsProvider(timeout_seconds=5.0),
                    cache_seconds=self.config.news_cache_seconds,
                    chrome=self.chrome_controller,
                ),
            )

        self._state_lock = threading.RLock()
        self._pipeline_lock = threading.RLock()
        self._subscribers: set[queue.Queue[dict[str, Any]]] = set()
        self._seq = 0
        self._closed = False

        # Voice session management (never starts a second concurrent microphone stream)
        self._voice_lock = threading.RLock()
        self._voice_thread: threading.Thread | None = None
        self._voice_stop_event = threading.Event()
        self._voice_instance_lock = None
        self._hud_bridge = _DesktopHudBridge(self)

        # Observe WorkflowExecutor actions for accurate real-time 'working' state & Activity logging
        self._last_executed_steps: list[dict[str, Any]] = []
        self._wrap_executor()

        active_profile = self.pipeline.profiles.active()
        self._mascot_state = "idle"
        self._assistant_state = "idle"
        self._status_text = active_profile.startup_greeting
        self._listening = False
        self._mic_status = "inactive"
        self._audio_level = 0.0
        self._active_task = ""
        self._last_command = str(self.memory.recall("last_command") or "")
        self._last_intent = str(self.memory.recall("last_action_type") or "")
        self._last_error = ""
        self._last_diagnostics: dict[str, Any] = {}
        self._current_device: dict[str, Any] = self._probe_selected_device()
        self._conversation: list[dict[str, Any]] = self._seed_conversation_from_memory()
        self._activity: collections.deque[dict[str, Any]] = collections.deque(maxlen=120)
        self._window_controller: Any = None
        self._floating_active = False

    def _wrap_executor(self) -> None:
        executor = self.pipeline.executor
        if getattr(executor, "_ben_desktop_wrapped", False):
            return
        original_execute = executor.execute

        def wrapped_execute(plan: WorkflowPlan, cancel_event: threading.Event | None = None):
            actions = [req.action for req in plan.actions]
            label = ", ".join(act.replace("_", " ") for act in actions) or "command"
            with self._state_lock:
                self._mascot_state = "working"
                self._assistant_state = "working"
                self._active_task = f"Executing {label}"
                self._status_text = f"Working on {label}…"
            self._broadcast_state()

            workflow_result = original_execute(plan, cancel_event=cancel_event)
            recorded_steps: list[dict[str, Any]] = []
            for item in workflow_result.results:
                recorded_steps.append(
                    {
                        "action": item.action,
                        "success": bool(item.success),
                        "message": _sanitize_activity_text(item.message),
                        "error_code": str(item.error_code or ""),
                        "duration_ms": round(float(item.duration_ms or 0.0), 1),
                    }
                )
            with self._state_lock:
                self._last_executed_steps = recorded_steps
            return workflow_result

        executor.execute = wrapped_execute  # type: ignore[method-assign]
        setattr(executor, "_ben_desktop_wrapped", True)

    def _seed_conversation_from_memory(self) -> list[dict[str, Any]]:
        raw = self.memory.recall("conversation_context", [])
        if not isinstance(raw, list):
            return []
        seeded: list[dict[str, Any]] = []
        for idx, entry in enumerate(raw[-20:], start=1):
            if not isinstance(entry, dict):
                continue
            role = str(entry.get("role") or "")
            content = str(entry.get("content") or "").strip()
            if role not in {"user", "assistant"} or not content:
                continue
            seeded.append(
                {
                    "id": f"seed-{idx}",
                    "role": role,
                    "text": content,
                    "source": "history",
                    "timestamp": "",
                    "action": "",
                    "confirmation_required": False,
                    "response_type": "conversation",
                    "latency_ms": 0.0,
                }
            )
        return seeded

    def _next_id(self, prefix: str) -> str:
        with self._state_lock:
            self._seq += 1
            return f"{prefix}-{self._seq}-{int(time.time() * 1000)}"

    # ------------------------------------------------------------------ pubsub

    def subscribe(self) -> queue.Queue[dict[str, Any]]:
        q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=128)
        with self._state_lock:
            self._subscribers.add(q)
        return q

    def unsubscribe(self, q: queue.Queue[dict[str, Any]]) -> None:
        with self._state_lock:
            self._subscribers.discard(q)

    def _emit(self, event_type: str, payload: dict[str, Any]) -> None:
        message = {"type": event_type, "payload": payload, "ts": _now_iso()}
        with self._state_lock:
            subscribers = list(self._subscribers)
        for sub in subscribers:
            try:
                sub.put_nowait(message)
            except queue.Full:
                try:
                    sub.get_nowait()
                    sub.put_nowait(message)
                except Exception:
                    pass

    def _broadcast_state(self) -> None:
        self._emit("state", self.get_state_snapshot())

    # -------------------------------------------------------------- state view

    def _inspect_pending_confirmation(self) -> dict[str, Any] | None:
        speech_pending = self.memory.recall("speech_clarification")
        if isinstance(speech_pending, dict) and speech_pending.get("action"):
            return {
                "kind": "clarification",
                "action": str(speech_pending.get("action") or ""),
                "prompt": str(speech_pending.get("prompt") or "Did you mean that action?"),
            }
        workflow_pending = self.memory.recall("pending_workflow_confirmation")
        if isinstance(workflow_pending, dict) and workflow_pending.get("actions"):
            actions = workflow_pending.get("actions") or []
            first_action = str((actions[0] or {}).get("action") or "action") if actions else "action"
            return {
                "kind": "workflow",
                "action": first_action,
                "prompt": f"Please confirm executing {first_action.replace('_', ' ')}.",
            }
        booking = getattr(self.pipeline, "booking", None)
        if booking is not None and getattr(booking, "active_session", None) is not None:
            session_state = str(getattr(booking.active_session, "state", "") or "")
            if session_state.startswith("AWAITING_") and session_state.endswith("_CONFIRMATION"):
                return {
                    "kind": "booking",
                    "action": session_state.lower(),
                    "prompt": str(getattr(booking, "last_message", "") or "Confirm booking step?"),
                }
        return None

    def get_state_snapshot(self) -> dict[str, Any]:
        with self._state_lock:
            active_profile = self.pipeline.profiles.active()
            voice_running = self._voice_thread is not None and self._voice_thread.is_alive()
            saved = dict(self.memory.get_preference("ui_settings") or {})
            return {
                "mascot_state": self._mascot_state,
                "assistant_state": self._assistant_state,
                "status_text": self._status_text,
                "greeting": active_profile.startup_greeting,
                "listening": self._listening and voice_running,
                "voice_running": voice_running,
                "mic_status": self._mic_status,
                "audio_level": round(float(self._audio_level), 4),
                "active_task": self._active_task,
                "last_command": self._last_command,
                "last_intent": self._last_intent,
                "last_error": self._last_error,
                "current_device": dict(self._current_device),
                "diagnostics": dict(self._last_diagnostics),
                "pending_confirmation": self._inspect_pending_confirmation(),
                "conversation": list(self._conversation),
                "activity": list(self._activity),
                "floating_active": self._floating_active,
                "floating_on_top": bool(saved.get("floating_on_top", True)),
                "floating_x": saved.get("floating_x"),
                "floating_y": saved.get("floating_y"),
                "active_profile": {
                    "id": active_profile.id,
                    "display_name": active_profile.display_name,
                    "response_style": active_profile.response_style,
                    "persona": active_profile.persona,
                    "hud_colors": dict(active_profile.hud_colors),
                },
            }

    # --------------------------------------------------------------- commands

    def submit_text(self, raw_text: str) -> dict[str, Any]:
        text = " ".join(str(raw_text or "").strip().split())
        if not text:
            return {"ok": False, "error": "Enter a command first."}

        user_entry = {
            "id": self._next_id("msg"),
            "role": "user",
            "text": text,
            "source": "text",
            "timestamp": _now_iso(),
            "action": "",
            "confirmation_required": False,
            "response_type": "user",
            "latency_ms": 0.0,
        }
        with self._state_lock:
            self._conversation.append(user_entry)
            self._conversation = self._conversation[-120:]
            self._last_command = text
            self._mascot_state = "thinking"
            self._assistant_state = "thinking"
            self._active_task = "Processing request"
            self._status_text = "Thinking…"
            self._last_error = ""
        self._broadcast_state()

        started = time.monotonic()
        try:
            with self._pipeline_lock:
                self._last_executed_steps = []
                response = self.pipeline.process(
                    text,
                    channel="text",
                    allow_pending_confirmation=True,
                )
                steps = list(self._last_executed_steps)
                resolution = self.pipeline.last_resolution
                self.memory.remember("last_command", text)
        except Exception as exc:
            self.logger.exception("Desktop text command failed: %s", exc)
            reply_text = "I encountered an internal error while processing that request."
            elapsed = (time.monotonic() - started) * 1000.0
            with self._state_lock:
                self._mascot_state = "limit"
                self._assistant_state = "limit"
                self._active_task = ""
                self._last_error = reply_text
                self._status_text = reply_text
                self._conversation.append(
                    {
                        "id": self._next_id("msg"),
                        "role": "assistant",
                        "text": reply_text,
                        "source": "text",
                        "timestamp": _now_iso(),
                        "action": "error",
                        "confirmation_required": False,
                        "response_type": "error",
                        "latency_ms": round(elapsed, 1),
                    }
                )
                self._record_activity(
                    command=text,
                    intent="error",
                    capability="",
                    result=reply_text,
                    status="error",
                    duration_ms=elapsed,
                )
            self._broadcast_state()
            return {"ok": False, "error": reply_text}

        self._apply_command_result(
            command=text,
            source="text",
            response=response,
            steps=steps,
            resolution=resolution,
            record_user=False,
        )
        return {"ok": True, "response": response.display_text, "action": response.action}

    def confirm_pending(self, approved: bool) -> dict[str, Any]:
        return self.submit_text("yes" if approved else "cancel")

    def clear_conversation(self) -> dict[str, Any]:
        with self._state_lock:
            self._conversation = []
        self.memory.remember("conversation_context", [])
        self._broadcast_state()
        return {"ok": True}

    def _apply_command_result(
        self,
        *,
        command: str,
        source: str,
        response: PipelineResponse | AssistantResponse,
        steps: list[dict[str, Any]],
        resolution: Any,
        record_user: bool = False,
    ) -> None:
        display_text = str(response.display_text or "").strip() or "Done."
        action = str(getattr(response, "action", "") or "unknown")
        confirmation_required = bool(getattr(response, "confirmation_required", False)) or display_text.endswith("?")
        resp_type = getattr(response, "response_type", ResponseType.CONVERSATION)
        resp_type_val = resp_type.value if hasattr(resp_type, "value") else str(resp_type or "conversation")
        error_code = str(getattr(response, "error_code", "") or "")
        latency_ms = float(getattr(response, "latency_ms", 0.0) or 0.0)

        step_failed = any(not s.get("success", True) for s in steps)
        is_error = resp_type == ResponseType.ERROR or bool(error_code) or step_failed or _looks_like_error_text(display_text)

        if confirmation_required:
            next_mascot = "thinking"
            next_assistant = "clarify"
            activity_status = "confirmation"
        elif is_error:
            next_mascot = "limit"
            next_assistant = "limit"
            activity_status = "error"
        elif action == "cancel_pending":
            next_mascot = "idle"
            next_assistant = "idle"
            activity_status = "cancelled"
        else:
            next_mascot = "done"
            next_assistant = "done"
            activity_status = "success"

        selected_intent = action
        if resolution is not None and getattr(resolution, "selected", None) is not None:
            selected_intent = str(resolution.selected.action or action)

        executed_capability = ", ".join(s["action"] for s in steps if s.get("action")) or action

        with self._state_lock:
            if record_user:
                self._conversation.append(
                    {
                        "id": self._next_id("msg"),
                        "role": "user",
                        "text": command,
                        "source": source,
                        "timestamp": _now_iso(),
                        "action": "",
                        "confirmation_required": False,
                        "response_type": "user",
                        "latency_ms": 0.0,
                    }
                )
            self._conversation.append(
                {
                    "id": self._next_id("msg"),
                    "role": "assistant",
                    "text": display_text,
                    "source": source,
                    "timestamp": _now_iso(),
                    "action": action,
                    "confirmation_required": confirmation_required,
                    "response_type": resp_type_val,
                    "latency_ms": round(latency_ms, 1),
                }
            )
            self._conversation = self._conversation[-120:]
            self._last_command = command
            self._last_intent = selected_intent
            self._active_task = ""
            self._mascot_state = next_mascot
            self._assistant_state = next_assistant
            self._status_text = _sanitize_activity_text(display_text, 96)
            self._last_error = display_text if is_error else ""
            self._record_activity(
                command=command,
                intent=selected_intent,
                capability=executed_capability,
                result=display_text,
                status=activity_status,
                duration_ms=latency_ms,
            )
        self._broadcast_state()

    def _record_activity(
        self,
        *,
        command: str,
        intent: str,
        capability: str,
        result: str,
        status: str,
        duration_ms: float,
    ) -> None:
        self._activity.appendleft(
            {
                "id": self._next_id("act"),
                "timestamp": _now_iso(),
                "command": _sanitize_activity_text(command, 140),
                "intent": str(intent or "unknown"),
                "capability": str(capability or ""),
                "result": _sanitize_activity_text(result, 220),
                "status": status,
                "duration_ms": round(float(duration_ms or 0.0), 1),
            }
        )

    # ------------------------------------------------------------ voice control

    def start_voice(self) -> dict[str, Any]:
        with self._voice_lock:
            if self._voice_thread is not None and self._voice_thread.is_alive():
                return {"ok": True, "already_running": True}
            from ben_assistant.voice import VoiceConfig, VoiceInstanceLock, run_voice_loop
            from ben_assistant.voice_router import process_voice_text

            lock = VoiceInstanceLock()
            if not lock.acquire():
                message = "Another BEN voice session is already using the microphone."
                with self._state_lock:
                    self._mic_status = "unavailable"
                    self._last_error = message
                    self._mascot_state = "limit"
                    self._assistant_state = "limit"
                    self._status_text = message
                self._broadcast_state()
                return {"ok": False, "error": message}

            self._voice_instance_lock = lock
            self._voice_stop_event.clear()
            settings = self.get_settings()
            profile = self.pipeline.profiles.active()

            voice_config = VoiceConfig(
                model_size=str(settings["stt_model"]),
                device=str(settings["stt_device"]),
                compute_type=str(settings["stt_compute_type"]),
                language=None if str(settings["language"]).lower() == "auto" else str(settings["language"]),
                input_device=settings["mic_device"],
                energy_threshold=float(settings["energy_threshold"]),
                silence_seconds=float(settings["silence_seconds"]),
                follow_up_window_seconds=float(settings["follow_up_window_seconds"]),
                open_room_noise_suppression=bool(settings["open_room_noise_suppression"]),
                speaker_ducking=bool(settings["speaker_ducking"]),
                tts_rate=int(settings["tts_rate"]),
                tts_volume=float(settings["tts_volume"]),
            )
            tts_enabled = bool(settings["tts_enabled"])
            wake_word = None if not bool(settings.get("wake_word_required")) else "ben"

            with self._state_lock:
                self._mic_status = "starting"
                self._mascot_state = "thinking"
                self._assistant_state = "thinking"
                self._active_task = "Starting microphone and speech recognition"
                self._status_text = "Initializing voice…"
                self._last_error = ""
            self._broadcast_state()

            def handle_voice_text(command: str):
                with self._pipeline_lock:
                    self._last_executed_steps = []
                    self.pipeline.last_response = None
                    reply, should_exit = process_voice_text(
                        command,
                        controller=self.controller,
                        memory=self.memory,
                        logger=self.logger,
                        wake_word=wake_word or "ben",
                        chrome_controller=self.chrome_controller,
                        app_controller=self.app_controller,
                        brain_backend=self.brain_backend,
                        brain_model=self.brain_model,
                        pipeline=self.pipeline,
                    )
                    response = self.pipeline.last_response
                    steps = list(self._last_executed_steps)
                    resolution = self.pipeline.last_resolution
                if response is None or response.display_text != reply:
                    response = PipelineResponse(
                        reply,
                        should_speak=bool(reply),
                        response_type=ResponseType.ERROR if _looks_like_error_text(reply) else ResponseType.CONVERSATION,
                        action="voice",
                    )
                self._apply_command_result(
                    command=command,
                    source="voice",
                    response=response,
                    steps=steps,
                    resolution=resolution,
                    record_user=False,
                )
                return response, should_exit

            def on_user_speech(transcript: str) -> None:
                with self._state_lock:
                    self._conversation.append(
                        {
                            "id": self._next_id("msg"),
                            "role": "user",
                            "text": transcript,
                            "source": "voice",
                            "timestamp": _now_iso(),
                            "action": "",
                            "confirmation_required": False,
                            "response_type": "user",
                            "latency_ms": 0.0,
                        }
                    )
                    self._conversation = self._conversation[-120:]
                    self._last_command = transcript
                self._broadcast_state()

            def on_runtime_ready(runtime: Any) -> None:
                mic = getattr(runtime, "mic", None)
                if mic is None:
                    return
                diag = getattr(mic, "last_diagnostics", None)
                info = self._probe_selected_device(getattr(mic, "input_device", None))
                if getattr(mic, "device_sample_rate", None):
                    info["sample_rate"] = int(mic.device_sample_rate)
                if getattr(mic, "environment", None):
                    info["environment"] = str(mic.environment)
                with self._state_lock:
                    self._current_device = info
                    if diag is not None:
                        self._last_diagnostics = {
                            "vad_engine": getattr(diag, "vad_engine", "unknown"),
                            "vad_frame_samples": getattr(diag, "vad_frame_samples", 512),
                            "noise_floor": round(float(getattr(diag, "noise_floor", 0.0)), 6),
                            "rms": round(float(getattr(diag, "rms", 0.0)), 6),
                            "resampler_used": bool(getattr(diag, "resampler_used", False)),
                            "noise_suppression_applied": bool(getattr(diag, "noise_suppression_applied", False)),
                            "snr_estimate_db": round(float(getattr(diag, "snr_estimate_db", 0.0)), 1),
                        }
                self._broadcast_state()

            def on_audio_level(level: float) -> None:
                clamped = round(max(0.0, min(1.0, float(level))), 3)
                with self._state_lock:
                    self._audio_level = clamped
                self._emit("audio_level", {"level": clamped})

            def worker() -> None:
                exit_reason = "USER_REQUESTED_STOP"
                try:
                    exit_reason = run_voice_loop(
                        handle_voice_text,
                        config=voice_config,
                        wake_word=wake_word or "ben",
                        logger=self.logger,
                        startup_greeting=profile.startup_greeting,
                        hud=self._hud_bridge,
                        dialogue_answer_expected=self.pipeline.booking.voice_reply_context,
                        stop_event=self._voice_stop_event,
                        on_audio_level=on_audio_level,
                        on_runtime_ready=on_runtime_ready,
                        on_user_speech=on_user_speech,
                        tts_enabled=tts_enabled,
                    )
                except Exception as exc:
                    self.logger.exception("Desktop voice worker failed: %s", exc)
                    exit_reason = "INTERNAL_FATAL_ERROR"
                finally:
                    self._release_voice_lock()
                    failed = exit_reason in {"STARTUP_FAILURE", "INTERNAL_FATAL_ERROR"}
                    with self._state_lock:
                        self._listening = False
                        self._audio_level = 0.0
                        self._active_task = ""
                        self._mic_status = "error" if failed else "inactive"
                        self._mascot_state = "limit" if failed else "idle"
                        self._assistant_state = "limit" if failed else "idle"
                        if failed:
                            msg = "Voice mode could not start or stopped unexpectedly."
                            self._last_error = msg
                            self._status_text = msg
                        else:
                            self._status_text = profile.startup_greeting
                    self._broadcast_state()

            self._voice_thread = threading.Thread(target=worker, name="ben-desktop-voice", daemon=True)
            self._voice_thread.start()
            return {"ok": True}

    def stop_voice(self, timeout: float = 4.0) -> dict[str, Any]:
        with self._voice_lock:
            self._voice_stop_event.set()
            thread = self._voice_thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=timeout)
        with self._voice_lock:
            if self._voice_thread is thread and (thread is None or not thread.is_alive()):
                self._voice_thread = None
                self._release_voice_lock()
        with self._state_lock:
            self._listening = False
            self._audio_level = 0.0
            self._mic_status = "inactive"
            self._active_task = ""
            if self._assistant_state == "listening":
                self._mascot_state = "idle"
                self._assistant_state = "idle"
                self._status_text = self.pipeline.profiles.active().startup_greeting
        self._broadcast_state()
        return {"ok": True}

    def _release_voice_lock(self) -> None:
        lock = self._voice_instance_lock
        self._voice_instance_lock = None
        if lock is not None:
            try:
                lock.release()
            except Exception:
                pass

    def handle_voice_hud_event(self, state: str, text: str = "", module: str = "") -> None:
        normalized = str(state or "idle").lower().strip()
        with self._state_lock:
            if normalized == "listening":
                # Explicitly preserve non-working mascot animation while indicating listening state clearly.
                self._listening = True
                self._mic_status = "listening"
                self._mascot_state = "idle"
                self._assistant_state = "listening"
                self._active_task = "Listening for voice command"
                self._status_text = "Listening…"
            elif normalized == "processing":
                self._listening = False
                self._mic_status = "processing"
                self._mascot_state = "thinking"
                self._assistant_state = "thinking"
                self._active_task = f"{module}: Understanding speech" if module else "Understanding speech"
                self._status_text = "Thinking…"
            elif normalized in {"executing"}:
                self._listening = False
                self._mic_status = "processing"
                self._mascot_state = "working"
                self._assistant_state = "working"
                self._active_task = text or "Executing command"
                self._status_text = "Working…"
            elif normalized == "speaking":
                self._listening = False
                self._audio_level = 0.0
                if self._mascot_state not in {"limit", "done"}:
                    self._mascot_state = "done"
                self._assistant_state = "speaking"
                self._status_text = _sanitize_activity_text(text, 96) or "Responding…"
            elif normalized in {"clarify", "clarification"}:
                self._listening = False
                self._mic_status = "processing"
                self._mascot_state = "thinking"
                self._assistant_state = "clarify"
                self._active_task = "Waiting for confirmation"
                self._status_text = _sanitize_activity_text(text, 96) or "Waiting for confirmation"
            elif normalized in {"error", "error_recovery"}:
                self._listening = False
                self._mic_status = "reconnecting" if "reconnect" in text.lower() else "error"
                self._mascot_state = "limit"
                self._assistant_state = "limit"
                self._last_error = text or "Voice error recovery"
                self._status_text = _sanitize_activity_text(self._last_error, 96)
            else:
                self._listening = False
                self._audio_level = 0.0
                self._mic_status = "inactive"
                self._mascot_state = "idle"
                self._assistant_state = "idle"
                self._active_task = ""
                if text:
                    self._status_text = _sanitize_activity_text(text, 96)
        self._broadcast_state()

    def handle_voice_log(self, text: str, level: str = "info", module: str = "") -> None:
        if self.logger and text:
            self.logger.info("Desktop UI log [%s/%s]: %s", level, module or "Voice", text)

    # ------------------------------------------------------------ capabilities

    def get_capabilities(self) -> dict[str, Any]:
        packs: dict[str, list[dict[str, Any]]] = {}
        items: list[dict[str, Any]] = []
        for name in self.pipeline.registry.names():
            cap = self.pipeline.registry.require(name)
            enabled = True
            if cap.availability_check is not None:
                try:
                    enabled = bool(cap.availability_check())
                except Exception:
                    enabled = False
            entry = {
                "name": cap.name,
                "category": cap.pack or "CorePack",
                "description": _format_capability_description(cap),
                "enabled": enabled,
                "risk": cap.risk.value,
                "requires_confirmation": bool(cap.requires_confirmation),
                "resource_lock": cap.resource_lock,
                "information_action": bool(cap.information_action),
                "planner_visible": bool(cap.planner_visible),
                "required_arguments": list(cap.required_arguments),
                "arguments": {k: v.__name__ for k, v in cap.argument_schema.items()},
                "examples": list(cap.examples),
            }
            items.append(entry)
            packs.setdefault(entry["category"], []).append(entry)
        categories = [
            {"category": cat, "count": len(entries), "items": entries}
            for cat, entries in sorted(packs.items())
        ]
        return {"total": len(items), "categories": categories}

    # ------------------------------------------------------------ audio/mics

    def list_microphones(self) -> list[dict[str, Any]]:
        try:
            import sounddevice as sd
            from ben_assistant.voice import detect_audio_environment

            devices = sd.query_devices()
            result: list[dict[str, Any]] = []
            for idx, dev in enumerate(devices):
                if int(dev.get("max_input_channels") or 0) <= 0:
                    continue
                env = detect_audio_environment(sd, idx)
                result.append(
                    {
                        "id": idx,
                        "name": str(dev.get("name") or f"Input {idx}"),
                        "channels": int(dev.get("max_input_channels") or 1),
                        "default_samplerate": int(float(dev.get("default_samplerate") or 16000)),
                        "environment": str(env),
                    }
                )
            return result
        except Exception:
            return []

    def _probe_selected_device(self, device_override: int | str | None = None) -> dict[str, Any]:
        settings = self.memory.get_preference("ui_settings") or {}
        requested = device_override if device_override is not None else settings.get("mic_device")
        try:
            import sounddevice as sd
            from ben_assistant.voice import choose_input_device, detect_audio_environment

            idx = requested if requested not in {None, ""} else choose_input_device(sd, sample_rate=16000)
            dev = sd.query_devices(idx) if idx is not None else sd.query_devices(kind="input")
            env = detect_audio_environment(sd, idx)
            return {
                "id": idx,
                "name": str(dev.get("name") or "Default Microphone"),
                "sample_rate": int(float(dev.get("default_samplerate") or 16000)),
                "environment": str(env),
            }
        except Exception:
            return {
                "id": None,
                "name": "Unavailable",
                "sample_rate": None,
                "environment": "unknown",
            }

    # --------------------------------------------------------------- settings

    def get_settings(self) -> dict[str, Any]:
        saved = dict(self.memory.get_preference("ui_settings") or {})
        active_profile = self.pipeline.profiles.active()
        return {
            "mic_device": saved.get("mic_device"),
            "available_mics": self.list_microphones(),
            "energy_threshold": float(saved.get("energy_threshold", self.config.energy_threshold)),
            "silence_seconds": float(saved.get("silence_seconds", self.config.silence_seconds)),
            "follow_up_window_seconds": float(saved.get("follow_up_window_seconds", self.config.follow_up_seconds)),
            "open_room_noise_suppression": bool(saved.get("open_room_noise_suppression", True)),
            "speaker_ducking": bool(saved.get("speaker_ducking", True)),
            "wake_word_required": bool(saved.get("wake_word_required", self.config.wake_word_required)),
            "stt_model": str(saved.get("stt_model", self.config.stt_model)),
            "stt_device": str(saved.get("stt_device", self.config.stt_device)),
            "stt_compute_type": str(saved.get("stt_compute_type", self.config.stt_compute_type)),
            "language": str(saved.get("language", self.config.language)),
            "tts_enabled": bool(saved.get("tts_enabled", True)),
            "tts_rate": int(saved.get("tts_rate", active_profile.tts_rate)),
            "tts_volume": float(saved.get("tts_volume", active_profile.tts_volume)),
            "active_profile": active_profile.id,
            "available_profiles": [
                {
                    "id": p.id,
                    "display_name": p.display_name,
                    "response_style": p.response_style,
                    "persona": p.persona,
                    "hud_colors": dict(p.hud_colors),
                }
                for p in self.pipeline.profiles.profiles.values()
            ],
            "auto_start_voice": bool(saved.get("auto_start_voice", False)),
            "follow_pointer": bool(saved.get("follow_pointer", True)),
            "reduced_motion": bool(saved.get("reduced_motion", False)),
            "floating_enabled": bool(saved.get("floating_enabled", False)),
            "floating_on_top": bool(saved.get("floating_on_top", True)),
            "floating_x": saved.get("floating_x"),
            "floating_y": saved.get("floating_y"),
        }

    def update_settings(self, patch: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(patch, dict):
            return {"ok": False, "error": "Invalid settings payload."}

        current = self.get_settings()
        saved = dict(self.memory.get_preference("ui_settings") or {})

        if "mic_device" in patch:
            raw_dev = patch["mic_device"]
            if raw_dev in {None, "", "auto"}:
                saved["mic_device"] = None
            elif isinstance(raw_dev, int):
                saved["mic_device"] = raw_dev
            elif isinstance(raw_dev, str):
                saved["mic_device"] = int(raw_dev) if raw_dev.isdigit() else raw_dev

        if "energy_threshold" in patch:
            saved["energy_threshold"] = max(0.0002, min(0.05, float(patch["energy_threshold"])))
        if "silence_seconds" in patch:
            saved["silence_seconds"] = max(0.4, min(5.0, float(patch["silence_seconds"])))
        if "follow_up_window_seconds" in patch:
            saved["follow_up_window_seconds"] = max(1.0, min(15.0, float(patch["follow_up_window_seconds"])))
        if "open_room_noise_suppression" in patch:
            saved["open_room_noise_suppression"] = bool(patch["open_room_noise_suppression"])
        if "speaker_ducking" in patch:
            saved["speaker_ducking"] = bool(patch["speaker_ducking"])
        if "wake_word_required" in patch:
            saved["wake_word_required"] = bool(patch["wake_word_required"])

        if "stt_model" in patch:
            model = str(patch["stt_model"]).strip().lower()
            if model in {"tiny", "base", "small", "medium"}:
                saved["stt_model"] = model
        if "stt_device" in patch:
            dev = str(patch["stt_device"]).strip().lower()
            if dev in {"auto", "cpu", "cuda"}:
                saved["stt_device"] = dev
        if "stt_compute_type" in patch:
            ct = str(patch["stt_compute_type"]).strip().lower()
            if ct in {"int8", "float16", "float32"}:
                saved["stt_compute_type"] = ct
        if "language" in patch:
            lang = str(patch["language"] or "en").strip().lower()
            saved["language"] = lang or "en"

        if "tts_enabled" in patch:
            saved["tts_enabled"] = bool(patch["tts_enabled"])
        if "tts_rate" in patch:
            saved["tts_rate"] = max(100, min(260, int(patch["tts_rate"])))
        if "tts_volume" in patch:
            saved["tts_volume"] = max(0.0, min(1.0, float(patch["tts_volume"])))

        if "auto_start_voice" in patch:
            saved["auto_start_voice"] = bool(patch["auto_start_voice"])
        if "follow_pointer" in patch:
            saved["follow_pointer"] = bool(patch["follow_pointer"])
        if "reduced_motion" in patch:
            saved["reduced_motion"] = bool(patch["reduced_motion"])
        if "floating_enabled" in patch:
            saved["floating_enabled"] = bool(patch["floating_enabled"])
        if "floating_on_top" in patch:
            saved["floating_on_top"] = bool(patch["floating_on_top"])
        if "floating_x" in patch:
            raw_x = patch["floating_x"]
            saved["floating_x"] = int(raw_x) if raw_x is not None else None
        if "floating_y" in patch:
            raw_y = patch["floating_y"]
            saved["floating_y"] = int(raw_y) if raw_y is not None else None

        if "active_profile" in patch:
            requested_profile = str(patch["active_profile"] or "default").strip().lower()
            if requested_profile in self.pipeline.profiles.profiles:
                self.pipeline.profiles.activate(requested_profile)

        self.memory.remember_preference("ui_settings", saved)
        updated = self.get_settings()
        with self._state_lock:
            self._current_device = self._probe_selected_device()
        voice_keys = {
            "mic_device",
            "energy_threshold",
            "silence_seconds",
            "follow_up_window_seconds",
            "open_room_noise_suppression",
            "speaker_ducking",
            "wake_word_required",
            "stt_model",
            "stt_device",
            "stt_compute_type",
            "language",
            "tts_enabled",
            "tts_rate",
            "tts_volume",
        }
        voice_running = self._voice_thread is not None and self._voice_thread.is_alive()
        restart_required = bool(voice_running and (voice_keys & set(patch.keys())))
        if current != updated:
            self._emit("settings", updated)
            self._broadcast_state()
        if "floating_on_top" in patch and self._window_controller is not None:
            try:
                self._window_controller.set_floating_on_top(bool(updated["floating_on_top"]))
            except Exception:
                pass
        if "floating_enabled" in patch:
            want_floating = bool(updated["floating_enabled"])
            if want_floating and not self._floating_active:
                self.set_floating_enabled(True)
            elif not want_floating and self._floating_active:
                self.set_floating_enabled(False)
        return {"ok": True, "settings": updated, "restart_voice_required": restart_required}

    # -------------------------------------------------------- floating window

    def register_window_controller(self, controller: Any) -> None:
        with self._state_lock:
            self._window_controller = controller

    def set_floating_enabled(self, enabled: bool) -> dict[str, Any]:
        want = bool(enabled)
        saved = dict(self.memory.get_preference("ui_settings") or {})
        saved["floating_enabled"] = want
        self.memory.remember_preference("ui_settings", saved)

        controller = self._window_controller
        if controller is not None:
            if want:
                controller.enable_floating()
            else:
                controller.disable_floating()

        with self._state_lock:
            self._floating_active = want
        updated = self.get_settings()
        self._emit("settings", updated)
        self._broadcast_state()
        return {"ok": True, "floating_active": want, "settings": updated}

    def hide_floating(self) -> dict[str, Any]:
        saved = dict(self.memory.get_preference("ui_settings") or {})
        saved["floating_enabled"] = False
        self.memory.remember_preference("ui_settings", saved)
        controller = self._window_controller
        if controller is not None:
            controller.hide_floating()
        with self._state_lock:
            self._floating_active = False
        updated = self.get_settings()
        self._emit("settings", updated)
        self._broadcast_state()
        return {"ok": True, "floating_active": False}

    def on_floating_window_closed(self) -> None:
        saved = dict(self.memory.get_preference("ui_settings") or {})
        if saved.get("floating_enabled"):
            saved["floating_enabled"] = False
            self.memory.remember_preference("ui_settings", saved)
        with self._state_lock:
            was_active = self._floating_active
            self._floating_active = False
        if was_active:
            self._emit("settings", self.get_settings())
            self._broadcast_state()

    def set_floating_on_top(self, on_top: bool) -> dict[str, Any]:
        want = bool(on_top)
        saved = dict(self.memory.get_preference("ui_settings") or {})
        saved["floating_on_top"] = want
        self.memory.remember_preference("ui_settings", saved)
        controller = self._window_controller
        if controller is not None:
            controller.set_floating_on_top(want)
        updated = self.get_settings()
        self._emit("settings", updated)
        self._broadcast_state()
        return {"ok": True, "floating_on_top": want}

    def save_floating_position(self, x: int | None, y: int | None) -> dict[str, Any]:
        saved = dict(self.memory.get_preference("ui_settings") or {})
        saved["floating_x"] = int(x) if x is not None else None
        saved["floating_y"] = int(y) if y is not None else None
        self.memory.remember_preference("ui_settings", saved)
        updated = self.get_settings()
        self._emit("settings", updated)
        self._broadcast_state()
        return {"ok": True, "floating_x": saved["floating_x"], "floating_y": saved["floating_y"]}

    def open_dashboard(self, section: str = "home") -> dict[str, Any]:
        allowed = {"home", "conversation", "capabilities", "activity", "settings", "about"}
        target = section if section in allowed else "home"
        controller = self._window_controller
        if controller is not None:
            controller.open_dashboard()
        self._emit("navigate", {"section": target})
        return {"ok": True, "section": target}

    def start_floating_drag(self) -> dict[str, Any]:
        controller = self._window_controller
        if controller is None:
            return {"ok": False, "error": "Floating window controller unavailable."}
        started = bool(controller.start_floating_drag())
        return {"ok": started}

    def request_exit(self) -> dict[str, Any]:
        controller = self._window_controller
        if controller is not None:
            threading.Thread(target=controller.exit_app, name="ben-exit", daemon=True).start()
        else:
            self.shutdown()
        return {"ok": True}

    # ------------------------------------------------------------ system info

    def get_system_info(self) -> dict[str, Any]:
        battery_percent: int | None = None
        battery_plugged: bool | None = None
        cpu_percent: float | None = None
        ram_percent: float | None = None
        try:
            import psutil

            cpu_percent = round(float(psutil.cpu_percent(interval=None)), 1)
            ram_percent = round(float(psutil.virtual_memory().percent), 1)
            bat = psutil.sensors_battery()
            if bat is not None:
                battery_percent = int(round(float(bat.percent)))
                battery_plugged = bool(bat.power_plugged)
        except Exception:
            pass

        settings = self.get_settings()
        return {
            "os": f"{platform.system()} {platform.release()}",
            "python": platform.python_version(),
            "cpu_percent": cpu_percent,
            "ram_percent": ram_percent,
            "battery_percent": battery_percent,
            "battery_plugged": battery_plugged,
            "stt_model": settings["stt_model"],
            "stt_device": settings["stt_device"],
            "capabilities_count": len(self.pipeline.registry.names()),
            "brain_backend": self.brain_backend,
            "diagnostics": dict(self._last_diagnostics),
        }

    def shutdown(self) -> None:
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
        self.stop_voice(timeout=3.0)
        self._emit("shutdown", {})


def _default_ui_dist_dir() -> Path:
    return Path(__file__).resolve().parent / "ui" / "dist"


class BenDesktopServer:
    """Loopback-only HTTP + SSE server backing the pywebview desktop UI."""

    def __init__(
        self,
        backend: BenDesktopBackend,
        *,
        dist_dir: Path | None = None,
        token: str | None = None,
    ) -> None:
        self.backend = backend
        self.dist_dir = Path(dist_dir) if dist_dir is not None else _default_ui_dist_dir()
        self.token = token or secrets.token_urlsafe(24)
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        if self._httpd is None:
            raise RuntimeError("Desktop server is not started.")
        return int(self._httpd.server_address[1])

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/?token={self.token}"

    @property
    def floating_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/?mode=floating&token={self.token}"

    def start(self) -> "BenDesktopServer":
        if self._httpd is not None:
            return self
        server_ref = self

        class RequestHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _authorized(self, parsed_url) -> bool:
                header_token = self.headers.get("X-Ben-Token", "")
                query_token = (parse_qs(parsed_url.query).get("token") or [""])[0]
                candidate = header_token or query_token
                return bool(candidate) and secrets.compare_digest(candidate, server_ref.token)

            def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def _read_json(self) -> dict[str, Any]:
                length = int(self.headers.get("Content-Length") or 0)
                if length <= 0 or length > 65536:
                    return {}
                raw = self.rfile.read(length)
                try:
                    data = json.loads(raw.decode("utf-8"))
                    return data if isinstance(data, dict) else {}
                except Exception:
                    return {}

            def do_GET(self) -> None:  # noqa: N802
                parsed = urlparse(self.path)
                path = parsed.path

                if path == "/api/health":
                    self._send_json({"ok": True})
                    return

                if path.startswith("/api/"):
                    if not self._authorized(parsed):
                        self._send_json({"error": "Unauthorized"}, HTTPStatus.UNAUTHORIZED)
                        return
                    if path == "/api/state":
                        self._send_json(
                            {
                                "state": server_ref.backend.get_state_snapshot(),
                                "settings": server_ref.backend.get_settings(),
                                "system": server_ref.backend.get_system_info(),
                            }
                        )
                        return
                    if path == "/api/capabilities":
                        self._send_json(server_ref.backend.get_capabilities())
                        return
                    if path == "/api/settings":
                        self._send_json(server_ref.backend.get_settings())
                        return
                    if path == "/api/system":
                        self._send_json(server_ref.backend.get_system_info())
                        return
                    if path == "/api/events":
                        self._handle_sse()
                        return
                    self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
                    return

                self._serve_static(path)

            def do_POST(self) -> None:  # noqa: N802
                parsed = urlparse(self.path)
                if not parsed.path.startswith("/api/"):
                    self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
                    return
                if not self._authorized(parsed):
                    self._send_json({"error": "Unauthorized"}, HTTPStatus.UNAUTHORIZED)
                    return
                body = self._read_json()
                path = parsed.path
                if path == "/api/command":
                    text = str(body.get("text") or "")
                    self._send_json(server_ref.backend.submit_text(text))
                    return
                if path == "/api/confirm":
                    approved = bool(body.get("approved"))
                    self._send_json(server_ref.backend.confirm_pending(approved))
                    return
                if path == "/api/conversation/clear":
                    self._send_json(server_ref.backend.clear_conversation())
                    return
                if path == "/api/voice/start":
                    self._send_json(server_ref.backend.start_voice())
                    return
                if path == "/api/voice/stop":
                    self._send_json(server_ref.backend.stop_voice())
                    return
                if path == "/api/settings":
                    self._send_json(server_ref.backend.update_settings(body))
                    return
                if path == "/api/mics/refresh":
                    mics = server_ref.backend.list_microphones()
                    self._send_json({"ok": True, "available_mics": mics})
                    return
                if path == "/api/floating/enable":
                    self._send_json(server_ref.backend.set_floating_enabled(True))
                    return
                if path == "/api/floating/disable":
                    self._send_json(server_ref.backend.set_floating_enabled(False))
                    return
                if path == "/api/floating/hide":
                    self._send_json(server_ref.backend.hide_floating())
                    return
                if path == "/api/floating/on-top":
                    self._send_json(server_ref.backend.set_floating_on_top(bool(body.get("on_top", True))))
                    return
                if path == "/api/floating/open-dashboard":
                    self._send_json(server_ref.backend.open_dashboard(str(body.get("section") or "home")))
                    return
                if path == "/api/floating/start-drag":
                    self._send_json(server_ref.backend.start_floating_drag())
                    return
                if path == "/api/floating/position":
                    raw_x = body.get("x")
                    raw_y = body.get("y")
                    x_val = int(raw_x) if raw_x is not None else None
                    y_val = int(raw_y) if raw_y is not None else None
                    self._send_json(server_ref.backend.save_floating_position(x_val, y_val))
                    return
                if path == "/api/app/exit":
                    self._send_json(server_ref.backend.request_exit())
                    return
                self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

            def _handle_sse(self) -> None:
                sub = server_ref.backend.subscribe()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                try:
                    initial = json.dumps(
                        {
                            "type": "state",
                            "payload": server_ref.backend.get_state_snapshot(),
                            "ts": _now_iso(),
                        }
                    )
                    self.wfile.write(f"data: {initial}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    while not server_ref.backend._closed:
                        try:
                            event = sub.get(timeout=1.5)
                            encoded = json.dumps(event)
                            self.wfile.write(f"data: {encoded}\n\n".encode("utf-8"))
                            self.wfile.flush()
                        except queue.Empty:
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    server_ref.backend.unsubscribe(sub)

            def _serve_static(self, raw_path: str) -> None:
                rel = raw_path.lstrip("/") or "index.html"
                if ".." in Path(rel).parts:
                    self.send_error(HTTPStatus.FORBIDDEN)
                    return
                dist_root = server_ref.dist_dir.resolve()
                target = (dist_root / rel).resolve()
                if not str(target).startswith(str(dist_root)) or not target.is_file():
                    target = (dist_root / "index.html").resolve()
                if not target.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND, "Frontend bundle not found. Run npm run build in frontend/.")
                    return

                content = target.read_bytes()
                ctype, _ = mimetypes.guess_type(str(target))
                if target.name == "index.html":
                    ctype = "text/html; charset=utf-8"
                    html_text = content.decode("utf-8")
                    config_script = (
                        f'<script>window.__BEN_CONFIG__={json.dumps({"token": server_ref.token})};</script>'
                    )
                    html_text = html_text.replace("</head>", f"{config_script}</head>", 1)
                    content = html_text.encode("utf-8")

                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype or "application/octet-stream")
                self.send_header("Content-Length", str(len(content)))
                self.send_header("Cache-Control", "no-cache" if target.name == "index.html" else "max-age=3600")
                self.end_headers()
                self.wfile.write(content)

        class QuietHttpServer(ThreadingHTTPServer):
            def handle_error(self, request, client_address) -> None:  # noqa: ANN001
                import sys

                exc = sys.exc_info()[1]
                if isinstance(exc, (ConnectionError, OSError)):
                    return
                super().handle_error(request, client_address)

        self._httpd = QuietHttpServer(("127.0.0.1", 0), RequestHandler)
        self._httpd.daemon_threads = True
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            name="ben-desktop-http",
            daemon=True,
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        httpd = self._httpd
        self._httpd = None
        if httpd is not None:
            try:
                httpd.shutdown()
                httpd.server_close()
            except Exception:
                pass
        if self._thread is not None and self._thread.is_alive() and self._thread is not threading.current_thread():
            self._thread.join(timeout=2.0)
        self._thread = None
