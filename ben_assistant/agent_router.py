from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Iterable

from ben_assistant.memory import LearningMemory
from ben_assistant.capabilities import build_default_registry


VALID_MODULES = {
    "spotify", "chrome", "browser", "youtube", "whatsapp", "system", "app",
    "memory", "conversational", "booking", "news", "research", "productivity",
}
HIGH_RISK_ACTIONS = {
    ("system", "lock_pc"),
    ("system", "sleep_pc"),
    ("app", "close_app"),
}


@dataclass(frozen=True)
class AgentAction:
    module: str
    action: str
    parameters: dict[str, Any]


@dataclass(frozen=True)
class AgentPlan:
    thought_process: str
    actions: list[AgentAction]
    spoken_response: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "thought_process": self.thought_process,
            "actions": [
                {"module": action.module, "action": action.action, "parameters": dict(action.parameters)}
                for action in self.actions
            ],
            "spoken_response": self.spoken_response,
        }


def route_agent_command(
    text: str,
    memory: LearningMemory,
    backend: str = "none",
    model: str | None = None,
    logger=None,
) -> AgentPlan | None:
    """Return a structured automation plan for commands the regex router did not understand."""
    command = " ".join(str(text or "").strip().split())
    if not command:
        return None

    backend = (backend or "none").strip().lower()
    if backend == "ollama":
        try:
            return _route_with_ollama(command, memory, model=model)
        except AgentRouterError as exc:
            if logger:
                logger.info("Agent router failed: %s", exc)
    elif backend not in {"none", ""} and logger:
        logger.info("Unsupported agent backend: %s", backend)

    return _route_with_local_heuristics(command, memory)


def validate_agent_plan(payload: dict[str, Any]) -> AgentPlan:
    if not isinstance(payload, dict):
        raise AgentRouterError("Agent payload was not a JSON object")
    actions_payload = payload.get("actions")
    if not isinstance(actions_payload, list):
        raise AgentRouterError("Agent payload did not include an actions list")

    actions: list[AgentAction] = []
    for item in actions_payload:
        if not isinstance(item, dict):
            raise AgentRouterError("Agent action was not an object")
        module = str(item.get("module") or "").strip().lower()
        action = str(item.get("action") or "").strip()
        parameters = item.get("parameters") or {}
        if module not in VALID_MODULES:
            raise AgentRouterError(f"Unsupported agent module: {module}")
        if not action:
            raise AgentRouterError("Agent action name was empty")
        if not isinstance(parameters, dict):
            raise AgentRouterError("Agent action parameters must be an object")
        registry = build_default_registry()
        capability_name = action if registry.resolve(action) is not None else _capability_name(module, action, parameters)
        if registry.resolve(capability_name) is None:
            raise AgentRouterError(f"Unsupported or unimplemented agent action: {module}.{action}")
        actions.append(AgentAction(module=module, action=action, parameters=parameters))

    thought_process = str(payload.get("thought_process") or "").strip()
    spoken_response = str(payload.get("spoken_response") or "").strip()
    return AgentPlan(thought_process=thought_process, actions=actions, spoken_response=spoken_response)


def high_risk_actions(actions: Iterable[AgentAction]) -> list[AgentAction]:
    risky: list[AgentAction] = []
    for action in actions:
        normalized = _canonical_action_name(action.module, action.action)
        if (action.module, normalized) in HIGH_RISK_ACTIONS:
            risky.append(AgentAction(action.module, normalized, action.parameters))
    return risky


def _route_with_ollama(command: str, memory: LearningMemory, model: str | None = None) -> AgentPlan:
    payload = {
        "model": model or os.getenv("BEN_OLLAMA_MODEL", "llama3.2"),
        "prompt": _agent_prompt(command, memory.preferences()),
        "stream": False,
        "format": "json",
    }
    request = urllib.request.Request(
        os.getenv("BEN_OLLAMA_URL", "http://localhost:11434/api/generate"),
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=float(os.getenv("BEN_OLLAMA_TIMEOUT", "45"))) as response:
            data = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise AgentRouterError(f"Ollama agent route failed: {exc}") from exc

    raw_response = str(data.get("response") or "").strip()
    try:
        return validate_agent_plan(json.loads(raw_response))
    except json.JSONDecodeError as exc:
        raise AgentRouterError("Ollama agent did not return valid JSON") from exc


def _route_with_local_heuristics(command: str, memory: LearningMemory) -> AgentPlan | None:
    text = command.lower()
    preferences = memory.preferences()
    actions: list[AgentAction] = []

    if re.search(r"\b(my usual|usual volume|preferred volume)\b", text):
        level = _safe_int(preferences.get("preferred_volume"), default=35)
        actions.append(AgentAction("system", "set_system_volume", {"level": level}))

    wants_favorite_playlist = "favorite playlist" in text or "preferred playlist" in text
    ready_to_code = re.search(r"\b(ready to code|start coding|coding mode|code mode)\b", text)
    if wants_favorite_playlist or ready_to_code:
        playlist = str(preferences.get("favorite_playlist") or preferences.get("preferred_playlist") or "chill vibes")
        actions.append(AgentAction("spotify", "play_playlist", {"query": playlist}))

    if re.search(r"\b(clear my screen|clean my screen|hide chrome|clear the screen)\b", text):
        actions.append(AgentAction("chrome", "minimize", {}))

    if not actions:
        return None

    return AgentPlan(
        thought_process="Use saved preferences where available, then sequence desktop actions in the order requested.",
        actions=actions,
        spoken_response=_chain_acknowledgement(actions),
    )


def _chain_acknowledgement(actions: list[AgentAction]) -> str:
    if len(actions) > 1:
        modules = [action.module for action in actions]
        if "spotify" in modules and "chrome" in modules:
            return "On it - playlist, then clearing the desktop."
        return "On it - running the sequence."
    return "On it."


def _agent_prompt(command: str, preferences: dict[str, Any]) -> str:
    pref_text = json.dumps(preferences or {}, ensure_ascii=True, separators=(",", ":"))
    allowed_schema = json.dumps(build_default_registry().planner_schema(), ensure_ascii=True, separators=(",", ":"))
    return (
        "You are Ben, a local Windows desktop automation agent. "
        "Return only a clean JSON object with this schema: "
        '{"thought_process":"string","actions":[{"module":"spotify|chrome|browser|youtube|whatsapp|system|app|memory|conversational|booking|news|research|productivity",'
        '"action":"string_action_name","parameters":{}}],"spoken_response":"string"}. '
        "No Markdown, no prose outside JSON. "
        f"The host capability registry allows this generated schema: {allowed_schema}. "
        "Use the matching legacy module and action spelling already described by each capability name. "
        "Use multiple actions for multi-step requests. Use saved preferences for phrases like my usual or favorite. "
        "High-risk actions may be confirmed by the host before execution. "
        f"Known preferences: {pref_text}. "
        f"User command: {command}"
    )


def _canonical_action_name(module: str, action: str) -> str:
    normalized = str(action or "").strip().lower()
    aliases = {
        "spotify": {
            "open": "open",
            "open_spotify": "open",
            "close": "close",
            "close_spotify": "close",
            "play_song": "play",
            "status": "get_status",
            "spotify_status": "get_status",
            "like_song": "like_current",
        },
        "chrome": {
            "open_chrome": "open",
            "close_chrome": "close",
            "chrome_search": "search",
        },
        "whatsapp": {
            "open": "open_whatsapp",
            "close": "close_whatsapp",
            "message_self": "send_message",
            "send": "send_message",
        },
        "system": {
            "battery_status": "get_battery",
            "time_status": "get_time",
            "date_status": "get_date",
            "lock_computer": "lock_pc",
            "sleep_computer": "sleep_pc",
            "mute_system_volume": "mute_system",
            "set_volume": "set_system_volume",
        },
        "app": {
            "open": "open_app",
            "close": "close_app",
        },
    }
    return aliases.get(module, {}).get(normalized, normalized)


def _safe_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


class AgentRouterError(RuntimeError):
    """Raised when the LLM agent route cannot be parsed or trusted."""


def _capability_name(module: str, action: str, parameters: dict[str, Any] | None = None) -> str:
    normalized = _canonical_action_name(module, action)
    params = parameters or {}
    mapping = {
        ("spotify", "open"): "open_spotify",
        ("spotify", "close"): "close_spotify",
        ("spotify", "play"): "play",
        ("spotify", "pause"): "pause",
        ("spotify", "next"): "next",
        ("spotify", "previous"): "previous",
        ("spotify", "set_volume"): "set_volume",
        ("spotify", "like_current"): "like_song",
        ("spotify", "get_status"): "spotify_status",
        ("spotify", "play_playlist"): "play_playlist",
        ("chrome", "open"): "chrome_open",
        ("chrome", "close"): "chrome_close",
        ("chrome", "maximize"): "chrome_maximize",
        ("chrome", "minimize"): "chrome_minimize",
        ("chrome", "search"): "chrome_search",
        ("whatsapp", "open_whatsapp"): "whatsapp_desktop_open",
        ("whatsapp", "close_whatsapp"): "whatsapp_desktop_close",
        ("whatsapp", "send_message"): "chrome_whatsapp_message_self",
        ("system", "get_battery"): "battery_status",
        ("system", "get_time"): "time_status",
        ("system", "get_date"): "date_status",
        ("system", "lock_pc"): "lock_computer",
        ("system", "sleep_pc"): "sleep_computer",
        ("system", "mute_system"): "mute_system_volume",
        ("system", "set_system_volume"): "set_system_volume",
        ("app", "open_app"): "open_app",
        ("app", "close_app"): "close_app",
        ("memory", "update_preference"): "remember_preference",
    }
    if module == "spotify" and normalized == "shuffle":
        return "shuffle_on" if bool(params.get("state", True)) else "shuffle_off"
    if module == "spotify" and normalized == "repeat":
        mode = str(params.get("mode") or "on").lower()
        return {"off": "repeat_off", "track": "repeat_track", "playlist": "repeat_playlist", "album": "repeat_playlist", "context": "repeat_playlist"}.get(mode, "repeat_on")
    return mapping.get((module, normalized), normalized)
