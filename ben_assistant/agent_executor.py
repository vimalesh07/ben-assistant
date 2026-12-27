from __future__ import annotations

from typing import Any

from ben_assistant.agent_router import AgentAction, AgentPlan
from ben_assistant.app_controller import AppController
from ben_assistant.chrome_controller import ChromeController
from ben_assistant.memory import LearningMemory
from ben_assistant.spotify_controller import SpotifyController
from ben_assistant.system_status import (
    battery_charge_response,
    date_response,
    lock_computer,
    mute_system_volume,
    set_system_volume,
    sleep_computer,
    time_response,
)


def execute_agent_plan(
    plan: AgentPlan,
    spotify: SpotifyController,
    chrome: ChromeController,
    app: AppController,
    memory: LearningMemory,
    logger=None,
) -> str:
    responses: list[str] = []
    for action in plan.actions:
        result = execute_agent_action(action, spotify, chrome, app, memory, logger=logger)
        if result:
            responses.append(result)
    return plan.spoken_response or _last_response(responses) or "Done."


def execute_agent_action(
    action: AgentAction,
    spotify: SpotifyController,
    chrome: ChromeController,
    app: AppController,
    memory: LearningMemory,
    logger=None,
) -> str:
    module = action.module
    name = _canonical_action_name(module, action.action)
    params = dict(action.parameters or {})
    if logger:
        logger.info("Agent action: %s.%s parameters=%s", module, name, params)

    if module == "spotify":
        result = _execute_spotify(name, params, spotify)
        _remember_agent_action(memory, module, name, params)
        return result
    if module == "chrome":
        result = _execute_chrome(name, params, chrome)
        _remember_agent_action(memory, module, name, params)
        return result
    if module == "whatsapp":
        result = _execute_whatsapp(name, params, chrome)
        _remember_agent_action(memory, module, name, params)
        return result
    if module == "system":
        result = _execute_system(name, params)
        _remember_agent_action(memory, module, name, params)
        return result
    if module == "app":
        result = _execute_app(name, params, app)
        _remember_agent_action(memory, module, name, params)
        return result
    if module == "memory":
        return _execute_memory(name, params, memory)
    if module == "conversational":
        return str(params.get("text") or params.get("message") or "")
    return ""


def _execute_spotify(action: str, params: dict[str, Any], spotify: SpotifyController) -> str:
    if action == "open":
        return "" if spotify.open_spotify() else "I couldn't open Spotify."
    if action == "close":
        return "" if spotify.close_spotify() else "I couldn't close Spotify."
    if action == "play":
        query = _first_value(params, "query", "song", "track", "name")
        if query:
            result = spotify.play_song(str(query))
            return "" if result.startswith("I sent the play command") else result
        return "" if spotify.play_pause() else "I couldn't start Spotify playback."
    if action == "pause":
        return "" if spotify.play_pause() else "I couldn't pause Spotify."
    if action == "next":
        return "" if spotify.next_track() else "I couldn't skip the track."
    if action == "previous":
        return "" if spotify.previous_track() else "I couldn't go to the previous track."
    if action == "shuffle":
        state = bool(params.get("state", True))
        return "" if (spotify.shuffle_on() if state else spotify.shuffle_off()) else "I couldn't toggle shuffle."
    if action == "repeat":
        mode = str(params.get("mode") or "on").lower()
        if mode == "track":
            return "" if spotify.repeat_track() else "I couldn't set repeat track."
        if mode in {"playlist", "album", "context"}:
            return "" if spotify.repeat_playlist() else "I couldn't set repeat playlist."
        return "" if (spotify.repeat_off() if mode == "off" else spotify.repeat_on()) else "I couldn't toggle repeat."
    if action == "set_volume":
        return "" if spotify.set_volume(_safe_int(_first_value(params, "level", "value", "percent"), 50)) else "I couldn't set Spotify volume."
    if action == "like_current":
        return "" if spotify.like_current_song() else "I couldn't like the current song."
    if action == "get_status":
        status = spotify.spotify_status()
        return f"Spotify running: {'yes' if status.get('spotify_running') else 'no'}."
    if action == "play_playlist":
        query = str(_first_value(params, "query", "playlist", "name") or "")
        return "" if spotify.play_playlist(query) else "I couldn't start that playlist."
    return ""


def _execute_chrome(action: str, params: dict[str, Any], chrome: ChromeController) -> str:
    if action == "open":
        return "" if chrome.open_chrome() else "I couldn't open Chrome."
    if action == "close":
        return "" if chrome.close_chrome() else "I couldn't close Chrome."
    if action == "maximize":
        return "" if chrome.maximize() else "I couldn't maximize Chrome."
    if action == "minimize":
        return "" if chrome.minimize() else "I couldn't minimize Chrome."
    if action == "search":
        query = str(_first_value(params, "query", "text", "q") or "")
        return "" if chrome.search(query) else "I couldn't search Chrome."
    return ""


def _execute_whatsapp(action: str, params: dict[str, Any], chrome: ChromeController) -> str:
    if action == "open_whatsapp":
        return "" if chrome.open_whatsapp() else "I couldn't open WhatsApp."
    if action == "close_whatsapp":
        return "" if chrome.close_whatsapp() else "I couldn't close WhatsApp."
    if action == "send_message":
        text = str(_first_value(params, "text", "message") or "")
        return "" if chrome.message_self(text) else "I couldn't send that WhatsApp message."
    return ""


def _execute_system(action: str, params: dict[str, Any]) -> str:
    if action == "get_battery":
        return battery_charge_response()
    if action == "get_time":
        return time_response()
    if action == "get_date":
        return date_response()
    if action == "lock_pc":
        return "" if lock_computer() else "I couldn't lock the computer."
    if action == "sleep_pc":
        return "" if sleep_computer() else "I couldn't put the computer to sleep."
    if action == "mute_system":
        return "" if mute_system_volume() else "I couldn't mute system volume."
    if action == "set_system_volume":
        level = _safe_int(_first_value(params, "level", "value", "percent"), 50)
        return "" if set_system_volume(level) else "I couldn't set system volume."
    return ""


def _execute_app(action: str, params: dict[str, Any], app: AppController) -> str:
    name = str(_first_value(params, "name", "app", "target") or "")
    if action == "open_app":
        return "" if app.open_app(name) else f"I couldn't open {name or 'that app'}."
    if action == "close_app":
        return "" if app.close_app(name) else f"I couldn't close {name or 'that app'}."
    return ""


def _execute_memory(action: str, params: dict[str, Any], memory: LearningMemory) -> str:
    key = str(params.get("key") or "")
    if action == "get_preference":
        value = memory.get_preference(key)
        return "" if value is None else str(value)
    if action == "update_preference":
        memory.update_preference(key, params.get("value"))
        return ""
    return ""


def _canonical_action_name(module: str, action: str) -> str:
    normalized = str(action or "").strip().lower()
    aliases = {
        "spotify": {
            "open_spotify": "open",
            "close_spotify": "close",
            "play_song": "play",
            "spotify_status": "get_status",
            "status": "get_status",
            "like_song": "like_current",
        },
        "chrome": {"open_chrome": "open", "close_chrome": "close", "chrome_search": "search"},
        "whatsapp": {"open": "open_whatsapp", "close": "close_whatsapp", "message_self": "send_message"},
        "system": {
            "battery_status": "get_battery",
            "time_status": "get_time",
            "date_status": "get_date",
            "lock_computer": "lock_pc",
            "sleep_computer": "sleep_pc",
            "mute_system_volume": "mute_system",
            "set_volume": "set_system_volume",
        },
        "app": {"open": "open_app", "close": "close_app"},
    }
    return aliases.get(module, {}).get(normalized, normalized)


def _first_value(params: dict[str, Any], *names: str) -> Any:
    for name in names:
        if params.get(name) not in {None, ""}:
            return params[name]
    return None


def _safe_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _last_response(responses: list[str]) -> str:
    return responses[-1] if responses else ""


def _remember_agent_action(memory: LearningMemory, module: str, action: str, params: dict[str, Any]) -> None:
    target = _first_value(params, "query", "playlist", "name", "app", "target", "text", "message", "level")
    if module == "spotify" and action == "play_playlist":
        memory.remember_action("spotify_playlist", target or "")
    elif module == "spotify":
        memory.remember_action("spotify_action", target or action)
    elif module == "chrome":
        memory.remember_action("chrome_action", target or action)
    elif module == "whatsapp":
        memory.remember_action("whatsapp_action", target or action)
    elif module == "system":
        memory.remember_action("system_action", target or action)
    elif module == "app":
        memory.remember_action(f"app_{action}", target or "")
