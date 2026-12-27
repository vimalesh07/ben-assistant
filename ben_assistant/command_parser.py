from __future__ import annotations

import re
from typing import Dict


def parse_command(text: str) -> Dict[str, object]:
    """Parse a simple user command into an action and optional target."""
    command = (text or "").strip().lower()
    if not command:
        return {"action": "unknown", "target": None}

    battery_terms = r"(battery|charge|charging|charg(?:e|ing)?|hargi\w*|power)"
    question_terms = r"(percent|percentage|per\s*centage|pere?c?ntage|level|status|how much|what is|whats|what's|now|left|remaining)"
    if re.search(r"\b(are|r)\s+(you\s+)?listen(?:ing)?\b", command) or re.search(
        r"\b(can\s+you|do\s+you)\s+hear\s+me\b|\bare\s+you\s+there\b", command
    ):
        return {"action": "listening_status", "target": None}
    if re.search(r"\bwhat can you do\b|\bhelp\b|\bcapabilities\b", command):
        return {"action": "capabilities", "target": None}
    nickname = re.search(r"^(?:call me|my name is)\s+(.+)$", command)
    if nickname:
        return {"action": "remember_preference", "target": {"key": "nickname", "value": nickname.group(1).strip()}}
    preferred_volume = re.search(r"^remember my preferred volume is\s+(\d{1,3})%?$", command)
    if preferred_volume:
        return {
            "action": "remember_preference",
            "target": {"key": "preferred_volume", "value": int(preferred_volume.group(1))},
        }
    preferred_playlist = re.search(r"^remember my (?:favorite|preferred) playlist is\s+(.+)$", command)
    if preferred_playlist:
        return {
            "action": "remember_preference",
            "target": {"key": "preferred_playlist", "value": preferred_playlist.group(1).strip()},
        }
    if re.search(r"\brepeat that\b|\bsay that again\b", command):
        return {"action": "repeat_last_response", "target": None}
    if re.search(r"\b(cancel|never mind|nevermind)\b", command):
        return {"action": "cancel_pending", "target": None}
    if re.search(r"\bwhat time is it\b|\bwhat time it is\b|\bcurrent time\b|\btime now\b", command):
        return {"action": "time_status", "target": None}
    if re.search(r"\bwhat(?: is|'s)? the date\b|\bdate today\b|\btoday'?s date\b", command):
        return {"action": "date_status", "target": None}
    if re.search(r"\block (?:the )?(computer|pc|system)\b", command):
        return {"action": "lock_computer", "target": None}
    if re.search(r"\bsleep (?:the )?(computer|pc|system)\b|\bput (?:the )?(computer|pc|system) to sleep\b", command):
        return {"action": "sleep_computer", "target": None}
    system_volume = re.search(
        r"\b(?:(?:set|change|turn|make|is|put)\s+)?(?:the\s+)?(?:system|computer|pc)\s+volume(?:\s+(?:to|at|is))?\s+(\d{1,3})%?(?:\s+percent)?\b",
        command,
    )
    if system_volume:
        return {"action": "set_system_volume", "target": int(system_volume.group(1))}
    if re.search(r"\bmute (?:the )?system volume\b|\bmute (?:the )?computer\b|\bmute (?:the )?pc\b", command):
        return {"action": "mute_system_volume", "target": None}
    if re.search(r"\bunmute (?:the )?system volume\b|\bunmute (?:the )?computer\b|\bunmute (?:the )?pc\b", command):
        return {"action": "unmute_system_volume", "target": None}
    natural_system_volume = re.search(
        r"\b(?:make|set|change|put|is)\s+(?:the\s+)?(?:computer|pc|system)\s+volume(?:\s+(?:to|at|is))?\s+(\d{1,3})%?(?:\s+percent)?\b",
        command,
    )
    if natural_system_volume:
        return {"action": "set_system_volume", "target": int(natural_system_volume.group(1))}
    if re.search(r"\bopen chrome\b", command) and not re.search(r"\b(search|find|google)\b", command):
        return {"action": "chrome_open", "target": None}
    if re.search(r"\b(close|quit|exit)\s+chrome\b|\bchrome\s+(close|quit|exit)\b", command):
        return {"action": "chrome_close", "target": None}
    if re.search(r"\b(maximize|full screen|fullscreen)\s+chrome\b|\bchrome\s+(maximize|full screen|fullscreen)\b", command):
        return {"action": "chrome_maximize", "target": None}
    if re.search(r"\b(minimize|hide)\s+chrome\b|\bchrome\s+(minimize|hide)\b", command):
        return {"action": "chrome_minimize", "target": None}
    if re.search(r"\bopen\s+whats?app\b|\bopen\s+what'?s\s+app\b", command):
        return {"action": "whatsapp_desktop_open", "target": None}
    if re.search(r"\b(close|quit|exit)\s+whats?app\b|\b(close|quit|exit)\s+what'?s\s+app\b", command):
        return {"action": "whatsapp_desktop_close", "target": None}
    whatsapp_self = re.search(
        r"^(?:send|message|msg|text|type)\s+(?:me|myself|to myself)\s+(.+?)(?:\s+to\s+(?:me|myself))?$",
        command,
    )
    if whatsapp_self:
        return {"action": "chrome_whatsapp_message_self", "target": _normalize_whatsapp_message(whatsapp_self.group(1))}
    whatsapp_self = re.search(
        r"^(?:send|message|msg|text|type)\s+(.+?)\s+to\s+(?:me|myself)(?:\s+on\s+whats?app)?$",
        command,
    )
    if whatsapp_self:
        return {"action": "chrome_whatsapp_message_self", "target": _normalize_whatsapp_message(whatsapp_self.group(1))}
    chrome_search = re.search(r"^(?:search|find|google)\s+(?:chrome\s+)?(?:for|about)?\s*(.+?)(?:\s+on\s+chrome|\s+in\s+chrome)?$", command)
    if chrome_search and ("chrome" in command or command.startswith("google ")):
        return {"action": "chrome_search", "target": chrome_search.group(1).strip()}
    chrome_search = re.search(r"^chrome\s+(?:search|find|google)\s+(?:for|about)?\s*(.+)$", command)
    if chrome_search:
        return {"action": "chrome_search", "target": chrome_search.group(1).strip()}
    chrome_search = re.search(r"^open\s+chrome\s+(?:and\s+|then\s+)?(?:search|find|google)\s+(?:for|about)?\s*(.+)$", command)
    if chrome_search:
        return {"action": "chrome_search", "target": chrome_search.group(1).strip()}

    if re.search(r"\b(open spotify)\b", command):
        return {"action": "open_spotify", "target": None}
    if re.search(r"\b(close|quit|exit)\s+spotify\b|\bspotify\s+(close|quit|exit)\b", command):
        return {"action": "close_spotify", "target": None}
    if re.search(r"\b(maximize|full screen|fullscreen)\s+spotify\b|\bspotify\s+(maximize|full screen|fullscreen)\b", command):
        return {"action": "spotify_maximize", "target": None}
    if re.search(r"\b(minimize|hide)\s+spotify\b|\bspotify\s+(minimize|hide)\b", command):
        return {"action": "spotify_minimize", "target": None}
    if re.search(rf"\b{battery_terms}\b", command) and re.search(rf"\b{question_terms}\b", command):
        return {"action": "battery_status", "target": None}
    if re.search(r"^spotify\s+status$", command):
        return {"action": "spotify_status", "target": None}
    if re.search(r"^(?:play\s+)?(?:top|first)\s+(?:song|result|track)$", command):
        return {"action": "play_top_result", "target": None}
    if re.search(r"^(?:play|open)\s+(?:my\s+)?liked songs$", command):
        return {"action": "play_liked_songs", "target": None}
    search_play = re.search(r"^(?:search and play|find and play|search spotify and play)\s+(.+)$", command)
    if search_play:
        return {"action": "search_and_play", "target": search_play.group(1).strip()}
    if re.search(r"\b(resume|continue)\b", command):
        return {"action": "resume", "target": None}
    if command in {"play", "start", "play music", "start music"}:
        return {"action": "play", "target": None}
    natural_playlist = re.search(r"^(?:play|start)\s+(?:my\s+)?(?:favorite\s+)?playlist(?:\s+(.+))?$", command)
    if natural_playlist:
        return {"action": "play_playlist", "target": (natural_playlist.group(1) or "").strip()}
    if re.search(r"\b(play|start)\b", command) and not re.search(r"\b(play|start)\s+(playlist|library|liked)\b", command):
        if re.search(r"\b(play)\b", command) and re.search(r"\bliked songs\b", command):
            return {"action": "play_liked_songs", "target": None}
        if re.search(r"\b(play)\b", command) and re.search(r"\b(playlist|library)\b", command):
            target = re.sub(r"^play\s+(playlist|library)\s*", "", command).strip()
            return {"action": "play_playlist", "target": target}
        target = re.sub(r"^(play|start)\s+", "", command).strip()
        return {"action": "play", "target": target if target and target != "spotify" else None}
    if re.search(r"\b(pause|stop)\b", command):
        return {"action": "pause", "target": None}
    if re.search(r"\b(next|skip)\b", command):
        return {"action": "next", "target": None}
    if re.search(r"\b(prev|previous|back)\b", command):
        return {"action": "previous", "target": None}
    if re.search(r"\bshuffle\b", command):
        return {"action": "shuffle_off" if re.search(r"\b(off|disable|disabled)\b", command) else "shuffle_on", "target": None}
    if re.search(r"\brepeat\b", command):
        if re.search(r"\b(off|disable|disabled)\b", command):
            return {"action": "repeat_off", "target": None}
        if "track" in command or "song" in command:
            return {"action": "repeat_track", "target": None}
        if "playlist" in command or "album" in command or "context" in command:
            return {"action": "repeat_playlist", "target": None}
        return {"action": "repeat_on", "target": None}
    if re.search(r"\bunlike\b", command) and re.search(r"\b(song|track|current|this)\b", command):
        return {"action": "unlike_song", "target": None}
    if re.search(r"\blike\b", command) and re.search(r"\b(song|track|current|this)\b", command):
        return {"action": "like_song", "target": None}
    if re.search(r"\bvolume\s+(\d{1,3})%?\b", command):
        percent = re.search(r"\bvolume\s+(\d{1,3})%?\b", command).group(1)
        return {"action": "set_volume", "target": int(percent)}
    if re.search(r"\b(set volume to|volume)\b", command):
        if "increase" in command or "louder" in command or re.search(r"\bup\b", command):
            return {"action": "increase_volume", "target": None}
        if "decrease" in command or "quieter" in command or re.search(r"\bdown\b", command):
            return {"action": "decrease_volume", "target": None}
        if re.search(r"\b(\d{1,3})%?\b", command):
            percent = re.search(r"\b(\d{1,3})%?\b", command).group(1)
            return {"action": "set_volume", "target": int(percent)}
    if re.search(r"\b(?:music|spotify)\b", command) and re.search(r"\b(louder|volume up)\b", command):
        return {"action": "increase_volume", "target": None}
    if re.search(r"\b(?:music|spotify)\b", command) and re.search(r"\b(quieter|volume down)\b", command):
        return {"action": "decrease_volume", "target": None}
    spotify_search = re.search(r"^(?:search|find)\s+spotify\s+(?:for\s+)?(.+)$", command)
    if spotify_search:
        return {"action": "search", "target": spotify_search.group(1).strip()}
    spotify_search = re.search(r"^(?:search|find)\s+(?:for\s+)?(.+?)\s+(?:on|in)\s+spotify$", command)
    if spotify_search:
        return {"action": "search", "target": spotify_search.group(1).strip()}
    generic_search = re.search(r"^(?:search|find|google)\s+(?:for|about)?\s*(.+)$", command)
    if generic_search:
        return {"action": "chrome_search", "target": generic_search.group(1).strip()}
    if re.search(r"\b(search|find)\b", command):
        return {"action": "search", "target": None}
    if re.search(r"\bunmute\b", command):
        return {"action": "unmute", "target": None}
    if re.search(r"\bmute\b", command):
        return {"action": "mute", "target": None}
    if re.search(r"\bis spotify (?:running|open)\b", command):
        return {"action": "spotify_status", "target": None}
    if re.search(r"\b(what song is playing|current song|now playing|which song)\b", command):
        return {"action": "current_song", "target": None}
    if re.search(r"\b(song|track|playing|current)\b", command):
        return {"action": "current_song", "target": None}
    if re.search(r"\b(playlist|library)\b", command):
        target = re.sub(r"^play\s+(playlist|library)\s*", "", command).strip()
        return {"action": "play_playlist", "target": target}
    open_app = re.search(r"^open\s+(.+)$", command)
    if open_app:
        return {"action": "open_app", "target": open_app.group(1).strip()}
    close_app = re.search(r"^(?:close|quit|exit)\s+(.+)$", command)
    if close_app:
        return {"action": "close_app", "target": close_app.group(1).strip()}

    return {"action": "unknown", "target": None}


def _normalize_whatsapp_message(message: str) -> str:
    clean_message = " ".join(str(message or "").strip().split())
    clean_message = re.sub(r"^(?:to\s+)?", "", clean_message).strip()
    if clean_message.lower() in {"hi", "hii", "hiii", "high", "hai", "hey"}:
        return "hi"
    return clean_message
