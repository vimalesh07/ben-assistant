from __future__ import annotations

import re
from typing import Any


def parse_extended_command(text: str) -> tuple[str, dict[str, Any]] | None:
    parsed = _parse_extended_command(text)
    if parsed is not None and parsed[0].startswith("booking_"):
        return None  # Booking is not part of the basic edition.
    return parsed


def _parse_extended_command(text: str) -> tuple[str, dict[str, Any]] | None:
    raw = " ".join(str(text or "").strip().split())
    normalized = raw.lower().strip(" .?!")

    if normalized in {"show my open ben tabs", "show open ben tabs", "list ben tabs"}:
        return "browser_list_tabs", {}
    if normalized in {"close the research tab", "close research tab", "close the search tab"}:
        return "browser_close_active_tab", {}
    if normalized in {"go back to the search results", "return to the search results"}:
        return "browser_focus_search", {}
    if normalized in {"open youtube", "start youtube"}:
        return "youtube_open", {}
    match = re.match(r"search youtube for (.+)$", raw, re.I)
    if match:
        return "youtube_search", {"query": match.group(1).strip()}
    match = re.match(r"play (.+?) on youtube$", raw, re.I)
    if match:
        return "youtube_play_video", {"query": _normalize_youtube_query(match.group(1))}
    match = re.match(r"(?:play )?(?:the )?(first|top|of) youtube (?:result|research)$", normalized)
    if match:
        return "youtube_play_top_result", {}
    match = re.match(r"open the (first|second|third|\d+) youtube result$", normalized)
    if match:
        return "youtube_open_result", {"index": _ordinal(match.group(1))}
    match = re.match(r"(?:open|find) the (.+?) channel on youtube$", raw, re.I)
    if match:
        return "youtube_open_channel", {"query": match.group(1).strip()}
    youtube_simple = {
        "pause youtube": "youtube_pause",
        "pause the video": "youtube_pause",
        "resume youtube": "youtube_resume",
        "continue the video": "youtube_resume",
        "mute the video": "youtube_mute",
        "mute youtube": "youtube_mute",
        "unmute the video": "youtube_unmute",
        "unmute youtube": "youtube_unmute",
        "make it fullscreen": "youtube_fullscreen",
        "exit fullscreen": "youtube_exit_fullscreen",
        "close youtube": "youtube_close",
        "exit youtube": "youtube_close",
        "youtube status": "youtube_status",
        "is youtube active": "youtube_status",
        "next youtube video": "youtube_next",
        "skip the youtube video": "youtube_next",
        "previous youtube video": "youtube_previous",
        "go to the previous video": "youtube_previous",
        "fullscreen youtube": "youtube_fullscreen",
        "leave youtube fullscreen": "youtube_exit_fullscreen",
    }
    if normalized in youtube_simple:
        return youtube_simple[normalized], {}

    if normalized in {"open whatsapp", "open whatsapp desktop", "start whatsapp desktop"}:
        return "whatsapp_desktop_open", {}
    if normalized in {"close whatsapp", "close whatsapp desktop"}:
        return "whatsapp_desktop_close", {}
    if normalized == "exit whatsapp desktop":
        return "whatsapp_desktop_close", {}
    if normalized in {"is whatsapp available", "whatsapp status"}:
        return "whatsapp_status", {}
    match = re.match(r"(?:send|message)\s+(.+?)\s+to\s+(?:me|myself)(?:\s+on\s+whatsapp)?$", raw, re.I)
    if match:
        return "whatsapp_send", {"contact": "myself", "message": match.group(1).strip()}
    match = re.match(r"open my chat with (.+)$", raw, re.I)
    if match:
        return "whatsapp_open_chat", {"contact": match.group(1).strip()}
    match = re.match(r"draft (?:a message to )?(.+?) saying (.+)$", raw, re.I)
    if not match:
        match = re.match(r"draft [\"“]?(.+?)[\"”]? to (.+)$", raw, re.I)
        if match:
            return "whatsapp_draft", {"contact": match.group(2).strip(), "message": match.group(1).strip(' "“”')}
    elif match:
        return "whatsapp_draft", {"contact": match.group(1).strip(), "message": match.group(2).strip(' "“”')}
    match = re.match(r"send file [\"“]?(.+?)[\"”]? to (.+)$", raw, re.I)
    if match:
        return "whatsapp_send_file", {"path": match.group(1).strip(' "“”'), "contact": match.group(2).strip()}
    match = re.match(r"(?:send|message) [\"“]?(.+?)[\"”]? to (.+)$", raw, re.I)
    if match:
        return "whatsapp_send", {"contact": match.group(2).strip(), "message": match.group(1).strip(' "“”')}
    match = re.match(r"reply [\"“]?(.+?)[\"”]?$", raw, re.I)
    if match:
        return "whatsapp_reply_send", {"message": match.group(1).strip(' "“”')}
    match = re.match(r"draft reply [\"“]?(.+?)[\"”]?$", raw, re.I)
    if match:
        return "whatsapp_reply_draft", {"message": match.group(1).strip(' "“”')}

    match = re.match(r"set a timer for (\d+)\s*(seconds?|minutes?|hours?)", normalized)
    if match:
        scale = 3600 if "hour" in match.group(2) else 60 if "minute" in match.group(2) else 1
        return "timer_set", {"seconds": int(match.group(1)) * scale}
    match = re.match(r"remind me (?:(?:at|on) )?(.+?) to (.+)$", raw, re.I)
    if match:
        return "reminder_add", {"when": match.group(1).strip(), "text": match.group(2).strip()}
    if normalized in {"show my reminders", "list my reminders"}:
        return "reminder_list", {}
    match = re.match(r"cancel the (first|second|third|\d+) reminder", normalized)
    if match:
        return "reminder_cancel", {"index": _ordinal(match.group(1))}
    if normalized in {"show recent pdfs", "show my recent pdfs"}:
        return "files_recent_pdfs", {}
    match = re.match(r"open (downloads|documents|desktop)$", normalized)
    if match:
        return "files_open_folder", {"name": match.group(1)}
    match = re.match(r"copy [\"“]?(.+?)[\"”]? to [\"“]?(.+?)[\"”]?$", raw, re.I)
    if match:
        return "files_copy", {"source": match.group(1).strip(' "“”'), "destination": match.group(2).strip(' "“”')}
    match = re.match(r"move [\"“]?(.+?)[\"”]? to [\"“]?(.+?)[\"”]?$", raw, re.I)
    if match:
        return "files_move", {"source": match.group(1).strip(' "“”'), "destination": match.group(2).strip(' "“”')}
    match = re.match(r"find my (.+)$", raw, re.I)
    if match:
        return "files_find", {"query": match.group(1).strip()}

    if normalized in {"cancel this booking", "cancel the booking", "cancel booking", "forget this booking", "stop booking"}:
        return "booking_cancel", {}
    if normalized in {"pause this", "pause the booking", "pause booking", "we'll continue later", "we will continue later", "not now"}:
        return "booking_pause", {}
    if normalized in {"continue the booking", "continue booking", "resume the booking", "resume the movie booking", "where were we"}:
        return "booking_resume", {}
    if normalized in {"go back", "go back one step", "undo that", "use my previous choice"}:
        return "booking_go_back", {}
    if normalized in {
        "what are you doing", "show me the plan", "show current plan",
        "show the booking plan", "what details do you have", "what is still missing",
    }:
        return "booking_show_plan", {}
    if normalized in {"explain the next action", "what is the next action"}:
        return "booking_next_action", {}
    if normalized in {"retry the failed step", "retry the booking", "retry bookmyshow", "open the page again", "try the provider again"}:
        return "booking_retry", {}
    match = re.match(r"(?:choose|use)(?:\s+option|\s+number|\s+the)?\s*(first|second|third|\d+)(?:\s+option|\s+one|\s+movie)?$", normalized)
    if not match:
        match = re.match(r"(?:the\s+)?(first|second|third|\d+)\s+(?:one|option|movie)$", normalized)
    if not match:
        match = re.match(r"option\s+(first|second|third|\d+)$", normalized)
    if match:
        return "booking_select_option", {"index": _ordinal(match.group(1))}
    if normalized in {"open the official booking page", "continue to the booking page", "focus bookmyshow"}:
        return "booking_open_provider", {}
    if normalized in {"yes focus bookmyshow", "confirm booking handoff"}:
        return "booking_confirm_handoff", {}
    if normalized in {"click book tickets", "open book tickets", "click the book tickets button"}:
        return "booking_confirm_handoff", {}
    if normalized in {"show bookmyshow", "return to bookmyshow"}:
        return "booking_focus_provider", {}
    if normalized in {"open the selected show seat map", "open the seat map"}:
        return "booking_open_seat_map", {}
    if normalized in {"confirm the exact seats", "select the approved seats"}:
        return "booking_confirm_seats", {}
    if normalized in {"continue to checkout review", "open checkout review"}:
        return "booking_checkout_review", {}
    match = re.match(r"(?:start|prepare|give me my)\s+(study|coding|morning briefing|movie night)(?: mode)?$", normalized)
    if match:
        return "routine_start", {"name": match.group(1)}

    match = re.match(r"open (?:result|the result) (one|two|three|four|five|\d+)$", normalized)
    if match:
        return "browser_open_result", {"index": _number(match.group(1))}
    return None


def _number(value: str) -> int:
    return {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}.get(value, int(value) if value.isdigit() else 1)


def _ordinal(value: str) -> int:
    return {"first": 1, "second": 2, "third": 3}.get(value, int(value) if value.isdigit() else 1)


def _normalize_youtube_query(value: str) -> str:
    query = " ".join(str(value or "").strip(" ,.!?").split())
    replacements = (
        (r"\bgod of our\b", "God of War"),
        (r"\bspider[-\s]*man\s+ran you to a\b", "Spider-Man Brand New Day"),
        (r"\bspider[-\s]*man\s+brand new (?:retailer|taylor)\b", "Spider-Man Brand New Day trailer"),
        (r"\b(?:retailer|taylor)\b", "trailer"),
    )
    for pattern, replacement in replacements:
        query = re.sub(pattern, replacement, query, flags=re.I)
    return " ".join(query.split())
