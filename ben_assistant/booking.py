"""Placeholder: guided movie booking is not included in this basic edition."""
from __future__ import annotations

import re
from typing import Any

NOT_INCLUDED = "Movie booking isn't included in this basic version of BEN."


def parse_booking_command(text: str) -> bool:
    normalized = " ".join(str(text or "").casefold().split())
    return bool(
        re.search(r"^(?:ben\s+)?(?:book|booking)\b", normalized)
        or re.search(r"\b(?:want|need|like|trying)\s+to\s+book\b.*\b(?:tickets?|movie|event|train|bus|flight)\b", normalized)
    )


class BookingService:
    active_session = None
    active_draft = None
    last_message = NOT_INCLUDED

    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    def begin(self, _text: str) -> tuple[None, str]:
        return None, NOT_INCLUDED

    def voice_reply_context(self) -> str:
        return ""
