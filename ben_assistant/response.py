from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ResponseType(str, Enum):
    ACTION = "action"
    INFORMATION = "information"
    CONVERSATION = "conversation"
    CONFIRMATION = "confirmation"
    ERROR = "error"


@dataclass
class AssistantResponse:
    display_text: str
    speech_text: str = ""
    should_speak: bool = True
    response_type: ResponseType = ResponseType.CONVERSATION
    sources: list[dict[str, Any]] = field(default_factory=list)
    priority: int = 0
    error_code: str = ""
    error_message: str = ""

    def __post_init__(self) -> None:
        self.display_text = str(self.display_text or "").strip()
        if self.should_speak:
            self.speech_text = sanitize_speech(self.speech_text or self.display_text)
            if not self.speech_text:
                self.should_speak = False
        else:
            self.speech_text = ""


def sanitize_speech(text: str) -> str:
    value = html.unescape(str(text or ""))
    value = re.sub(r"<[^>]+>", " ", value)
    value = re.sub(r"```.*?```", " ", value, flags=re.DOTALL)
    value = re.sub(r"`([^`]*)`", r"\1", value)
    value = re.sub(r"!\[[^\]]*]\([^)]*\)", " ", value)
    value = re.sub(r"\[([^\]]+)]\([^)]*\)", r"\1", value)
    value = re.sub(r"https?://\S+|www\.\S+", " ", value)
    value = re.sub(r"(?m)^\s{0,3}#{1,6}\s*", "", value)
    value = re.sub(r"(?m)^\s*[-*+]\s+", "", value)
    value = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", value)
    # Remove emoji/symbol glyphs that Windows SAPI often pronounces badly.
    value = "".join(
        character
        for character in value
        if ord(character) < 0x2600 or character in {"₹"}
    )
    return " ".join(value.split()).strip()


def action_response(display_text: str = "") -> AssistantResponse:
    return AssistantResponse(
        display_text=display_text,
        speech_text="",
        should_speak=False,
        response_type=ResponseType.ACTION,
    )

