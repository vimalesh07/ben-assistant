from __future__ import annotations

from dataclasses import dataclass
from typing import Any


CONFIRM_WORDS = {
    "yes",
    "yeah",
    "yep",
    "ok",
    "okay",
    "sure",
    "alright",
    "fine",
    "confirm",
    "do it",
    "proceed",
    "yes open it",
    "yes you can open",
    "yes you can",
    "go ahead",
    "continue",
}
CANCEL_WORDS = {"cancel", "never mind", "nevermind", "stop", "abort"}


@dataclass(frozen=True)
class PendingAction:
    action: str
    target: Any = None
    prompt: str = "Confirm?"


def is_confirmation(text: str) -> bool:
    normalized = " ".join(str(text or "").lower().strip(" .?!,").split())
    return normalized in CONFIRM_WORDS


def is_cancel(text: str) -> bool:
    return " ".join(str(text or "").lower().split()) in CANCEL_WORDS
