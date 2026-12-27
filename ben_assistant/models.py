from __future__ import annotations

import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class VoiceState(str, Enum):
    IDLE = "idle"
    WAITING_FOR_WAKE = "waiting_for_wake"
    LISTENING = "listening"
    TRANSCRIBING = "transcribing"
    ROUTING = "routing"
    WAITING_FOR_CONFIRMATION = "waiting_for_confirmation"
    WAITING_FOR_CLARIFICATION = "waiting_for_clarification"
    EXECUTING = "executing"
    SPEAKING = "speaking"
    ERROR_RECOVERY = "error_recovery"


@dataclass(frozen=True)
class Intent:
    raw_text: str
    normalized_text: str
    action: str
    target: Any = None
    confidence: float = 1.0


@dataclass(frozen=True)
class ActionRequest:
    action: str
    arguments: dict[str, Any] = field(default_factory=dict)
    source_text: str = ""
    step_id: str = ""


@dataclass
class ActionResult:
    success: bool
    action: str
    data: dict[str, Any] = field(default_factory=dict)
    error_code: str = ""
    message: str = ""
    duration_ms: float = 0.0


@dataclass(frozen=True)
class WorkflowPlan:
    actions: list[ActionRequest]
    stop_on_failure: bool = True
    name: str = "command"


@dataclass
class WorkflowResult:
    plan: WorkflowPlan
    results: list[ActionResult]
    cancelled: bool = False

    @property
    def success(self) -> bool:
        return bool(self.results) and all(result.success for result in self.results) and not self.cancelled


@dataclass
class PendingDialogue:
    kind: str
    prompt: str
    plan: WorkflowPlan | None = None
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class ConversationContext:
    exchanges: list[dict[str, str]] = field(default_factory=list)
    last_entities: dict[str, Any] = field(default_factory=dict)
    last_news: list[dict[str, Any]] = field(default_factory=list)
    news_index: int = 0
    pending: PendingDialogue | None = None
    active_profile: str = "default"
    seen_transcripts: dict[str, float] = field(default_factory=dict)
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)

