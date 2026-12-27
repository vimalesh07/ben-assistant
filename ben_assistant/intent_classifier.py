from __future__ import annotations

from dataclasses import dataclass

from ben_assistant.command_parser import parse_command


@dataclass(frozen=True)
class IntentClassification:
    kind: str
    action: str


STATUS_ACTIONS = {
    "listening_status",
    "battery_status",
    "time_status",
    "date_status",
    "capabilities",
    "repeat_last_response",
}


def classify_intent(text: str) -> IntentClassification:
    parsed = parse_command(text)
    action = str(parsed.get("action") or "unknown")
    if action == "unknown":
        return IntentClassification(kind="conversation", action=action)
    if action in STATUS_ACTIONS:
        return IntentClassification(kind="status", action=action)
    return IntentClassification(kind="action", action=action)
