from __future__ import annotations

import re
from typing import Callable

from ben_assistant.capabilities import arguments_for_action
from ben_assistant.models import ActionRequest, WorkflowPlan


COMMAND_STARTERS = (
    "open|close|quit|exit|play|pause|resume|continue|next|skip|previous|go back|"
    "set|mute|unmute|increase|decrease|maximize|minimize|search|find|google|"
    "shuffle|repeat|like|unlike|lock|sleep|tell|what"
)


def parse_compound_command(text: str, parser: Callable[[str], dict[str, object]]) -> WorkflowPlan | None:
    clean = " ".join(str(text or "").strip().split())
    # Whisper often writes "Ben, open ..."; the comma must not split off the wake word.
    clean = re.sub(r"^((?:hey\s+)?ben)\s*,\s*", r"\1 ", clean, flags=re.IGNORECASE)
    if not clean:
        return None
    protected = re.sub(r"\bsearch and play\b", "search_and_play", clean, flags=re.IGNORECASE)
    parts = re.split(
        rf"\s*,\s*(?=(?:{COMMAND_STARTERS})\b)|\s+(?:and then|then|and)\s+(?=(?:{COMMAND_STARTERS})\b)",
        protected,
        flags=re.IGNORECASE,
    )
    parts = [part.replace("search_and_play", "search and play").strip(" ,.") for part in parts if part.strip(" ,.")]
    if len(parts) < 2:
        return None
    requests: list[ActionRequest] = []
    for index, part in enumerate(parts, start=1):
        parsed = parser(part)
        action = str(parsed.get("action") or "unknown")
        if action == "unknown":
            return None
        requests.append(ActionRequest(action, arguments_for_action(action, parsed.get("target")), source_text=part, step_id=str(index)))
    return WorkflowPlan(requests, stop_on_failure=False, name="compound")

