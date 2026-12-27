from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class AssistantProfile:
    id: str
    display_name: str
    response_style: str = "minimal"
    hud_colors: dict[str, str] = field(default_factory=dict)
    animation_intensity: float = 1.0
    tts_rate: int = 175
    tts_volume: float = 1.0
    wake_word_required: bool = False
    follow_up_seconds: float = 5.0
    startup_greeting: str = "Ben online. Systems are ready. Tell me what you need."
    workflow: tuple[dict[str, Any], ...] = ()
    persona: str = "calm, concise, and useful"


DEFAULT_PROFILES = {
    "default": AssistantProfile("default", "Default"),
    "jarvis": AssistantProfile("jarvis", "Jarvis", response_style="natural", hud_colors={"accent": "#58e7ff"}, animation_intensity=1.2, persona="polished, calm, and precise"),
    "coding": AssistantProfile("coding", "Coding", response_style="minimal", hud_colors={"accent": "#77ff9f"}, workflow=({"action": "play_playlist", "arguments": {"query": "$favorite_playlist"}},), persona="concise and engineering-focused"),
    "focus": AssistantProfile("focus", "Focus", response_style="minimal", animation_intensity=0.5, tts_rate=165, workflow=({"action": "set_system_volume", "arguments": {"level": "$preferred_volume"}},)),
    "night": AssistantProfile("night", "Night", response_style="minimal", hud_colors={"accent": "#8f7cff"}, animation_intensity=0.25, tts_rate=155, tts_volume=0.65),
}


class ProfileManager:
    def __init__(self, memory, profiles: dict[str, AssistantProfile] | None = None, path: str | Path | None = None) -> None:
        self.memory = memory
        self.path = Path(path or Path(__file__).resolve().parent / "profiles.json")
        self.profiles = dict(profiles or self._load_profiles() or DEFAULT_PROFILES)

    def activate(self, profile_id: str) -> AssistantProfile:
        key = str(profile_id or "default").lower().replace(" mode", "").replace(" theme", "").strip()
        if key not in self.profiles:
            raise ValueError(f"Unknown profile: {profile_id}")
        self.memory.remember_preference("active_profile", key)
        return self.profiles[key]

    def active(self) -> AssistantProfile:
        key = str(self.memory.get_preference("active_profile", "default") or "default")
        return self.profiles.get(key, self.profiles["default"])

    def workflow_for(self, profile: AssistantProfile) -> list[dict[str, Any]]:
        preferences = self.memory.preferences()
        output = []
        for step in profile.workflow:
            arguments = {}
            for name, value in dict(step.get("arguments") or {}).items():
                if isinstance(value, str) and value.startswith("$"):
                    default = 35 if value == "$preferred_volume" else "focus flow"
                    value = preferences.get(value[1:], default)
                arguments[name] = value
            output.append({"action": step["action"], "arguments": arguments})
        return output

    def _load_profiles(self) -> dict[str, AssistantProfile]:
        if not self.path.exists():
            return {}
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            return {
                key: AssistantProfile(
                    id=key,
                    display_name=str(value.get("display_name") or key.title()),
                    response_style=str(value.get("response_style") or "minimal"),
                    hud_colors=dict(value.get("hud_colors") or {}),
                    animation_intensity=float(value.get("animation_intensity", 1.0)),
                    tts_rate=int(value.get("tts_rate", 175)),
                    tts_volume=float(value.get("tts_volume", 1.0)),
                    wake_word_required=bool(value.get("wake_word_required", False)),
                    follow_up_seconds=float(value.get("follow_up_seconds", 5.0)),
                    startup_greeting=str(value.get("startup_greeting") or "Ben online. Systems are ready. Tell me what you need."),
                    workflow=tuple(value.get("workflow") or ()),
                    persona=str(value.get("persona") or "calm, concise, and useful"),
                )
                for key, value in payload.items()
            }
        except (OSError, ValueError, TypeError):
            return {}


def parse_profile_command(text: str) -> tuple[str, object] | None:
    normalized = " ".join(str(text or "").lower().split())
    if normalized in {"what mode are you in", "what theme are you using", "current mode"}:
        return "profile_status", None
    import re
    match = re.search(r"^(?:switch to|use|activate)\s+(?:the\s+)?(default|jarvis|coding|focus|night)(?:\s+(?:mode|theme))?$", normalized)
    if match:
        return "profile_activate", match.group(1)
    if normalized in {"return to default mode", "default mode"}:
        return "profile_activate", "default"
    if normalized in {"start coding", "coding mode", "code mode", "ready to code"}:
        return "profile_activate", "coding"
    return None
