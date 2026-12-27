from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class RoutineService:
    def __init__(self, profiles, productivity, path: str | Path | None = None) -> None:
        self.profiles = profiles
        self.productivity = productivity
        self.path = Path(path or Path(__file__).resolve().parent / "routines.json")
        self.routines = self._load()

    def start(self, name: str) -> str:
        key = " ".join(str(name or "").lower().split()).replace(" mode", "")
        routine = self.routines.get(key)
        if not routine:
            return ""
        profile = routine.get("profile")
        if profile:
            self.profiles.activate(profile)
        if routine.get("timer_minutes"):
            self.productivity.set_timer(int(routine["timer_minutes"]) * 60, label=key)
        return str(routine.get("response") or f"{key.title()} routine started.")

    def _load(self) -> dict[str, dict[str, Any]]:
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            return {str(key): dict(value) for key, value in payload.items()}
        except (OSError, ValueError, TypeError):
            return {}

