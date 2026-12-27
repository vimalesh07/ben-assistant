from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict


_SAVE_LOCK = threading.Lock()
DEFAULT_MEMORY: Dict[str, Any] = {
    "last_session_date": "",
    "has_introduced": False,
    "session_start_time": "",
    "last_action_type": "",
    "last_action_target": "",
    "banter_response_count": 0,
    "clarify_pending": None,
    "session_action_count": 0,
}


class LearningMemory:
    """Simple JSON-backed memory for user preferences and context."""

    def __init__(self, path: str | None = None) -> None:
        self.path = Path(path or "memory.json")
        self.data: Dict[str, Any] = {}
        self._load()

    def _load(self) -> None:
        if self.path.exists():
            raw = self.path.read_text(encoding="utf-8").strip()
            if not raw:
                self.data = {}
                self._ensure_defaults(save=False)
                return
            try:
                loaded = json.loads(raw)
            except json.JSONDecodeError:
                loaded = self._recover_corrupt_json(raw)
            self.data = loaded if isinstance(loaded, dict) else {}
        self._ensure_defaults(save=False)

    def save(self) -> None:
        temp_path = self.path.with_name(
            f"{self.path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        )
        payload = json.dumps(self.data, indent=2)
        with _SAVE_LOCK:
            temp_path.write_text(payload, encoding="utf-8")
            last_error: PermissionError | None = None
            for _attempt in range(8):
                try:
                    temp_path.replace(self.path)
                    return
                except PermissionError as exc:
                    last_error = exc
                    time.sleep(0.05)
            try:
                temp_path.unlink(missing_ok=True)
            except Exception:
                pass
            if last_error:
                raise last_error

    def remember(self, key: str, value: Any) -> None:
        self.data[key] = value
        self.save()

    def recall(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)

    def append_exchange(self, user_text: str, assistant_text: str = "", limit: int = 8) -> None:
        exchanges = list(self.data.get("conversation_context") or [])
        exchanges.append({"role": "user", "content": user_text})
        if assistant_text:
            exchanges.append({"role": "assistant", "content": assistant_text})
        self.data["conversation_context"] = exchanges[-limit:]
        self.save()

    def preferences(self) -> dict[str, Any]:
        return dict(self.data.get("preferences") or {})

    def remember_preference(self, key: str, value: Any) -> None:
        preferences = self.preferences()
        preferences[key] = value
        self.data["preferences"] = preferences
        self.save()

    def get_preference(self, key: str, default: Any = None) -> Any:
        return self.preferences().get(key, default)

    def update_preference(self, key: str, value: Any) -> None:
        self.remember_preference(key, value)

    def ensure_session(self, now: Any | None = None) -> None:
        from datetime import datetime

        current = now or datetime.now()
        changed = self._ensure_defaults(save=False)
        if not self.data.get("session_start_time"):
            self.data["session_start_time"] = current.isoformat(timespec="seconds")
            changed = True
        if changed:
            self.save()

    def remember_action(self, action_type: str, target: Any = "") -> None:
        self.data["last_action_type"] = str(action_type or "")
        self.data["last_action_target"] = "" if target is None else str(target)
        self.data["session_action_count"] = int(self.data.get("session_action_count") or 0) + 1
        self.save()

    def _ensure_defaults(self, save: bool = True) -> bool:
        changed = False
        for key, value in DEFAULT_MEMORY.items():
            if key not in self.data:
                self.data[key] = value
                changed = True
        if changed and save:
            self.save()
        return changed

    def _recover_corrupt_json(self, raw: str) -> Dict[str, Any]:
        backup = self.path.with_suffix(self.path.suffix + ".broken")
        backup.write_text(raw, encoding="utf-8")

        decoder = json.JSONDecoder()
        try:
            loaded, _end = decoder.raw_decode(raw)
        except json.JSONDecodeError:
            self.data = {}
            self.save()
            return {}
        if isinstance(loaded, dict):
            self.data = loaded
            self.save()
            return loaded
        self.data = {}
        self.save()
        return {}
