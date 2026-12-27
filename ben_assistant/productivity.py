from __future__ import annotations

import shutil
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any


class ProductivityService:
    def __init__(self, memory, app=None) -> None:
        self.memory = memory
        self.app = app
        self._timers: dict[str, threading.Timer] = {}

    def set_timer(self, seconds: int, label: str = "Timer") -> str:
        timer_id = uuid.uuid4().hex[:8]
        timer = threading.Timer(max(1, seconds), lambda: None)
        timer.daemon = False
        timer.start()
        self._timers[timer_id] = timer
        items = list(self.memory.recall("timers", []) or [])
        items.append({"id": timer_id, "label": label, "due": time.time() + seconds})
        self.memory.remember("timers", items)
        return f"Timer set for {self._format_duration(seconds)}."

    def add_reminder(self, when: str, text: str) -> str:
        reminders = list(self.memory.recall("reminders", []) or [])
        reminders.append({"id": uuid.uuid4().hex[:8], "when": when, "text": text, "status": "active"})
        self.memory.remember("reminders", reminders)
        return f"Reminder saved for {when}: {text}."

    def list_reminders(self) -> str:
        active = [item for item in self.memory.recall("reminders", []) or [] if item.get("status") == "active"]
        if not active:
            return "You have no active reminders."
        return "\n".join(f"{index}. {item['when']} - {item['text']}" for index, item in enumerate(active, 1))

    def cancel_reminder(self, index: int) -> bool:
        reminders = list(self.memory.recall("reminders", []) or [])
        active_indices = [i for i, item in enumerate(reminders) if item.get("status") == "active"]
        if index < 1 or index > len(active_indices):
            return False
        reminders[active_indices[index - 1]]["status"] = "cancelled"
        self.memory.remember("reminders", reminders)
        return True

    @staticmethod
    def open_known_folder(name: str) -> bool:
        folders = {
            "downloads": Path.home() / "Downloads",
            "documents": Path.home() / "Documents",
            "desktop": Path.home() / "Desktop",
        }
        target = folders.get(str(name or "").lower())
        if target is None or not target.exists():
            return False
        try:
            os.startfile(str(target))  # type: ignore[attr-defined]
            return True
        except OSError:
            return False

    @staticmethod
    def find_files(query: str, roots: list[Path] | None = None, limit: int = 20) -> list[Path]:
        search_roots = roots or [Path.home() / "Downloads", Path.home() / "Documents", Path.home() / "Desktop"]
        needle = query.lower()
        found: list[Path] = []
        for root in search_roots:
            if not root.exists():
                continue
            for path in root.iterdir():
                if needle in path.name.lower():
                    found.append(path)
                    if len(found) >= limit:
                        return found
        return found

    @staticmethod
    def recent_pdfs(limit: int = 10) -> list[Path]:
        files = ProductivityService.find_files(".pdf", limit=100)
        return sorted(files, key=lambda path: path.stat().st_mtime, reverse=True)[:limit]

    @staticmethod
    def copy_file(source: str, destination: str, overwrite: bool = False) -> bool:
        src, dst = Path(source).expanduser().resolve(), Path(destination).expanduser().resolve()
        if not src.is_file() or (dst.exists() and not overwrite):
            return False
        if dst.is_dir():
            dst = dst / src.name
        shutil.copy2(src, dst)
        return True

    @staticmethod
    def move_file(source: str, destination: str, overwrite: bool = False) -> bool:
        src, dst = Path(source).expanduser().resolve(), Path(destination).expanduser().resolve()
        if not src.is_file() or (dst.exists() and not overwrite):
            return False
        if dst.is_dir():
            dst = dst / src.name
        shutil.move(str(src), str(dst))
        return True

    @staticmethod
    def _format_duration(seconds: int) -> str:
        if seconds % 3600 == 0:
            return f"{seconds // 3600} hours"
        if seconds % 60 == 0:
            return f"{seconds // 60} minutes"
        return f"{seconds} seconds"
