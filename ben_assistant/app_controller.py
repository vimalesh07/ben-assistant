from __future__ import annotations

import json
import os
import subprocess
import re
from pathlib import Path

import psutil


DEFAULT_APP_ALIASES = {
    "notepad": "notepad.exe",
    "notes": "notepad.exe",
    "calculator": "calc.exe",
    "calc": "calc.exe",
    "paint": "mspaint.exe",
    "mspaint": "mspaint.exe",
    "explorer": "explorer.exe",
    "file explorer": "explorer.exe",
    "files": "explorer.exe",
    "chrome": "chrome.exe",
    "google chrome": "chrome.exe",
    "browser": "chrome.exe",
    "spotify": "spotify.exe",
    "terminal": "wt.exe",
    "windows terminal": "wt.exe",
    "cmd": "cmd.exe",
    "command prompt": "cmd.exe",
    "powershell": "powershell.exe",
    "code": "code.cmd",
    "vscode": "code.cmd",
    "vs code": "code.cmd",
    "visual studio code": "code.cmd",
    "task manager": "taskmgr.exe",
    "taskmgr": "taskmgr.exe",
    "control panel": "control.exe",
    "edge": "msedge.exe",
    "microsoft edge": "msedge.exe",
    "word": "winword.exe",
    "excel": "excel.exe",
}


class AppController:
    def __init__(self, alias_path: str | Path | None = None, logger=None) -> None:
        self.alias_path = Path(alias_path or Path(__file__).resolve().parent / "app_aliases.json")
        self.logger = logger

    def open_app(self, name: str) -> bool:
        target = self._target_for(name)
        if not target:
            return False
        try:
            if Path(target).exists():
                os.startfile(target)  # type: ignore[attr-defined]
            else:
                subprocess.Popen(target, close_fds=True)
            return True
        except Exception as exc:
            if self.logger:
                self.logger.info("Could not open app %s: %s", name, exc)
            return False

    def close_app(self, name: str) -> bool:
        target = self._target_for(name)
        if not target:
            return False
        process_name = Path(target).name.lower()
        closed = False
        for proc in psutil.process_iter(["name"]):
            try:
                if (proc.info.get("name") or "").lower() == process_name:
                    proc.terminate()
                    closed = True
            except (psutil.NoSuchProcess, psutil.AccessDenied) as exc:
                if self.logger:
                    self.logger.info("Could not close app process %s: %s", process_name, exc)
        return closed

    def _target_for(self, name: str) -> str:
        key = " ".join(str(name or "").strip().lower().split())
        if not key:
            return ""
        aliases = DEFAULT_APP_ALIASES | self._load_aliases()
        if key in aliases:
            return str(aliases[key])
        # Popen receives an argument vector and never a shell command. Reject shell
        # metacharacters and only allow a plain executable/path as a fallback.
        if re.fullmatch(r"[a-z0-9_.-]+(?:\.exe)?", key, flags=re.IGNORECASE):
            return key
        candidate = Path(key)
        if candidate.is_absolute() and candidate.suffix.lower() == ".exe" and candidate.is_file():
            return str(candidate)
        return ""

    def _load_aliases(self) -> dict[str, str]:
        if not self.alias_path.exists():
            self.alias_path.write_text(json.dumps(DEFAULT_APP_ALIASES, indent=2), encoding="utf-8")
            return {}
        try:
            data = json.loads(self.alias_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
        return {str(key).lower(): str(value) for key, value in data.items()}
