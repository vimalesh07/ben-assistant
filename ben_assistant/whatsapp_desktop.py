from __future__ import annotations

import json
import os
import re
import time
import urllib.parse
from pathlib import Path
from typing import Any


class WhatsAppDesktopController:
    def __init__(self, tasks, logger=None, contacts_path: str | Path | None = None, web_fallback=None, prefer_native: bool = True) -> None:
        self.tasks = tasks
        self.logger = logger
        self.web_fallback = web_fallback
        self.prefer_native = prefer_native
        self.contacts_path = Path(contacts_path or Path(__file__).resolve().parent / "whatsapp_contacts.json")
        self.contacts = self._load_contacts()
        self.backend = ""
        self.current_contact = ""
        self.pending_message: dict[str, str] | None = None

    def available(self) -> bool:
        return self._native_running() or self._launch_native(probe=True)

    def open(self) -> bool:
        if self.prefer_native:
            running = self._native_running()
            launched = self._launch_native()
            if running or launched:
                self.backend = "native"
                return self._focus_native() or launched
        return False

    def close(self) -> bool:
        try:
            import psutil

            closed = False
            for process in psutil.process_iter(["name"]):
                if "whatsapp" in str(process.info.get("name") or "").lower():
                    process.terminate()
                    closed = True
            return closed
        except Exception:
            return False

    def focus(self) -> bool:
        if self.backend != "native" and not self.open():
            return False
        return self._focus_native()

    def _focus_native(self) -> bool:
        try:
            import pygetwindow as gw

            for _attempt in range(6):
                windows = [window for window in gw.getAllWindows() if "whatsapp" in (window.title or "").lower()]
                if windows:
                    window = windows[0]
                    if window.isMinimized:
                        window.restore()
                    window.activate()
                    return True
                time.sleep(0.25)
            return False
        except Exception:
            return False

    def resolve_contact(self, name: str) -> tuple[str | None, list[str]]:
        normalized = self._normalize_name(name)
        verified = {
            label: value for label, value in self.contacts.items()
            if bool(value.get("verified", False))
        }
        exact = [label for label, value in verified.items() if normalized in {self._normalize_name(label), self._normalize_name(str(value.get("alias", "")))}]
        if len(exact) == 1:
            return exact[0], exact
        partial = [label for label in verified if normalized and normalized in self._normalize_name(label)]
        return (partial[0], partial) if len(partial) == 1 else (None, partial)

    def open_chat(self, contact: str) -> bool:
        resolved, candidates = self.resolve_contact(contact)
        if resolved is None:
            return False
        if not self.focus():
            return False
        phone = re.sub(r"\D", "", str(self.contacts.get(resolved, {}).get("phone") or ""))
        if phone:
            try:
                os.startfile("whatsapp://send?" + urllib.parse.urlencode({"phone": phone}))  # type: ignore[attr-defined]
                self.current_contact = resolved
                return True
            except OSError:
                pass
        import pyautogui
        import pyperclip

        pyautogui.hotkey("ctrl", "f")
        pyperclip.copy(resolved)
        pyautogui.hotkey("ctrl", "v")
        time.sleep(0.4)
        pyautogui.press("enter")
        self.current_contact = resolved
        context = self.tasks.create("whatsapp", f"open chat with {resolved}", normalized_intent="whatsapp.open_chat", collected_slots={"contact": resolved})
        self.tasks.update(context)
        return True

    def draft(self, contact: str, message: str) -> bool:
        if not self.open_chat(contact):
            return False
        import pyautogui
        import pyperclip

        clean = str(message or "").strip()
        if not clean:
            return False
        pyperclip.copy(clean)
        pyautogui.hotkey("ctrl", "v")
        self.pending_message = {"contact": self.current_contact, "message": clean}
        return True

    def send(self, contact: str, message: str) -> bool:
        clean = str(message or "").strip()
        resolved, _candidates = self.resolve_contact(contact)
        if resolved is None:
            return False
        if not self.pending_message or self.pending_message != {"contact": resolved, "message": clean}:
            if not self.draft(contact, clean):
                return False
        import pyautogui

        pyautogui.press("enter")
        if self.logger:
            self.logger.info("WhatsApp message sent to verified contact alias=%s length=%d", self._redact(contact), len(clean))
        self.pending_message = None
        return True

    def reply_draft(self, message: str) -> bool:
        if not self.current_contact:
            return False
        return self.draft(self.current_contact, message)

    def send_current(self, message: str) -> bool:
        if not self.current_contact:
            return False
        return self.send(self.current_contact, message)

    def send_file(self, contact: str, path: str) -> bool:
        file_path = Path(path).expanduser().resolve()
        if not file_path.is_file() or not self.open_chat(contact):
            return False
        import pyautogui
        import pyperclip

        pyautogui.hotkey("ctrl", "o")
        time.sleep(0.2)
        pyperclip.copy(str(file_path))
        pyautogui.hotkey("ctrl", "v")
        pyautogui.press("enter")
        time.sleep(0.4)
        pyautogui.press("enter")
        if self.logger:
            self.logger.info("WhatsApp file sent to verified alias=%s filename=%s", self._redact(contact), file_path.name)
        return True

    def _launch_native(self, probe: bool = False) -> bool:
        if probe and os.name != "nt":
            return False
        try:
            if not probe:
                os.startfile("whatsapp:")  # type: ignore[attr-defined]
                time.sleep(0.8)
            return True
        except OSError:
            return False

    @staticmethod
    def _native_running() -> bool:
        try:
            import psutil

            return any("whatsapp" in str(item.info.get("name") or "").lower() for item in psutil.process_iter(["name"]))
        except Exception:
            return False

    def _load_contacts(self) -> dict[str, dict[str, Any]]:
        try:
            payload = json.loads(self.contacts_path.read_text(encoding="utf-8"))
            return {str(key): dict(value) for key, value in payload.items() if isinstance(value, dict)}
        except (OSError, ValueError, TypeError):
            return {}

    @staticmethod
    def _normalize_name(value: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", str(value or "").lower()).strip()

    @staticmethod
    def _redact(value: str) -> str:
        text = str(value or "")
        return text[:1] + "***" if text else "***"
