from __future__ import annotations

import ctypes
import time
from ctypes import wintypes
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import psutil
import pyautogui
import pygetwindow as gw
from pywinauto import Application

from ben_assistant.logger import get_logger


class SpotifyFocusError(RuntimeError):
    """Raised when a desktop action would target a non-Spotify window."""


@dataclass
class WindowInfo:
    handle: int
    title: str
    process_id: int
    process_name: str


@dataclass
class RectInfo:
    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top


class SpotifyActionGuard:
    """Guards every Spotify desktop action with foreground-process checks."""

    def __init__(self, logger=None) -> None:
        self.logger = logger or get_logger()
        self.last_error = ""
        self.screenshot_dir = Path("logs") / "screenshots"
        self.screenshot_dir.mkdir(parents=True, exist_ok=True)

    def safe_spotify_action(self, action_name: str, callback: Callable[[], bool]) -> tuple[bool, str]:
        self.logger.info("Action attempted: %s", action_name)
        try:
            before = self.get_foreground_info()
            self._log_window_info("Active window before action", before)

            if not self.focus_spotify_window():
                message = "I could not focus Spotify desktop app, so I did not send keyboard commands."
                self.last_error = message
                self.logger.info("Spotify focus attempted: failed")
                self.capture_failure(action_name, "focus failed")
                return False, message

            after_focus = self.assert_spotify_foreground()
            self._log_window_info("Active window after focus", after_focus)
            self.logger.info("Spotify foreground assertion passed: yes")

            self.close_blocking_popups()
            after_popups = self.assert_spotify_foreground()
            self._log_window_info("Active window after popups", after_popups)

            success = callback()
            self.assert_spotify_foreground()
            self.last_error = "" if success else f"Action returned false: {action_name}"
            return success, ""
        except SpotifyFocusError as exc:
            self.last_error = str(exc)
            self.logger.info("Spotify foreground assertion passed: no")
            self.logger.info("Any exception: %s", exc)
            self.capture_failure(action_name, str(exc))
            return False, "I could not focus Spotify desktop app, so I did not send keyboard commands."
        except Exception as exc:
            self.last_error = str(exc)
            self.logger.exception("Any exception: %s", exc)
            self.capture_failure(action_name, str(exc))
            return False, f"I could not complete {action_name} in Spotify desktop app."

    def focus_spotify_window(self) -> bool:
        info = self.find_spotify_window()
        self.logger.info("Spotify window found: %s", bool(info))
        if info is None:
            return False

        try:
            for window in gw.getWindowsWithTitle(info.title):
                if int(getattr(window, "_hWnd", 0) or 0) != info.handle:
                    continue
                if window.isMinimized:
                    window.restore()
                window.activate()
                time.sleep(0.5)
                break
        except Exception as exc:
            self.logger.info("pygetwindow focus failed, trying Win32 focus: %s", exc)

        if not self._is_spotify_foreground():
            self._focus_with_pywinauto(info)
        if not self._is_spotify_foreground():
            self._force_foreground(info.handle)

        try:
            self.assert_spotify_foreground()
            self.logger.info("Spotify focus attempted: success")
            return True
        except SpotifyFocusError as exc:
            self.logger.info("Spotify focus attempted: failed (%s)", exc)
            return False

    def _focus_with_pywinauto(self, info: WindowInfo) -> None:
        try:
            app = Application(backend="uia").connect(process=info.process_id)
            window = app.window(handle=info.handle)
            window.restore()
            window.set_focus()
            time.sleep(0.5)
        except Exception as exc:
            self.logger.info("pywinauto focus failed: %s", exc)

    def _force_foreground(self, hwnd: int) -> None:
        try:
            user32 = ctypes.windll.user32
            foreground = user32.GetForegroundWindow()
            current_thread = ctypes.windll.kernel32.GetCurrentThreadId()
            foreground_thread = user32.GetWindowThreadProcessId(foreground, None)
            target_thread = user32.GetWindowThreadProcessId(hwnd, None)

            user32.ShowWindow(hwnd, 9)
            user32.AttachThreadInput(current_thread, foreground_thread, True)
            user32.AttachThreadInput(current_thread, target_thread, True)
            user32.BringWindowToTop(hwnd)
            user32.SetActiveWindow(hwnd)
            user32.SetForegroundWindow(hwnd)
            user32.AttachThreadInput(current_thread, target_thread, False)
            user32.AttachThreadInput(current_thread, foreground_thread, False)
            time.sleep(0.5)
        except Exception as exc:
            self.logger.info("Win32 foreground focus failed: %s", exc)

    def _is_spotify_foreground(self) -> bool:
        info = self.get_foreground_info()
        return bool(info and info.process_name.lower() == "spotify.exe")

    def close_blocking_popups(self) -> None:
        self.assert_spotify_foreground()
        pyautogui.press("esc")
        time.sleep(0.1)
        self.assert_spotify_foreground()
        pyautogui.press("esc")
        time.sleep(0.1)

    def assert_spotify_foreground(self) -> WindowInfo:
        info = self.get_foreground_info()
        if info is None:
            raise SpotifyFocusError("Spotify is not focused. Active window: <none>, process: <none>")
        if info.process_name.lower() != "spotify.exe":
            raise SpotifyFocusError(
                f"Spotify is not focused. Active window: {info.title}, process: {info.process_name}"
            )
        return info

    def get_foreground_info(self) -> Optional[WindowInfo]:
        hwnd = int(ctypes.windll.user32.GetForegroundWindow())
        if not hwnd:
            return None
        return self._window_info(hwnd)

    def find_spotify_window(self) -> Optional[WindowInfo]:
        matches: list[WindowInfo] = []

        def callback(hwnd: int, _lparam: int) -> bool:
            if not ctypes.windll.user32.IsWindowVisible(hwnd):
                return True
            info = self._window_info(hwnd)
            if info and info.process_name.lower() == "spotify.exe":
                matches.append(info)
            return True

        enum_proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)(callback)
        ctypes.windll.user32.EnumWindows(enum_proc, 0)
        return matches[0] if matches else None

    def get_window_title(self) -> Optional[str]:
        info = self.find_spotify_window()
        return info.title if info else None

    def get_spotify_window_rect(self) -> Optional[RectInfo]:
        info = self.find_spotify_window()
        if info is None:
            return None
        rect = wintypes.RECT()
        if not ctypes.windll.user32.GetWindowRect(info.handle, ctypes.byref(rect)):
            return None
        return RectInfo(left=rect.left, top=rect.top, right=rect.right, bottom=rect.bottom)

    def capture_failure(self, action_name: str, reason: str) -> None:
        try:
            timestamp = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
            safe_name = "".join(ch if ch.isalnum() else "_" for ch in action_name).strip("_")
            path = self.screenshot_dir / f"spotify_failure_{safe_name}_{timestamp}.png"
            pyautogui.screenshot(str(path))
            self.logger.info("Saved failure screenshot to %s (reason=%s)", path, reason)
        except Exception as exc:
            self.logger.exception("Could not save failure screenshot: %s", exc)

    def _window_info(self, hwnd: int) -> Optional[WindowInfo]:
        title = self._window_title(hwnd)
        process_id = wintypes.DWORD()
        ctypes.windll.user32.GetWindowThreadProcessId(hwnd, ctypes.byref(process_id))
        pid = int(process_id.value)
        process_name = ""
        if pid:
            try:
                process_name = psutil.Process(pid).name()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                process_name = ""
        return WindowInfo(handle=hwnd, title=title, process_id=pid, process_name=process_name)

    def _window_title(self, hwnd: int) -> str:
        length = ctypes.windll.user32.GetWindowTextLengthW(hwnd)
        buffer = ctypes.create_unicode_buffer(length + 1)
        ctypes.windll.user32.GetWindowTextW(hwnd, buffer, length + 1)
        return buffer.value

    def _log_window_info(self, label: str, info: Optional[WindowInfo]) -> None:
        if info is None:
            self.logger.info("%s: <none>", label)
            self.logger.info("%s process: <none>", label)
            return
        self.logger.info("%s: %s", label, info.title)
        self.logger.info("%s process: %s", label, info.process_name)
