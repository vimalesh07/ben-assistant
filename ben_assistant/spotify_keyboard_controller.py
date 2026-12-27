from __future__ import annotations

import time

import pyautogui

from ben_assistant.logger import get_logger
from ben_assistant.spotify_action_guard import SpotifyActionGuard


WINDOWS_VOLUME_POINTS_PER_PRESS = 2
DEFAULT_VOLUME_STEP = 10


class SpotifyKeyboardController:
    """Keyboard-first controls for the Spotify desktop app."""

    def __init__(self, guard: SpotifyActionGuard, logger=None) -> None:
        self.guard = guard
        self.logger = logger or get_logger()
        pyautogui.FAILSAFE = False

    def play_pause(self) -> bool:
        if self.focus_spotify():
            self._press_shortcut("space")
            return True
        self._press_media_key("playpause")
        return True

    def next_track(self) -> bool:
        self._press_media_key("nexttrack")
        return True

    def previous_track(self) -> bool:
        self._press_media_key("prevtrack")
        return True

    def volume_up(self) -> bool:
        self._press_volume_key("volumeup", DEFAULT_VOLUME_STEP)
        return True

    def volume_down(self) -> bool:
        self._press_volume_key("volumedown", DEFAULT_VOLUME_STEP)
        return True

    def mute(self) -> bool:
        self._press_media_key("volumemute")
        return True

    def shuffle(self) -> bool:
        if not self.focus_spotify():
            return False
        self._hotkey_shortcut("ctrl", "s")
        return True

    def repeat(self) -> bool:
        if not self.focus_spotify():
            return False
        self._hotkey_shortcut("ctrl", "r")
        return True

    def open_search(self) -> bool:
        if not self.focus_spotify():
            return False
        self._hotkey_shortcut("ctrl", "l")
        return True

    def search(self, query: str) -> bool:
        if not self.open_search():
            return False
        time.sleep(0.15)
        pyautogui.write(query, interval=0.01)
        self.logger.info("Typed Spotify search query")
        time.sleep(0.15)
        pyautogui.press("enter")
        self.logger.info("Used keyboard shortcut: enter")
        return True

    def focus_spotify(self) -> bool:
        focused = self.guard.focus_spotify_window()
        if focused:
            self.logger.info("Spotify focused successfully")
        return focused

    def _press_shortcut(self, key: str) -> None:
        pyautogui.press(key)
        self.logger.info("Used keyboard shortcut: %s", key)
        self.logger.info("Could not verify UI state, but command was sent safely")

    def _hotkey_shortcut(self, *keys: str) -> None:
        pyautogui.hotkey(*keys)
        self.logger.info("Used keyboard shortcut: %s", "+".join(keys))
        self.logger.info("Could not verify UI state, but command was sent safely")

    def _press_media_key(self, key: str) -> None:
        pyautogui.press(key)
        self.logger.info("Used media key fallback: %s", key)
        self.logger.info("Could not verify UI state, but command was sent safely")

    def _press_volume_key(self, key: str, volume_step: int) -> None:
        press_count = max(1, round(volume_step / WINDOWS_VOLUME_POINTS_PER_PRESS))
        for _ in range(press_count):
            pyautogui.press(key)
            time.sleep(0.03)
        self.logger.info(
            "Used media key fallback: %s x%s for about %s volume points",
            key,
            press_count,
            volume_step,
        )
        self.logger.info("Could not verify UI state, but command was sent safely")
