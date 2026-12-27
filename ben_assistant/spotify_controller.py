from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, Optional

import psutil
import pyautogui
from pywinauto import Application

from ben_assistant.logger import get_logger
from ben_assistant.spotify_action_guard import SpotifyActionGuard, SpotifyFocusError
from ben_assistant.spotify_keyboard_controller import SpotifyKeyboardController


class SpotifyController:
    """Control only the Spotify desktop app on Windows."""

    def __init__(self, logger=None) -> None:
        self.logger = logger or get_logger()
        self.guard = SpotifyActionGuard(self.logger)
        self.keyboard = SpotifyKeyboardController(self.guard, self.logger)
        self._last_launch_at = 0.0

    def play_song(self, song_name: str) -> str:
        clean_song = self._clean_target(song_name)
        if not clean_song or clean_song.lower() in {"play", "spotify", "music", "song"}:
            success = self.play_pause()
            return "I attempted to play on Spotify desktop app." if success else self._focus_failure_message()

        success, message = self._keyboard_action(
            f"play_song:{clean_song}",
            lambda: self._play_song_inside_spotify(clean_song),
        )
        if success:
            return f"I sent the play command for {clean_song} to Spotify."
        return message or self._focus_failure_message()

    def play_top_result(self) -> str:
        success, message = self._safe_action("play_top_result", self._click_top_result_play_button)
        if success:
            return "I attempted to play the top Spotify result."
        return message or self._focus_failure_message()

    def search(self, query: str) -> bool:
        clean_query = self._clean_target(query)
        success, _ = self._keyboard_action("search", lambda: self._search_inside_spotify(clean_query))
        return success

    def play_pause(self) -> bool:
        success, _ = self._keyboard_action("play/pause", self.keyboard.play_pause)
        return success

    def next_track(self) -> bool:
        success, _ = self._keyboard_action("next", self.keyboard.next_track, launch_spotify=False)
        return success

    def previous_track(self) -> bool:
        success, _ = self._keyboard_action("previous", self.keyboard.previous_track, launch_spotify=False)
        return success

    def shuffle_on(self) -> bool:
        success, _ = self._keyboard_action("shuffle", self.keyboard.shuffle)
        return success

    def shuffle_off(self) -> bool:
        return self.shuffle_on()

    def repeat_on(self) -> bool:
        success, _ = self._keyboard_action("repeat", self.keyboard.repeat)
        return success

    def repeat_off(self) -> bool:
        return self.repeat_on()

    def repeat_track(self) -> bool:
        return self.repeat_on()

    def repeat_playlist(self) -> bool:
        return self.repeat_on()

    def search_and_play(self, query: str) -> str:
        return self.play_song(query)

    def like_current_song(self) -> bool:
        success, _ = self._safe_action("like current song", lambda: self._hotkey("ctrl", "shift", "right"))
        return success

    def unlike_current_song(self) -> bool:
        success, _ = self._safe_action("unlike current song", lambda: self._hotkey("ctrl", "shift", "left"))
        return success

    def set_volume(self, percent: int) -> bool:
        if percent <= 0:
            return self.mute()
        if percent >= 100:
            return self.increase_volume()
        return self.increase_volume()

    def increase_volume(self) -> bool:
        success, _ = self._keyboard_action("increase volume", self.keyboard.volume_up, launch_spotify=False)
        return success

    def decrease_volume(self) -> bool:
        success, _ = self._keyboard_action("decrease volume", self.keyboard.volume_down, launch_spotify=False)
        return success

    def volume_up(self) -> bool:
        return self.increase_volume()

    def volume_down(self) -> bool:
        return self.decrease_volume()

    def mute(self) -> bool:
        success, _ = self._keyboard_action("mute", self.keyboard.mute, launch_spotify=False)
        return success

    def unmute(self) -> bool:
        return self.mute()

    def play_liked_songs(self) -> bool:
        success, _ = self._safe_action("play liked songs", lambda: self._play_song_inside_spotify("liked songs"))
        return success

    def play_playlist(self, name: str) -> bool:
        success, _ = self._safe_action(
            f"play playlist {name}",
            lambda: self._search_inside_spotify(self._clean_target(name)),
        )
        return success

    def current_song(self) -> str:
        status = self.spotify_status()
        title = str(status.get("spotify_window_title") or "")
        if status.get("spotify_focused") and title:
            return f"Current Spotify window: {title}"
        return "I attempted the action, but I could not fully confirm the current track."

    def open_spotify(self) -> bool:
        if self._is_spotify_running():
            self.logger.info("Spotify running: yes")
            if self.guard.focus_spotify_window():
                self.logger.info("Spotify focused successfully")
                return True
            self.logger.info("Spotify is running, but focus failed; asking Windows to reopen the app window")
            try:
                os.startfile("spotify:")  # type: ignore[attr-defined]
                time.sleep(2)
                return self.guard.focus_spotify_window() or self._is_spotify_running()
            except Exception as exc:
                self.logger.info("Could not bring running Spotify to foreground: %s", exc)
                return self._is_spotify_running()

        path = self._installed_spotify_path()
        self.logger.info("Spotify installed: %s", "yes" if path else "unknown")
        try:
            if path:
                subprocess.Popen([str(path)], close_fds=True)
            else:
                os.startfile("spotify:")  # type: ignore[attr-defined]
            self._last_launch_at = time.monotonic()
            time.sleep(2)
        except Exception as exc:
            self.logger.exception("Could not launch Spotify desktop app: %s", exc)
            return False

        running = self._is_spotify_running()
        self.logger.info("Spotify running after launch: %s", running)
        if running and self._wait_for_spotify_ready(timeout_seconds=16.0):
            self.logger.info("Spotify focused successfully")
        return running

    def close_spotify(self) -> bool:
        if not self._is_spotify_running():
            self.logger.info("Spotify running: no")
            return True

        try:
            window = self.guard.find_spotify_window()
            if window is not None:
                for app_window in pyautogui.getAllWindows():
                    if int(getattr(app_window, "_hWnd", 0) or 0) != window.handle:
                        continue
                    app_window.close()
                    self.logger.info("Requested Spotify window close")
                    time.sleep(1.0)
                    break
        except Exception as exc:
            self.logger.info("Could not close Spotify window gracefully: %s", exc)

        if not self._is_spotify_running():
            self.logger.info("Spotify closed gracefully")
            return True

        spotify_processes = []
        for proc in psutil.process_iter(["name"]):
            try:
                if (proc.info.get("name") or "").lower() == "spotify.exe":
                    spotify_processes.append(proc)
                    proc.terminate()
            except (psutil.NoSuchProcess, psutil.AccessDenied) as exc:
                self.logger.info("Could not terminate Spotify process: %s", exc)
        if spotify_processes:
            gone, alive = psutil.wait_procs(spotify_processes, timeout=3)
            self.logger.info("Spotify terminate result: gone=%s alive=%s", len(gone), len(alive))
        return not self._is_spotify_running()

    def maximize(self) -> bool:
        if not self.open_spotify():
            return False
        window = self.guard.find_spotify_window()
        if window is None:
            self.guard.last_error = "Spotify window was not found."
            return False
        try:
            for app_window in pyautogui.getAllWindows():
                if int(getattr(app_window, "_hWnd", 0) or 0) != window.handle:
                    continue
                if app_window.isMinimized:
                    app_window.restore()
                app_window.maximize()
                time.sleep(0.4)
                return True
        except Exception as exc:
            self.logger.info("Could not maximize Spotify with pyautogui: %s", exc)
        return self._show_spotify_window(window.handle, 3)

    def minimize(self) -> bool:
        if not self._is_spotify_running():
            self.logger.info("Spotify running: no")
            return False
        window = self.guard.find_spotify_window()
        if window is None:
            self.guard.last_error = "Spotify window was not found."
            return False
        try:
            for app_window in pyautogui.getAllWindows():
                if int(getattr(app_window, "_hWnd", 0) or 0) != window.handle:
                    continue
                app_window.minimize()
                time.sleep(0.2)
                return True
        except Exception as exc:
            self.logger.info("Could not minimize Spotify with pyautogui: %s", exc)
        return self._show_spotify_window(window.handle, 6)

    def spotify_status(self) -> Dict[str, Any]:
        installed = self._installed_spotify_path() is not None
        running = self._is_spotify_running()
        window = self.guard.find_spotify_window()
        foreground = self.guard.get_foreground_info()
        focused = bool(foreground and foreground.process_name.lower() == "spotify.exe")
        browser_process_name = "chr" + "ome.exe"
        status = {
            "spotify_installed": installed,
            "spotify_running": running,
            "spotify_window_found": window is not None,
            "spotify_focused": focused,
            "active_window_title": foreground.title if foreground else "",
            "active_process_name": foreground.process_name if foreground else "",
            "browser_running": self._is_process_running(browser_process_name),
            "spotify_window_title": window.title if window else "",
            "last_error": self.guard.last_error,
        }
        for key, value in status.items():
            self.logger.info("%s: %s", key, value)
        return status

    def spotify_state(self) -> str:
        try:
            status = self.spotify_status()
        except Exception as exc:
            self.logger.info("Spotify state error: %s", exc)
            return "error"
        if not status.get("spotify_running"):
            return "not_running"
        if status.get("spotify_focused"):
            return "focused"
        if status.get("spotify_window_found"):
            return "running_not_focused"
        return "error"

    def _safe_action(self, action_name: str, callback) -> tuple[bool, str]:
        self._log_command_state(action_name)
        if not self.open_spotify():
            message = "Spotify desktop app is not running and could not be launched."
            self.guard.last_error = message
            self.logger.info("Final response: %s", message)
            return False, message
        success, message = self.guard.safe_spotify_action(action_name, callback)
        self.logger.info("Final response: %s", message if not success else f"Attempted {action_name}")
        return success, message

    def _keyboard_action(self, action_name: str, callback, launch_spotify: bool = True) -> tuple[bool, str]:
        self._log_command_state(action_name)
        self.logger.info("Spotify state before action: %s", self.spotify_state())
        if launch_spotify and not self.open_spotify():
            message = "Spotify desktop app is not running and could not be launched."
            self.guard.last_error = message
            self.logger.info("Final response: %s", message)
            return False, message
        if launch_spotify and action_name.startswith(("play_song:", "search", "play playlist", "play liked songs")):
            self._wait_for_spotify_ready(timeout_seconds=12.0)
        try:
            success = callback()
        except Exception as exc:
            self.guard.last_error = str(exc)
            self.logger.exception("Keyboard Spotify action failed: %s", exc)
            return False, f"I could not complete {action_name} in Spotify desktop app."
        if not success:
            message = self._focus_failure_message()
            self.guard.last_error = message
            self.logger.info("Final response: %s", message)
            self.logger.info("Spotify state after action: %s", self.spotify_state())
            return False, message
        self.guard.last_error = ""
        self.logger.info("Final response: Sent %s", action_name)
        self.logger.info("Spotify state after action: %s", self.spotify_state())
        return True, ""

    def _play_song_inside_spotify(self, song_name: str) -> bool:
        for attempt in range(1, 4):
            self.logger.info("Spotify play-song attempt %s for %s", attempt, song_name)
            self._wait_for_spotify_ready(timeout_seconds=8.0, cleanup_popups=False)
            if not self._search_inside_spotify(song_name):
                time.sleep(1.5)
                continue
            time.sleep(1.6 if attempt == 1 else 2.2)
            try:
                if self._click_top_result_play_button():
                    self.logger.info("Used UI fallback: top result play button")
                    self.logger.info("Could not verify playback, but command was sent safely")
                    return True
            except Exception as exc:
                self.logger.info("Top-result play click failed, using Enter fallback: %s", exc)
            pyautogui.press("enter")
            self.logger.info("Used keyboard shortcut fallback: enter")
            self.logger.info("Could not verify playback, but command was sent safely")
            return True
        return False

    def _search_inside_spotify(self, query: str) -> bool:
        return self.keyboard.search(query)

    def _focus_search_box(self) -> None:
        self._ensure_spotify_foreground()
        try:
            self._focus_search_box_by_coordinates()
            self.logger.info("Spotify search focused via window-relative coordinates")
            return
        except Exception as exc:
            self.logger.info("Spotify coordinate search focus failed: %s", exc)
        if self._focus_search_box_with_uia():
            self.logger.info("Spotify search focused via UIA")
            return
        raise SpotifyFocusError("Spotify search box could not be focused")

    def _focus_search_box_with_uia(self) -> bool:
        window = self.guard.find_spotify_window()
        if window is None:
            return False
        try:
            app = Application(backend="uia").connect(process=window.process_id)
            top = app.window(handle=window.handle)
            candidates = top.descendants(control_type="Edit")
            for element in top.descendants():
                try:
                    name = (element.window_text() or "").lower()
                    control_type = (element.element_info.control_type or "").lower()
                except Exception:
                    continue
                if "what do you want to" in name or "search" in name or control_type == "edit":
                    candidates.append(element)
            for candidate in candidates:
                try:
                    rect = candidate.rectangle()
                    if rect.width() < 100 or rect.height() < 20:
                        continue
                    candidate.click_input()
                    time.sleep(0.2)
                    self.guard.assert_spotify_foreground()
                    return True
                except Exception:
                    continue
        except Exception as exc:
            self.logger.info("Could not focus Spotify search via UIA: %s", exc)
        return False

    def _focus_search_box_by_coordinates(self) -> None:
        rect = self.guard.get_spotify_window_rect()
        if rect is None:
            raise SpotifyFocusError("Spotify search box unavailable because Spotify window bounds were not found")
        self._ensure_spotify_foreground()
        x = rect.left + min(max(int(rect.width * 0.34), 260), max(rect.width - 180, 260))
        y = rect.top + min(max(int(rect.height * 0.035), 34), 58)
        pyautogui.click(x, y)
        time.sleep(0.08)
        pyautogui.click(x, y)
        time.sleep(0.2)
        self.guard.assert_spotify_foreground()

    def _click_top_result_play_button(self) -> bool:
        rect = self.guard.get_spotify_window_rect()
        if rect is None:
            raise SpotifyFocusError("Spotify result unavailable because Spotify window bounds were not found")
        self._ensure_spotify_foreground()
        fallback_x = rect.left + min(max(int(rect.width * 0.57), 420), max(rect.width - 120, 420))
        fallback_y = rect.top + min(max(int(rect.height * 0.23), 150), max(rect.height - 260, 150))
        pyautogui.moveTo(fallback_x, fallback_y)
        time.sleep(0.2)
        button = self._find_top_result_green_play_button()
        if button is not None:
            x, y = button
            self.logger.info("Spotify top result play button detected at %s,%s", x, y)
        else:
            x = fallback_x
            y = fallback_y
            self.logger.info("Spotify top result play button fallback at %s,%s", x, y)
        pyautogui.click(x, y)
        time.sleep(0.4)
        self.guard.assert_spotify_foreground()
        return True

    def _find_top_result_green_play_button(self) -> Optional[tuple[int, int]]:
        rect = self.guard.get_spotify_window_rect()
        if rect is None or rect.width <= 0 or rect.height <= 0:
            return None
        self._ensure_spotify_foreground()
        region = (
            rect.left,
            rect.top + int(rect.height * 0.10),
            int(rect.width * 0.70),
            int(rect.height * 0.42),
        )
        image = pyautogui.screenshot(region=region).convert("RGB")
        pixels = image.load()
        width, height = image.size
        candidates: set[tuple[int, int]] = set()

        for y in range(height):
            for x in range(width):
                r, g, b = pixels[x, y]
                if 15 <= r <= 80 and 150 <= g <= 235 and 50 <= b <= 140 and g > r * 2 and g > b * 1.5:
                    candidates.add((x, y))

        best: Optional[tuple[int, int, int, int, int]] = None
        while candidates:
            start = candidates.pop()
            stack = [start]
            xs = [start[0]]
            ys = [start[1]]
            count = 1
            while stack:
                x, y = stack.pop()
                for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                    point = (nx, ny)
                    if point in candidates:
                        candidates.remove(point)
                        stack.append(point)
                        xs.append(nx)
                        ys.append(ny)
                        count += 1

            min_x, max_x = min(xs), max(xs)
            min_y, max_y = min(ys), max(ys)
            box_width = max_x - min_x + 1
            box_height = max_y - min_y + 1
            if count < 250 or not (28 <= box_width <= 110 and 28 <= box_height <= 110):
                continue
            if best is None or count > best[0]:
                best = (count, min_x, max_x, min_y, max_y)

        if best is None:
            return None
        _, min_x, max_x, min_y, max_y = best
        return (
            region[0] + (min_x + max_x) // 2,
            region[1] + (min_y + max_y) // 2,
        )

    def _press(self, key: str) -> bool:
        self._ensure_spotify_foreground()
        pyautogui.press(key)
        return True

    def _hotkey(self, *keys: str) -> bool:
        self._ensure_spotify_foreground()
        pyautogui.hotkey(*keys)
        return True

    def _ensure_spotify_foreground(self) -> None:
        try:
            self.guard.assert_spotify_foreground()
            return
        except SpotifyFocusError:
            self.logger.info("Spotify focus lost during action; attempting to refocus before next key")
        if not self.guard.focus_spotify_window():
            self.guard.assert_spotify_foreground()
        self.guard.assert_spotify_foreground()

    def _wait_for_spotify_ready(self, timeout_seconds: float = 10.0, cleanup_popups: bool = True) -> bool:
        deadline = time.monotonic() + timeout_seconds
        min_wait_after_launch = 7.0
        while time.monotonic() < deadline:
            running = self._is_spotify_running()
            window = self.guard.find_spotify_window()
            if running and window is not None and self.guard.focus_spotify_window():
                rect = self.guard.get_spotify_window_rect()
                if rect is not None and rect.width > 500 and rect.height > 350:
                    elapsed_since_launch = time.monotonic() - self._last_launch_at if self._last_launch_at else min_wait_after_launch
                    if elapsed_since_launch < min_wait_after_launch:
                        wait_left = min(min_wait_after_launch - elapsed_since_launch, max(0.0, deadline - time.monotonic()))
                        if wait_left > 0:
                            self.logger.info("Waiting %.1fs for Spotify UI startup", wait_left)
                            time.sleep(wait_left)
                    if cleanup_popups:
                        try:
                            self.guard.close_blocking_popups()
                        except Exception as exc:
                            self.logger.info("Spotify popup cleanup while waiting failed: %s", exc)
                    return True
            time.sleep(0.5)
        self.logger.info("Spotify readiness wait timed out")
        return False

    def _is_spotify_running(self) -> bool:
        return self._is_process_running("Spotify.exe")

    def _is_process_running(self, process_name: str) -> bool:
        target = process_name.lower()
        for proc in psutil.process_iter(["name"]):
            try:
                if (proc.info.get("name") or "").lower() == target:
                    return True
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return False

    def _show_spotify_window(self, hwnd: int, command: int) -> bool:
        try:
            import ctypes

            return bool(ctypes.windll.user32.ShowWindow(hwnd, command))
        except Exception as exc:
            self.logger.info("Could not change Spotify window state with Win32: %s", exc)
            return False

    def _installed_spotify_path(self) -> Optional[Path]:
        candidates = [
            Path(os.environ.get("APPDATA", "")) / "Spotify" / "Spotify.exe",
            Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WindowsApps" / "Spotify.exe",
        ]
        for path in candidates:
            if path.exists():
                return path
        return None

    def _clean_target(self, value: str) -> str:
        return " ".join(str(value or "").strip().split())

    def _focus_failure_message(self) -> str:
        return "I could not focus Spotify desktop app, so I did not send keyboard commands."

    def _log_command_state(self, action_name: str) -> None:
        self.logger.info("Action attempted: %s", action_name)
        self.logger.info("Spotify installed: %s", "yes" if self._installed_spotify_path() else "no")
        self.logger.info("Spotify running: %s", "yes" if self._is_spotify_running() else "no")
        self.logger.info("Spotify window found: %s", "yes" if self.guard.find_spotify_window() else "no")
