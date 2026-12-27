from __future__ import annotations

import ctypes
import os
import re
import shutil
import subprocess
import time
import urllib.parse
from ctypes import wintypes
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Optional

import psutil
import pyautogui
import pygetwindow as gw
import pyperclip

from ben_assistant.logger import get_logger


CHROME_SHORTCUT_PATH: Path | None = None
DEFAULT_WHATSAPP_SELF_CONTACT = "you"


@dataclass
class ChromeWindowInfo:
    handle: int
    title: str
    process_id: int
    process_name: str


class ChromeController:
    """Small keyboard-first controller for the user's Chrome shortcut."""

    def __init__(self, logger=None, shortcut_path: Path | None = CHROME_SHORTCUT_PATH) -> None:
        self.logger = logger or get_logger()
        self.shortcut_path = shortcut_path
        self._research_tab_open = False
        self._research_query = ""

    def _resolve_chrome_target(self) -> Path | None:
        if self.shortcut_path and self.shortcut_path.exists():
            return self.shortcut_path
        candidates = [
            Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
            Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
            Path(os.environ.get("LOCALAPPDATA", "")) / "Google" / "Chrome" / "Application" / "chrome.exe",
            Path(os.environ.get("PROGRAMFILES", "")) / "Google" / "Chrome" / "Application" / "chrome.exe",
        ]
        which = shutil.which("chrome")
        if which:
            candidates.append(Path(which))
        for p in candidates:
            if p and p.exists():
                return p
        return self.shortcut_path

    def open_chrome(self) -> bool:
        if self._is_chrome_running():
            self.logger.info("Chrome running: yes")
            if self.focus_chrome():
                return True
            self.logger.info("Chrome is running, but focus failed; reopening shortcut")
        target = self._resolve_chrome_target()
        if not target or not target.exists():
            self.logger.info("Chrome target not found: %s", target or self.shortcut_path)
            return False
        try:
            if target.suffix.lower() == ".exe":
                subprocess.Popen([str(target)], close_fds=True)
            else:
                os.startfile(str(target))  # type: ignore[attr-defined]
            self.logger.info("Opened Chrome: %s", target)
            time.sleep(2.0)
            return self.focus_chrome() or self._is_chrome_running()
        except Exception as exc:
            self.logger.info("Could not open Chrome: %s", exc)
            return False

    def search(self, query: str) -> bool:
        clean_query = " ".join(str(query or "").strip().split())
        clean_query = re.sub(r"^(?:for|about)\s+", "", clean_query, flags=re.I).strip()
        if not clean_query:
            return self.open_chrome()
        url = "https://www.google.com/search?" + urllib.parse.urlencode({"q": clean_query})
        return self.open_new_tab(url)

    def open_new_tab(self, url: str) -> bool:
        clean_url = str(url or "").strip()
        if not clean_url:
            return False
        target = self._resolve_chrome_target()
        if target and target.exists() and target.suffix.lower() == ".exe":
            try:
                subprocess.Popen([str(target), clean_url], close_fds=True)
                self.logger.info("Opened Chrome tab via CLI: %s", clean_url)
                time.sleep(1.0)
                self.focus_chrome()
                return True
            except Exception as exc:
                self.logger.info("CLI Chrome open failed, falling back to keyboard: %s", exc)
        if not self.open_chrome():
            return False
        if not self.focus_chrome():
            self.logger.info("Chrome new-tab open aborted because Chrome could not be focused")
            return False
        if not self._is_chrome_foreground():
            self.logger.info("Chrome new-tab open aborted because active window is not Chrome")
            return False
        time.sleep(0.2)
        pyautogui.hotkey("ctrl", "t")
        self.logger.info("Chrome shortcut used: ctrl+t")
        time.sleep(0.1)
        pyautogui.hotkey("ctrl", "l")
        self.logger.info("Chrome shortcut used: ctrl+l")
        time.sleep(0.1)
        pyperclip.copy(clean_url)
        pyautogui.hotkey("ctrl", "v")
        self.logger.info("BEN-owned Chrome tab URL: %s", clean_url)
        pyautogui.press("enter")
        self.logger.info("Chrome shortcut used: enter")
        return True

    def open_background_tab(self, url: str) -> bool:
        return self.open_new_tab(url)

    def navigate_current_tab(self, url: str) -> bool:
        return self.open_url(url)

    def refresh_current_tab(self) -> bool:
        if not self.focus_chrome() or not self._is_chrome_foreground():
            return False
        pyautogui.hotkey("ctrl", "r")
        self.logger.info("Refreshed BEN-owned Chrome tab")
        return True

    def active_url(self) -> str:
        return self._active_chrome_url()

    def close_current_tab(self) -> bool:
        if not self.focus_chrome() or not self._is_chrome_foreground():
            return False
        pyautogui.hotkey("ctrl", "w")
        return True

    def find_on_page(self, text: str) -> bool:
        query = " ".join(str(text or "").strip().split())
        if not query or not self.focus_chrome() or not self._is_chrome_foreground():
            return False
        time.sleep(1.5)
        pyautogui.hotkey("ctrl", "f")
        pyperclip.copy(query)
        pyautogui.hotkey("ctrl", "v")
        pyautogui.press("enter")
        pyautogui.press("esc")
        self.logger.info("Searched active BookMyShow page for movie: %s", query)
        return True

    def get_bookmyshow_movies(self) -> list[dict[str, Any]] | None:
        """Read official movie links through Chrome's UI Automation tree.

        This is intentionally observational: it does not click provider
        controls and returns ``None`` when Chrome does not expose a reliable
        accessibility tree.
        """
        active_url = self._active_chrome_url()
        if not re.match(r"^https://in\.bookmyshow\.com/", active_url, re.I):
            return None

        root = self._bookmyshow_uia_root()
        if root is None:
            return None
        try:
            for attempt in range(4):
                records: list[dict[str, Any]] = []
                seen: set[tuple[str, str]] = set()
                for control in root.descendants(control_type="Hyperlink"):
                    accessible_name = " ".join(str(control.window_text() or "").split())
                    try:
                        value = str(control.iface_value.CurrentValue or "")
                    except Exception:
                        value = ""
                    if not accessible_name or not re.match(
                        r"^https://in\.bookmyshow\.com/movies/.+/ET[A-Z0-9]+",
                        value,
                        re.I,
                    ):
                        continue
                    image_titles = [
                        " ".join(str(item.window_text() or "").split())
                        for item in control.descendants(control_type="Image")
                        if str(item.window_text() or "").strip()
                    ]
                    title = image_titles[0] if image_titles else self._clean_bookmyshow_card_name(accessible_name)
                    key = (title.casefold(), value)
                    if not title or key in seen:
                        continue
                    seen.add(key)
                    records.append(
                        {
                            "title": title,
                            "url": value,
                            # A visible movie card is not proof of live shows.
                            "upcoming": False,
                            "bookable": False,
                        }
                    )
                if records:
                    self.logger.info("Read %d visible BookMyShow movie cards via accessibility", len(records))
                    return records
                if attempt < 3:
                    time.sleep(0.5)
            return None
        except Exception as exc:
            self.logger.info("BookMyShow accessibility inspection unavailable: %s", exc)
            return None

    def invoke_bookmyshow_movie_card(self, title: str) -> bool:
        """UIA fallback used only when a matched card exposes no href."""
        root = self._bookmyshow_uia_root()
        if root is None:
            return False
        wanted = self._normalized_title(title)
        before = self.active_url()
        try:
            candidates = []
            for control_type in ("Hyperlink", "Button", "ListItem"):
                for control in root.descendants(control_type=control_type):
                    if self._normalized_title(self._uia_text(control)) == wanted:
                        candidates.append(control)
            if len(candidates) != 1:
                return False
            candidates[0].invoke()
            deadline = time.monotonic() + 8.0
            while time.monotonic() < deadline:
                current = self.active_url()
                if current and current != before:
                    return True
                time.sleep(0.2)
        except Exception as exc:
            self.logger.info("Could not invoke exact BookMyShow movie card: %s", exc)
        return False

    def open_bookmyshow_language_selector(self) -> bool:
        root = self._bookmyshow_uia_root()
        if root is None:
            return False
        try:
            for control in root.descendants(control_type="Button"):
                if self._uia_text(control).casefold() == "book tickets":
                    control.invoke()
                    deadline = time.monotonic() + 8.0
                    while time.monotonic() < deadline:
                        if self.get_bookmyshow_language_formats():
                            return True
                        time.sleep(0.2)
                    return False
        except Exception as exc:
            self.logger.info("Could not open BookMyShow language selector: %s", exc)
        return False

    def inspect_bookmyshow_movie_page(self) -> dict[str, Any] | None:
        """Read the current movie heading and prioritize a bookable CTA."""
        root = self._bookmyshow_uia_root()
        if root is None:
            return None
        try:
            texts = [self._uia_text(item) for item in root.descendants(control_type="Text")]
            headings = [value for value in texts if value and len(value) <= 140]
            buttons = [self._uia_text(item) for item in root.descendants(control_type="Button")]
            normalized_buttons = [(value, value.casefold().replace("’", "'")) for value in buttons]
            priorities = ("book tickets", "i'm interested", "coming soon", "notify me")
            cta = next(
                (value for wanted in priorities for value, normalized in normalized_buttons if normalized == wanted),
                "",
            )
            active = self.active_url()
            path_title = ""
            match = re.match(r"^https://in\.bookmyshow\.com/movies/(?:[^/]+/)?([^/]+)/ET", active, re.I)
            if match:
                path_title = match.group(1).replace("-", " ").title()
            heading = next(
                (value for value in headings if path_title and self._normalized_title(value) == self._normalized_title(path_title)),
                path_title,
            )
            return {"heading": heading, "cta": cta, "cta_target": None, "available_dates": []}
        except Exception as exc:
            self.logger.info("Could not inspect BookMyShow movie page: %s", exc)
            return None

    def open_bookmyshow_show(self, option: dict[str, Any]) -> bool:
        """Invoke only a verified showtime control selected by accessible identity."""
        root = self._bookmyshow_uia_root()
        if root is None:
            return False
        wanted_time = str(option.get("time") or "").casefold().strip()
        wanted_id = str(option.get("accessibility_identifier") or "").strip()
        try:
            candidates = []
            for button in root.descendants(control_type="Button"):
                label = self._uia_text(button)
                auto_id = str(getattr(button.element_info, "automation_id", "") or "")
                if (wanted_id and auto_id == wanted_id) or (wanted_time and label.casefold().startswith(wanted_time)):
                    candidates.append(button)
            if len(candidates) != 1:
                return False
            candidates[0].invoke()
            return self._wait_for_bookmyshow_tree_change(("select seats", "seat layout", "how many seats"), timeout=8.0)
        except Exception as exc:
            self.logger.info("Could not open exact BookMyShow show: %s", exc)
            return False

    def get_bookmyshow_seats(self) -> list[dict[str, Any]] | None:
        root = self._bookmyshow_uia_root()
        if root is None:
            return None
        try:
            seats = []
            for control in root.descendants(control_type="Button"):
                label = self._uia_text(control)
                match = re.fullmatch(r"(?:seat\s+)?([A-Za-z]+)[ -]?(\d+)(?:,?\s*(available|selected|unavailable))?(?:,?\s*₹?([\d.]+))?", label, re.I)
                if not match:
                    continue
                state = (match.group(3) or "").casefold()
                seats.append({
                    "seat_id": f"{match.group(1).upper()}{match.group(2)}",
                    "row": match.group(1).upper(), "number": match.group(2),
                    "price": match.group(4), "available": state == "available",
                    "selected": state == "selected",
                    "accessibility_identifier": str(getattr(control.element_info, "automation_id", "") or ""),
                })
            return seats
        except Exception as exc:
            self.logger.info("Could not read BookMyShow seat map: %s", exc)
            return None

    def select_bookmyshow_seats(self, seat_ids: list[str]) -> bool:
        requested = {str(item).casefold() for item in seat_ids}
        root = self._bookmyshow_uia_root()
        if root is None or not requested:
            return False
        try:
            controls = {}
            for control in root.descendants(control_type="Button"):
                label = self._uia_text(control)
                match = re.match(r"(?:seat\s+)?([A-Za-z]+)[ -]?(\d+)", label, re.I)
                if match:
                    controls[f"{match.group(1)}{match.group(2)}".casefold()] = control
            if requested - controls.keys():
                return False
            for seat_id in sorted(requested):
                controls[seat_id].invoke()
            return True
        except Exception as exc:
            self.logger.info("Could not select exact BookMyShow seats: %s", exc)
            return False

    def proceed_bookmyshow_review(self) -> dict[str, Any] | None:
        root = self._bookmyshow_uia_root()
        if root is None:
            return None
        stop_terms = ("sign in", "phone number", "email", "otp", "captcha", "pay", "card", "upi", "wallet", "net banking")
        try:
            buttons = root.descendants(control_type="Button")
            candidates = [item for item in buttons if self._uia_text(item).casefold() in {"proceed", "continue", "review booking"}]
            if len(candidates) != 1:
                return None
            candidates[0].invoke()
            self._wait_for_bookmyshow_tree_change(stop_terms, timeout=8.0)
            root = self._bookmyshow_uia_root()
            text = " ".join(self._uia_text(item).casefold() for item in root.descendants() if self._uia_text(item)) if root else ""
            boundary = next((term for term in stop_terms if term in text), "review")
            return {"boundary": boundary, "url": self.active_url()}
        except Exception as exc:
            self.logger.info("Could not proceed to BookMyShow review: %s", exc)
            return None

    def _wait_for_bookmyshow_tree_change(self, terms: tuple[str, ...], timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            root = self._bookmyshow_uia_root()
            if root is not None:
                values = (self._uia_text(item).casefold() for item in root.descendants())
                if any(term in value for value in values for term in terms):
                    return True
            time.sleep(0.2)
        return False

    @staticmethod
    def _normalized_title(value: str) -> str:
        text = str(value or "").casefold().replace("spiderman", "spider man")
        return " ".join(re.sub(r"[^a-z0-9]+", " ", text).split())

    def get_bookmyshow_language_formats(self) -> list[dict[str, str]] | None:
        root = self._bookmyshow_uia_root()
        if root is None:
            return None
        try:
            if not any(
                self._uia_text(item).casefold() == "select language and format"
                for item in root.descendants(control_type="Text")
            ):
                return []
            options: list[dict[str, str]] = []
            for item in root.descendants(control_type="ListItem"):
                label = self._uia_text(item)
                match = re.fullmatch(
                    r"([A-Za-z][A-Za-z ]*?)(2D|3D|4DX|IMAX(?: 2D| 3D)?|MX4D 3D|ICE 3D|EPIQ)",
                    label,
                    re.I,
                )
                if not match or not item.descendants(control_type="Button"):
                    continue
                options.append(
                    {
                        "language": match.group(1).strip().title(),
                        "format": match.group(2).strip().upper(),
                        "label": f"{match.group(1).strip().title()} - {match.group(2).strip().upper()}",
                    }
                )
            return options
        except Exception as exc:
            self.logger.info("Could not read BookMyShow language choices: %s", exc)
            return None

    def select_bookmyshow_language_format(self, language: str, movie_format: str = "") -> bool:
        root = self._bookmyshow_uia_root()
        if root is None:
            return False
        wanted_language = str(language or "").casefold().strip()
        wanted_format = str(movie_format or "").casefold().strip()
        try:
            for item in root.descendants(control_type="ListItem"):
                label = self._uia_text(item).casefold()
                if wanted_language not in label or (wanted_format and wanted_format not in label):
                    continue
                buttons = item.descendants(control_type="Button")
                if not buttons:
                    continue
                buttons[0].invoke()
                deadline = time.monotonic() + 8.0
                current = ""
                valid = False
                while time.monotonic() < deadline:
                    current = self.active_url()
                    valid = bool(re.match(r"^https://in\.bookmyshow\.com/movies/.+/buytickets/ET", current, re.I))
                    if valid:
                        break
                    time.sleep(0.2)
                self.logger.info(
                    "BookMyShow language selected: %s %s verified=%s",
                    language,
                    movie_format,
                    valid,
                )
                return valid
        except Exception as exc:
            self.logger.info("Could not select BookMyShow language: %s", exc)
        return False

    def get_bookmyshow_showtimes(self) -> list[dict[str, str]] | None:
        root = self._bookmyshow_uia_root()
        if root is None:
            return None
        try:
            records: list[dict[str, str]] = []
            for item in root.descendants(control_type="DataItem"):
                label = self._uia_text(item)
                buttons = item.descendants(control_type="Button")
                if not label or not buttons:
                    continue
                first_show = self._uia_text(buttons[0])
                theatre = label.split(first_show, 1)[0].strip() if first_show and first_show in label else label
                for button in buttons:
                    show = self._uia_text(button)
                    match = re.match(r"(\d{1,2}:\d{2}\s*[AP]M)(?:,\s*(.*))?$", show, re.I)
                    if not match:
                        continue
                    records.append({
                        "theatre": theatre,
                        "time": match.group(1).upper(),
                        "screen": (match.group(2) or "").strip(),
                        "label": f"{match.group(1).upper()} at {theatre}",
                        "accessibility_identifier": str(getattr(button.element_info, "automation_id", "") or ""),
                    })
            self.logger.info("Read %d live BookMyShow showtime choices via accessibility", len(records))
            return records
        except Exception as exc:
            self.logger.info("Could not read BookMyShow showtimes: %s", exc)
            return None

    def get_bookmyshow_dates(self) -> list[date] | None:
        root = self._bookmyshow_uia_root()
        if root is None:
            return None
        values: list[date] = []
        today = date.today()
        try:
            for item in root.descendants(control_type="Button"):
                label = self._uia_text(item)
                parsed = None
                iso = re.search(r"\b(20\d{2})[-/](\d{2})[-/](\d{2})\b", label)
                named = re.search(r"\b(\d{1,2})\s+(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\b", label, re.I)
                try:
                    if iso:
                        parsed = date(int(iso.group(1)), int(iso.group(2)), int(iso.group(3)))
                    elif named:
                        parsed = datetime.strptime(f"{named.group(1)} {named.group(2)} {today.year}", "%d %b %Y").date()
                        if parsed < today:
                            parsed = parsed.replace(year=today.year + 1)
                except ValueError:
                    parsed = None
                if parsed and parsed not in values:
                    values.append(parsed)
            return values
        except Exception as exc:
            self.logger.info("Could not read BookMyShow dates: %s", exc)
            return None

    def select_bookmyshow_date(self, value: date) -> bool:
        root = self._bookmyshow_uia_root()
        if root is None:
            return False
        tokens = {value.isoformat(), value.strftime("%d %b").casefold(), value.strftime("%d %B").casefold()}
        try:
            candidates = [
                item for item in root.descendants(control_type="Button")
                if any(token in self._uia_text(item).casefold() for token in tokens)
            ]
            if len(candidates) != 1:
                return False
            candidates[0].invoke()
            return True
        except Exception as exc:
            self.logger.info("Could not select BookMyShow date: %s", exc)
            return False

    def _bookmyshow_uia_root(self):
        if not re.match(r"^https://in\.bookmyshow\.com/", self.active_url(), re.I):
            return None
        foreground = self._foreground_info()
        handle = (
            foreground.handle
            if foreground and foreground.process_name.casefold() == "chrome.exe"
            else 0
        )
        if not handle:
            return None
        try:
            from pywinauto import Desktop

            return Desktop(backend="uia").window(handle=handle)
        except Exception:
            return None

    @staticmethod
    def _uia_text(control) -> str:
        return " ".join(str(control.window_text() or "").split())

    @staticmethod
    def _clean_bookmyshow_card_name(accessible_name: str) -> str:
        words = " ".join(str(accessible_name or "").split()).split()
        for length in range(1, len(words) // 2 + 1):
            if [item.casefold() for item in words[:length]] == [
                item.casefold() for item in words[length:length * 2]
            ]:
                return " ".join(words[:length])
        return " ".join(words)

    def open_youtube_result(self, index: int = 1) -> bool:
        if not self.focus_chrome() or not self._is_chrome_foreground():
            return False
        count = max(1, int(index))
        time.sleep(2.5)
        pyautogui.press("home")
        pyautogui.press("tab", presses=5 + count, interval=0.08)
        pyautogui.press("enter")
        time.sleep(1.5)
        pyautogui.hotkey("ctrl", "l")
        pyautogui.hotkey("ctrl", "c")
        time.sleep(0.1)
        active_url = str(pyperclip.paste() or "")
        pyautogui.press("esc")
        opened = bool(
            re.match(r"^https?://(?:www\.)?youtube\.com/(?:watch|shorts)", active_url, re.I)
            or re.match(r"^https?://youtu\.be/", active_url, re.I)
        )
        self.logger.info(
            "YouTube keyboard result open index=%d verified=%s url=%s",
            count,
            opened,
            active_url if opened else "<not a video>",
        )
        return opened

    def focus_url(self, url: str) -> bool:
        expected = str(url or "").strip()
        if not expected:
            return self.focus_chrome()
        parsed = urllib.parse.urlparse(expected)
        path_token = next(
            (part for part in reversed(parsed.path.split("/")) if len(part) >= 4),
            "",
        )
        query_values = urllib.parse.parse_qs(parsed.query)
        content_token = next(
            (
                str(value[0])
                for key in ("q", "search_query")
                if (value := query_values.get(key)) and len(str(value[0])) >= 4
            ),
            "",
        )
        queries = [expected]
        if path_token:
            queries.append(urllib.parse.unquote(path_token))
        if content_token:
            queries.append(content_token)
        if parsed.hostname:
            queries.append(parsed.hostname)

        focused = False
        for info in self._chrome_window_infos():
            self._activate_chrome_window(info)
            if not self._is_chrome_foreground():
                continue
            # Exit a page/video full-screen surface so Chrome shortcuts reach
            # the browser chrome instead of returning stale clipboard data.
            pyautogui.press("esc")
            time.sleep(0.2)
            for query in dict.fromkeys(item for item in queries if item):
                pyautogui.hotkey("ctrl", "shift", "a")
                time.sleep(0.2)
                pyperclip.copy(query)
                pyautogui.hotkey("ctrl", "v")
                time.sleep(0.15)
                pyautogui.press("enter")
                time.sleep(0.55)
                active = self._active_chrome_url()
                focused = self._urls_equivalent(active, expected)
                if focused:
                    break
            if focused:
                break
        self.logger.info("Focused BEN-owned URL verified=%s url=%s", focused, expected)
        return focused

    def open_url(self, url: str) -> bool:
        clean_url = " ".join(str(url or "").strip().split())
        if not clean_url:
            return self.open_chrome()
        if not self.open_chrome() or not self.focus_chrome() or not self._is_chrome_foreground():
            self.logger.info("Chrome URL open aborted because Chrome could not be focused")
            return False
        pyautogui.press("esc")
        time.sleep(0.6)
        pyautogui.hotkey("ctrl", "l")
        self.logger.info("Chrome shortcut used: ctrl+l")
        time.sleep(0.1)
        pyperclip.copy(clean_url)
        pyautogui.hotkey("ctrl", "v")
        self.logger.info("Chrome URL: %s", clean_url)
        pyautogui.press("enter")
        self.logger.info("Chrome shortcut used: enter")
        time.sleep(0.8)
        active = self._active_chrome_url()
        opened = self._urls_equivalent(active, clean_url)
        self.logger.info("Chrome URL open verified=%s active_url=%s", opened, active)
        return opened

    @staticmethod
    def _urls_equivalent(actual: str, expected: str) -> bool:
        actual_value = str(actual or "").rstrip("/")
        expected_value = str(expected or "").rstrip("/")
        if actual_value == expected_value:
            return True
        actual_parts = urllib.parse.urlparse(actual_value)
        expected_parts = urllib.parse.urlparse(expected_value)
        if actual_parts.hostname != expected_parts.hostname:
            return False
        actual_event = re.search(r"/(ET[A-Z0-9]+)(?:/|$)", actual_parts.path, re.I)
        expected_event = re.search(r"/(ET[A-Z0-9]+)(?:/|$)", expected_parts.path, re.I)
        return bool(
            actual_event
            and expected_event
            and actual_event.group(1).casefold() == expected_event.group(1).casefold()
        )

    def open_research_tab(self, query: str) -> bool:
        clean_query = " ".join(str(query or "").strip().split())
        if not clean_query:
            return False
        url = "https://www.google.com/search?" + urllib.parse.urlencode({"q": clean_query})
        if not self.open_chrome() or not self.focus_chrome() or not self._is_chrome_foreground():
            return False
        if not self._research_tab_open:
            pyautogui.hotkey("ctrl", "t")
            self._research_tab_open = True
        elif self._research_query:
            pyautogui.hotkey("ctrl", "shift", "a")
            time.sleep(0.2)
            pyperclip.copy(self._research_query)
            pyautogui.hotkey("ctrl", "v")
            pyautogui.press("enter")
            time.sleep(0.4)
        self._research_query = clean_query
        pyautogui.hotkey("ctrl", "l")
        pyperclip.copy(url)
        pyautogui.hotkey("ctrl", "v")
        pyautogui.press("enter")
        self.logger.info("BEN research tab query: %s", clean_query)
        return True

    def close_chrome(self) -> bool:
        window = self._first_chrome_window()
        if window is None:
            return False
        try:
            if window.isMinimized:
                window.restore()
            window.activate()
            time.sleep(0.3)
            window.close()
            self.logger.info("Chrome window closed")
            return True
        except Exception as exc:
            self.logger.info("Could not close Chrome: %s", exc)
            return False

    def open_whatsapp(self) -> bool:
        self.logger.info("WhatsApp Web launch is disabled; use WhatsApp Desktop")
        return False

    def close_whatsapp(self) -> bool:
        if not self.focus_chrome() or not self._is_chrome_foreground():
            self.logger.info("WhatsApp close aborted because Chrome could not be focused")
            return False
        time.sleep(0.2)
        pyautogui.hotkey("ctrl", "l")
        time.sleep(0.1)
        pyautogui.hotkey("ctrl", "c")
        time.sleep(0.1)
        active_url = ""
        try:
            active_url = str(pyperclip.paste() or "")
        except Exception:
            active_url = ""
        if "web.whatsapp.com" not in active_url.lower():
            self.logger.info("Active Chrome tab is not WhatsApp Web: %s", active_url)
            return False
        pyautogui.hotkey("ctrl", "w")
        self.logger.info("Closed active WhatsApp Web tab")
        return True

    def message_self(self, message: str) -> bool:
        clean_message = self._normalize_outgoing_whatsapp_message(message)
        if not clean_message:
            return False
        configured_contact = (
            os.environ.get("BEN_WHATSAPP_SELF_CONTACT")
            or os.environ.get("BEN_WHATSAPP_SELF_PHONE")
            or DEFAULT_WHATSAPP_SELF_CONTACT
        )
        contact = " ".join(configured_contact.strip().split())
        if not contact:
            self.logger.info("BEN_WHATSAPP_SELF_CONTACT is empty")
            return False
        if not self._ensure_whatsapp_open():
            return False
        if not self._wait_for_whatsapp_ready(timeout_seconds=18.0):
            self.logger.info("WhatsApp Web did not become ready for messaging")
            return False
        self.focus_chrome()
        if not self._search_whatsapp_contact(contact):
            return False
        if not self._click_whatsapp_top_contact():
            return False
        self._click_chrome_message_area()
        time.sleep(0.2)
        pyautogui.hotkey("ctrl", "a")
        time.sleep(0.1)
        pyautogui.press("backspace")
        time.sleep(0.1)
        pyperclip.copy(clean_message)
        pyautogui.hotkey("ctrl", "v")
        time.sleep(0.6)
        pyautogui.press("enter")
        time.sleep(0.5)
        self._click_whatsapp_send_button()
        self.logger.info("Sent WhatsApp self message: %s", clean_message)
        return True

    def maximize(self) -> bool:
        if not self.open_chrome():
            return False
        window = self._first_chrome_window()
        if window is None:
            return False
        try:
            window.maximize()
            self.logger.info("Chrome window maximized")
            return True
        except Exception as exc:
            self.logger.info("Could not maximize Chrome: %s", exc)
            return False

    def minimize(self) -> bool:
        if not self.open_chrome():
            return False
        window = self._first_chrome_window()
        if window is None:
            return False
        try:
            window.minimize()
            self.logger.info("Chrome window minimized")
            return True
        except Exception as exc:
            self.logger.info("Could not minimize Chrome: %s", exc)
            return False

    def focus_chrome(self) -> bool:
        info = self._first_chrome_window_info()
        if info is None:
            window = self._first_chrome_window_by_title()
            if window is None:
                self.logger.info("Chrome window found: no")
                return False
            try:
                if window.isMinimized:
                    window.restore()
                window.activate()
                time.sleep(0.4)
                self.logger.info("Chrome focused successfully")
                return True
            except Exception as exc:
                self.logger.info("Could not focus Chrome fallback window: %s", exc)
                return False
        try:
            for window in gw.getAllWindows():
                if int(getattr(window, "_hWnd", 0) or 0) != info.handle:
                    continue
                if window.isMinimized:
                    window.restore()
                window.activate()
                time.sleep(0.4)
                break
        except Exception as exc:
            self.logger.info("pygetwindow Chrome focus failed: %s", exc)

        if not self._is_chrome_foreground():
            self._force_foreground(info.handle)
        if self._is_chrome_foreground():
            self.logger.info("Chrome focused successfully")
            return True
        self.logger.info("Could not focus Chrome")
        return False

    def _first_chrome_window(self):
        info = self._first_chrome_window_info()
        if info is not None:
            for window in gw.getAllWindows():
                if int(getattr(window, "_hWnd", 0) or 0) == info.handle:
                    return window
        return self._first_chrome_window_by_title()

    def _first_chrome_window_info(self) -> Optional[ChromeWindowInfo]:
        foreground = self._foreground_info()
        if foreground and foreground.process_name.casefold() == "chrome.exe":
            return foreground
        matches = self._chrome_window_infos()
        return matches[0] if matches else None

    def _chrome_window_infos(self) -> list[ChromeWindowInfo]:
        if not hasattr(ctypes, "windll"):
            return []
        matches: list[ChromeWindowInfo] = []

        def callback(hwnd: int, _lparam: int) -> bool:
            if not ctypes.windll.user32.IsWindowVisible(hwnd):
                return True
            info = self._window_info(hwnd)
            if info and info.process_name.lower() == "chrome.exe":
                matches.append(info)
            return True

        enum_proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)(callback)
        ctypes.windll.user32.EnumWindows(enum_proc, 0)
        return matches

    def _activate_chrome_window(self, info: ChromeWindowInfo) -> None:
        try:
            for window in gw.getAllWindows():
                if int(getattr(window, "_hWnd", 0) or 0) != info.handle:
                    continue
                if window.isMinimized:
                    window.restore()
                window.activate()
                time.sleep(0.35)
                return
        except Exception as exc:
            self.logger.info("pygetwindow Chrome activation failed: %s", exc)
        self._force_foreground(info.handle)

    def _first_chrome_window_by_title(self):
        windows = [
            window
            for window in gw.getAllWindows()
            if "chrome" in (window.title or "").lower()
        ]
        return windows[0] if windows else None

    def _wait_for_whatsapp_ready(self, timeout_seconds: float) -> bool:
        deadline = time.monotonic() + timeout_seconds
        while time.monotonic() < deadline:
            if not self.focus_chrome():
                time.sleep(0.5)
                continue
            active_url = self._active_chrome_url()
            if "web.whatsapp.com/send" in active_url.lower() or "web.whatsapp.com/" in active_url.lower():
                pyautogui.press("escape")
                time.sleep(5.0)
                return True
            time.sleep(0.7)
        return False

    def _ensure_whatsapp_open(self) -> bool:
        if not self.open_chrome() or not self.focus_chrome() or not self._is_chrome_foreground():
            return False
        if self._is_active_whatsapp_tab():
            pyautogui.press("escape")
            self.logger.info("WhatsApp Web already open; using current tab")
            return True
        if self._switch_to_existing_whatsapp_tab():
            self.logger.info("Switched to existing WhatsApp Web tab")
            return True
        return self.open_whatsapp()

    def _is_active_whatsapp_tab(self) -> bool:
        return "web.whatsapp.com" in self._active_chrome_url().lower()

    def _active_chrome_url(self) -> str:
        if not self._is_chrome_foreground():
            return ""
        try:
            pyperclip.copy("")
        except Exception:
            pass
        pyautogui.hotkey("ctrl", "l")
        time.sleep(0.1)
        pyautogui.hotkey("ctrl", "c")
        time.sleep(0.1)
        try:
            return str(pyperclip.paste() or "").strip()
        except Exception:
            return ""

    def _switch_to_existing_whatsapp_tab(self) -> bool:
        pyautogui.hotkey("ctrl", "shift", "a")
        time.sleep(0.2)
        pyperclip.copy("whatsapp")
        pyautogui.hotkey("ctrl", "v")
        time.sleep(0.2)
        pyautogui.press("enter")
        time.sleep(0.6)
        if self._is_active_whatsapp_tab():
            pyautogui.press("escape")
            return True
        pyautogui.press("escape")
        return False

    def _search_whatsapp_contact(self, contact: str) -> bool:
        clean_contact = " ".join(str(contact or "").strip().split())
        if not clean_contact:
            return False
        window = self._first_chrome_window()
        if window is None:
            return False
        try:
            left = int(getattr(window, "left", 0) or 0)
            top = int(getattr(window, "top", 0) or 0)
            width = int(getattr(window, "width", 0) or 0)
            height = int(getattr(window, "height", 0) or 0)
            if width <= 0 or height <= 0:
                return False
            pyautogui.click(left + min(230, max(120, width // 5)), top + 150)
            time.sleep(0.2)
            pyautogui.hotkey("ctrl", "a")
            time.sleep(0.1)
            pyperclip.copy(clean_contact)
            pyautogui.hotkey("ctrl", "v")
            self.logger.info("WhatsApp contact search: %s", clean_contact)
            time.sleep(1.0)
            return True
        except Exception as exc:
            self.logger.info("Could not search WhatsApp contact: %s", exc)
            return False

    def _click_whatsapp_top_contact(self) -> bool:
        window = self._first_chrome_window()
        if window is None:
            return False
        try:
            left = int(getattr(window, "left", 0) or 0)
            top = int(getattr(window, "top", 0) or 0)
            width = int(getattr(window, "width", 0) or 0)
            height = int(getattr(window, "height", 0) or 0)
            if width <= 0 or height <= 0:
                return False
            pyautogui.click(left + min(230, max(120, width // 5)), top + 235)
            self.logger.info("Clicked top WhatsApp contact search result")
            time.sleep(1.0)
            return True
        except Exception as exc:
            self.logger.info("Could not click WhatsApp top contact: %s", exc)
            return False

    def _click_chrome_message_area(self) -> None:
        window = self._first_chrome_window()
        if window is None:
            pyautogui.press("tab")
            return
        try:
            left = int(getattr(window, "left", 0) or 0)
            top = int(getattr(window, "top", 0) or 0)
            width = int(getattr(window, "width", 0) or 0)
            height = int(getattr(window, "height", 0) or 0)
            if width > 0 and height > 0:
                pyautogui.click(left + width // 2, top + height - 64)
                return
        except Exception as exc:
            self.logger.info("Could not click WhatsApp message area: %s", exc)
        pyautogui.press("tab")

    def _click_whatsapp_send_button(self) -> None:
        window = self._first_chrome_window()
        if window is None:
            pyautogui.press("enter")
            return
        try:
            left = int(getattr(window, "left", 0) or 0)
            top = int(getattr(window, "top", 0) or 0)
            width = int(getattr(window, "width", 0) or 0)
            height = int(getattr(window, "height", 0) or 0)
            if width > 0 and height > 0:
                detected = self._find_whatsapp_send_button(left, top, width, height)
                if detected is not None:
                    pyautogui.click(*detected)
                    time.sleep(0.2)
                    return
                pyautogui.click(left + width - 38, top + height - 64)
                time.sleep(0.2)
                return
        except Exception as exc:
            self.logger.info("Could not click WhatsApp send button: %s", exc)
        pyautogui.press("enter")

    def _find_whatsapp_send_button(self, left: int, top: int, width: int, height: int) -> tuple[int, int] | None:
        region_width = min(180, width)
        region_height = min(130, height)
        region_left = left + width - region_width
        region_top = top + height - region_height
        try:
            image = pyautogui.screenshot(region=(region_left, region_top, region_width, region_height)).convert("RGB")
        except Exception as exc:
            self.logger.info("Could not screenshot WhatsApp send area: %s", exc)
            return None
        pixels = image.load()
        candidates: list[tuple[int, int]] = []
        for y in range(image.height):
            for x in range(image.width):
                r, g, b = pixels[x, y]
                if 10 <= r <= 70 and 130 <= g <= 230 and 80 <= b <= 170 and g > r * 2 and g > b:
                    candidates.append((x, y))
        if len(candidates) < 80:
            return None
        avg_x = sum(x for x, _ in candidates) // len(candidates)
        avg_y = sum(y for _, y in candidates) // len(candidates)
        return region_left + avg_x, region_top + avg_y

    @staticmethod
    def _normalize_outgoing_whatsapp_message(message: str) -> str:
        clean_message = " ".join(str(message or "").strip().split())
        if clean_message.lower() in {"hi", "hii", "hiii", "high", "hai", "hey"}:
            return "hi"
        return clean_message

    def _is_chrome_running(self) -> bool:
        for proc in psutil.process_iter(["name"]):
            try:
                if (proc.info.get("name") or "").lower() == "chrome.exe":
                    return True
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return False

    def _is_chrome_foreground(self) -> bool:
        info = self._foreground_info()
        return bool(info and info.process_name.lower() == "chrome.exe")

    def _foreground_info(self) -> Optional[ChromeWindowInfo]:
        if not hasattr(ctypes, "windll"):
            return None
        hwnd = int(ctypes.windll.user32.GetForegroundWindow())
        if not hwnd:
            return None
        return self._window_info(hwnd)

    def _window_info(self, hwnd: int) -> Optional[ChromeWindowInfo]:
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
        return ChromeWindowInfo(handle=hwnd, title=title, process_id=pid, process_name=process_name)

    def _window_title(self, hwnd: int) -> str:
        length = ctypes.windll.user32.GetWindowTextLengthW(hwnd)
        buffer = ctypes.create_unicode_buffer(length + 1)
        ctypes.windll.user32.GetWindowTextW(hwnd, buffer, length + 1)
        return buffer.value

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
            time.sleep(0.4)
        except Exception as exc:
            self.logger.info("Win32 Chrome foreground focus failed: %s", exc)
