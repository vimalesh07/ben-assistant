from __future__ import annotations

import time
import urllib.parse
import uuid
from datetime import date
from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class ManagedTab:
    tab_id: str
    owner_task_id: str
    purpose: str
    current_url: str
    page_title: str = ""
    creation_time: float = 0.0
    ben_owned: bool = True
    available: bool = True


class BrowserSessionManager:
    """Tracks only tabs BEN creates; user-owned tabs never enter this registry."""

    def __init__(self, chrome: Any, memory: Any | None = None) -> None:
        self.chrome = chrome
        self.memory = memory
        self._tabs: list[ManagedTab] = []
        self._load()

    def google_search(self, query: str, task_id: str) -> ManagedTab | None:
        url = "https://www.google.com/search?" + urllib.parse.urlencode({"q": query})
        return self.open_new_tab(url, "google_search", task_id)

    def open_new_tab(self, url: str, purpose: str, task_id: str) -> ManagedTab | None:
        if not self.chrome.open_new_tab(url):
            return None
        tab = ManagedTab(uuid.uuid4().hex, task_id, purpose, url, creation_time=time.time())
        self._tabs.insert(0, tab)
        self._save()
        return tab

    def open_background_tab(self, url: str, purpose: str, task_id: str) -> ManagedTab | None:
        method = getattr(self.chrome, "open_background_tab", None)
        if callable(method) and method(url):
            tab = ManagedTab(uuid.uuid4().hex, task_id, purpose, url, creation_time=time.time())
            self._tabs.insert(0, tab)
            self._save()
            return tab
        return self.open_new_tab(url, purpose, task_id)

    def open_result_in_new_tab(self, result: dict[str, Any], purpose: str, task_id: str) -> ManagedTab | None:
        return self.open_new_tab(str(result.get("url") or ""), purpose, task_id)

    def find_in_managed_tab(self, tab_id: str, text: str) -> bool:
        tab = self.find_managed_tab(tab_id)
        if tab is None or not self.focus_managed_tab(tab_id):
            return False
        method = getattr(self.chrome, "find_on_page", None)
        return bool(method(text)) if callable(method) else True

    def open_youtube_result_from_page(self, tab_id: str, index: int) -> bool:
        tab = self.find_managed_tab(tab_id)
        if tab is None or not self.focus_managed_tab(tab_id):
            return False
        method = getattr(self.chrome, "open_youtube_result", None)
        if not callable(method) or not method(index):
            return False
        return True

    def navigate_managed_tab(self, tab_id: str, url: str) -> bool:
        tab = self.find_managed_tab(tab_id)
        if tab is None or not tab.ben_owned:
            return False
        if not self.focus_managed_tab(tab_id):
            return False
        if not self.chrome.navigate_current_tab(url):
            return False
        tab.current_url = url
        tab.available = True
        self._save()
        return True

    def refresh_managed_tab(self, tab_id: str) -> bool:
        tab = self.find_managed_tab(tab_id)
        if tab is None or not tab.ben_owned or not self.focus_managed_tab(tab_id):
            return False
        method = getattr(self.chrome, "refresh_current_tab", None)
        return bool(method()) if callable(method) else self.navigate_managed_tab(tab_id, tab.current_url)

    def current_managed_url(self, tab_id: str) -> str:
        tab = self.find_managed_tab(tab_id)
        if tab is None or not self.focus_managed_tab(tab_id):
            return ""
        method = getattr(self.chrome, "active_url", None)
        if callable(method):
            current = str(method() or "")
            if current:
                tab.current_url = current
                self._save()
        return tab.current_url

    def get_bookmyshow_movies(self, tab_id: str) -> list[dict[str, Any]] | None:
        tab = self.find_managed_tab(tab_id)
        if tab is None or not self.focus_managed_tab(tab_id):
            return None
        method = getattr(self.chrome, "get_bookmyshow_movies", None)
        if not callable(method):
            return None
        records = method()
        if records is None:
            return None
        return [dict(item) for item in records or [] if isinstance(item, dict)]

    def inspect_bookmyshow_movie_page(self, tab_id: str) -> dict[str, Any] | None:
        if self.find_managed_tab(tab_id) is None or not self.focus_managed_tab(tab_id):
            return None
        method = getattr(self.chrome, "inspect_bookmyshow_movie_page", None)
        result = method() if callable(method) else None
        return dict(result) if isinstance(result, dict) else None

    def invoke_bookmyshow_movie_card(self, tab_id: str, title: str) -> bool:
        tab = self.find_managed_tab(tab_id)
        if tab is None or not self.focus_managed_tab(tab_id):
            return False
        method = getattr(self.chrome, "invoke_bookmyshow_movie_card", None)
        if not callable(method) or not method(title):
            return False
        current = str(getattr(self.chrome, "active_url", lambda: "")() or "")
        if current:
            tab.current_url = current
            self._save()
        return True

    def open_bookmyshow_show(self, tab_id: str, option: dict[str, Any]) -> bool:
        if self.find_managed_tab(tab_id) is None or not self.focus_managed_tab(tab_id):
            return False
        method = getattr(self.chrome, "open_bookmyshow_show", None)
        return bool(method(option)) if callable(method) else False

    def get_bookmyshow_seats(self, tab_id: str) -> list[dict[str, Any]] | None:
        if self.find_managed_tab(tab_id) is None or not self.focus_managed_tab(tab_id):
            return None
        method = getattr(self.chrome, "get_bookmyshow_seats", None)
        records = method() if callable(method) else None
        return [dict(item) for item in records or [] if isinstance(item, dict)] if records is not None else None

    def select_bookmyshow_seats(self, tab_id: str, seat_ids: list[str]) -> bool:
        if self.find_managed_tab(tab_id) is None or not self.focus_managed_tab(tab_id):
            return False
        method = getattr(self.chrome, "select_bookmyshow_seats", None)
        return bool(method(list(seat_ids))) if callable(method) else False

    def proceed_bookmyshow_review(self, tab_id: str) -> dict[str, Any] | None:
        if self.find_managed_tab(tab_id) is None or not self.focus_managed_tab(tab_id):
            return None
        method = getattr(self.chrome, "proceed_bookmyshow_review", None)
        result = method() if callable(method) else None
        return dict(result) if isinstance(result, dict) else None

    def open_bookmyshow_language_selector(self, tab_id: str) -> bool:
        tab = self.find_managed_tab(tab_id)
        if tab is None or not self.focus_managed_tab(tab_id):
            return False
        method = getattr(self.chrome, "open_bookmyshow_language_selector", None)
        if not callable(method) or not method():
            return False
        current = str(getattr(self.chrome, "active_url", lambda: "")() or "")
        if current:
            tab.current_url = current
            self._save()
        return True

    def get_bookmyshow_language_formats(self, tab_id: str) -> list[dict[str, str]] | None:
        if self.find_managed_tab(tab_id) is None or not self.focus_managed_tab(tab_id):
            return None
        method = getattr(self.chrome, "get_bookmyshow_language_formats", None)
        records = method() if callable(method) else None
        return [dict(item) for item in records or [] if isinstance(item, dict)] if records is not None else None

    def select_bookmyshow_language_format(self, tab_id: str, language: str, movie_format: str) -> bool:
        tab = self.find_managed_tab(tab_id)
        if tab is None or not self.focus_managed_tab(tab_id):
            return False
        method = getattr(self.chrome, "select_bookmyshow_language_format", None)
        if not callable(method) or not method(language, movie_format):
            return False
        current = str(getattr(self.chrome, "active_url", lambda: "")() or "")
        if current:
            tab.current_url = current
            self._save()
        return True

    def get_bookmyshow_showtimes(self, tab_id: str) -> list[dict[str, str]] | None:
        if self.find_managed_tab(tab_id) is None or not self.focus_managed_tab(tab_id):
            return None
        method = getattr(self.chrome, "get_bookmyshow_showtimes", None)
        records = method() if callable(method) else None
        return [dict(item) for item in records or [] if isinstance(item, dict)] if records is not None else None

    def get_bookmyshow_dates(self, tab_id: str) -> list[date] | None:
        if self.find_managed_tab(tab_id) is None or not self.focus_managed_tab(tab_id):
            return None
        method = getattr(self.chrome, "get_bookmyshow_dates", None)
        records = method() if callable(method) else None
        return list(records) if records is not None else None

    def select_bookmyshow_date(self, tab_id: str, value: date) -> bool:
        if self.find_managed_tab(tab_id) is None or not self.focus_managed_tab(tab_id):
            return False
        method = getattr(self.chrome, "select_bookmyshow_date", None)
        return bool(method(value)) if callable(method) else False

    def find_managed_tab(self, tab_id: str | None = None, *, purpose: str | None = None, task_id: str | None = None) -> ManagedTab | None:
        for tab in self._tabs:
            if tab_id and tab.tab_id != tab_id:
                continue
            if purpose and tab.purpose != purpose:
                continue
            if task_id and tab.owner_task_id != task_id:
                continue
            if tab.available:
                return tab
        return None

    def focus_managed_tab(self, tab_id: str) -> bool:
        tab = self.find_managed_tab(tab_id)
        if tab is None:
            return False
        # Booking pages change URL as the user advances. If the foreground tab
        # is already an official BookMyShow page, adopt it instead of opening
        # Chrome tab search, reloading, or navigating back to the catalogue.
        if tab.purpose == "movie_booking_search":
            active = str(getattr(self.chrome, "active_url", lambda: "")() or "").strip()
            parsed = urllib.parse.urlparse(active)
            if parsed.scheme.casefold() == "https" and (parsed.hostname or "").casefold() in {
                "bookmyshow.com", "www.bookmyshow.com", "in.bookmyshow.com"
            }:
                tab.current_url = active
                tab.available = True
                self._save()
                return True
        method = getattr(self.chrome, "focus_url", None)
        return bool(method(tab.current_url) if callable(method) else self.chrome.focus_chrome())

    def close_managed_tab(self, tab_id: str) -> bool:
        tab = self.find_managed_tab(tab_id)
        if tab is None or not tab.ben_owned:
            return False
        if not self.focus_managed_tab(tab_id) or not self.chrome.close_current_tab():
            return False
        tab.available = False
        self._save()
        return True

    def invalidate_managed_tab(self, tab_id: str) -> bool:
        """Forget an owned tab that can no longer be focused or verified."""
        tab = next((item for item in self._tabs if item.tab_id == tab_id and item.ben_owned), None)
        if tab is None:
            return False
        tab.available = False
        self._save()
        return True

    def recover_closed_tab(self, tab_id: str) -> ManagedTab | None:
        tab = next((item for item in self._tabs if item.tab_id == tab_id and item.ben_owned), None)
        if tab is None:
            return None
        recovered = self.open_new_tab(tab.current_url, tab.purpose, tab.owner_task_id)
        tab.available = False
        self._save()
        return recovered

    def list_tabs(self) -> list[ManagedTab]:
        return [tab for tab in self._tabs if tab.available and tab.ben_owned]

    def _save(self) -> None:
        if self.memory is not None:
            self.memory.remember("managed_browser_tabs", [asdict(tab) for tab in self._tabs[-50:]])

    def _load(self) -> None:
        if self.memory is None:
            return
        for payload in self.memory.recall("managed_browser_tabs", []) or []:
            try:
                self._tabs.append(ManagedTab(**payload))
            except (TypeError, ValueError):
                continue
