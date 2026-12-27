from __future__ import annotations

import urllib.parse
import urllib.request
import json
import os
import re
from typing import Any


class YouTubeDataApiProvider:
    def __init__(self, api_key: str | None = None, opener=None) -> None:
        self.api_key = api_key or os.getenv("BEN_YOUTUBE_API_KEY", "")
        self.opener = opener or urllib.request.urlopen

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def search(self, query: str, limit: int = 5) -> list[dict[str, str]]:
        if not self.available:
            return []
        url = "https://www.googleapis.com/youtube/v3/search?" + urllib.parse.urlencode(
            {"part": "snippet", "type": "video,channel,playlist", "maxResults": limit, "q": query, "key": self.api_key}
        )
        with self.opener(url, timeout=5) as response:
            payload = json.loads(response.read().decode("utf-8"))
        results = []
        for item in payload.get("items", []):
            identifier = item.get("id", {})
            if identifier.get("videoId"):
                target = "https://www.youtube.com/watch?" + urllib.parse.urlencode({"v": identifier["videoId"]})
            elif identifier.get("channelId"):
                target = f"https://www.youtube.com/channel/{identifier['channelId']}"
            else:
                target = "https://www.youtube.com/playlist?" + urllib.parse.urlencode({"list": identifier.get("playlistId", "")})
            results.append({"title": item.get("snippet", {}).get("title", ""), "url": target, "kind": identifier.get("kind", "")})
        return results


class YouTubeWebSearchProvider:
    """Resolve public YouTube search results without an API key."""

    def __init__(self, opener=None) -> None:
        self.opener = opener or urllib.request.urlopen

    def search(self, query: str, limit: int = 5) -> list[dict[str, str]]:
        url = "https://www.youtube.com/results?" + urllib.parse.urlencode({"search_query": query})
        request = urllib.request.Request(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126 Safari/537.36",
                "Accept-Language": "en-US,en;q=0.9",
            },
        )
        with self.opener(request, timeout=6) as response:
            html = response.read().decode("utf-8", errors="ignore")
        video_ids = re.findall(r'"videoRenderer":\{"videoId":"([A-Za-z0-9_-]{11})"', html)
        results: list[dict[str, str]] = []
        seen: set[str] = set()
        for video_id in video_ids:
            if video_id in seen:
                continue
            seen.add(video_id)
            results.append(
                {
                    "title": "",
                    "url": "https://www.youtube.com/watch?" + urllib.parse.urlencode({"v": video_id}),
                    "kind": "youtube#video",
                }
            )
            if len(results) >= max(1, int(limit)):
                break
        return results


class YouTubeController:
    def __init__(self, browser, tasks, logger=None, provider=None, web_provider=None) -> None:
        self.browser = browser
        self.tasks = tasks
        self.logger = logger
        self.provider = provider or YouTubeDataApiProvider()
        self.web_provider = web_provider or YouTubeWebSearchProvider()
        self.active_context = None

    def open(self, request: str = "open YouTube") -> bool:
        context = self.tasks.create("youtube", request, normalized_intent="youtube.open")
        tab = self.browser.open_new_tab("https://www.youtube.com/", "youtube", context.task_id)
        if tab is None:
            return False
        context.managed_browser_tabs.append(tab.tab_id)
        self.tasks.update(context)
        self.active_context = context
        return True

    def search(self, query: str, *, play: bool = False) -> bool:
        clean = " ".join(str(query or "").split())
        if not clean:
            return False
        context = self.tasks.create(
            "youtube",
            f"{'play' if play else 'search'} YouTube for {clean}",
            normalized_intent="youtube.play" if play else "youtube.search",
            collected_slots={"query": clean, "play_requested": play},
        )
        if getattr(self.provider, "available", False):
            try:
                context.result_items = list(self.provider.search(clean, 5))
            except Exception as exc:
                if self.logger:
                    self.logger.info("YouTube Data API search failed: %s", exc)
                context.result_items = []
        if play and not context.result_items and self.web_provider is not None:
            try:
                context.result_items = list(self.web_provider.search(clean, 5))
            except Exception as exc:
                if self.logger:
                    self.logger.info("YouTube web result lookup failed: %s", exc)
                context.result_items = []
        self.active_context = context
        if play and context.result_items:
            self.tasks.update(context)
            return self.open_result(1)
        url = "https://www.youtube.com/results?" + urllib.parse.urlencode({"search_query": clean})
        tab = self.browser.open_new_tab(url, "youtube_search", context.task_id)
        if tab is None:
            return False
        context.managed_browser_tabs.append(tab.tab_id)
        self.tasks.update(context)
        if play:
            return self.play_top_result()
        return True

    def play_video(self, query: str) -> bool:
        return self.search(query, play=True)

    def open_result(self, index: int) -> bool:
        if not self.active_context:
            self.active_context = self.tasks.latest({"youtube"})
        result_index = max(1, int(index)) - 1
        if self.active_context and result_index < len(self.active_context.result_items):
            tab = self.browser.open_result_in_new_tab(
                self.active_context.result_items[result_index],
                "youtube_video",
                self.active_context.task_id,
            )
            if tab:
                self.active_context.managed_browser_tabs.append(tab.tab_id)
                self.active_context.selected_item = result_index
                self.tasks.update(self.active_context)
            return bool(tab)
        count = max(1, int(index))
        tab_id = self._active_tab()
        opener = getattr(self.browser, "open_youtube_result_from_page", None)
        if not tab_id or not callable(opener) or not opener(tab_id, count):
            return False
        if self.active_context:
            self.active_context.selected_item = count - 1
            self.tasks.update(self.active_context)
        return True

    def play_top_result(self) -> bool:
        return self.open_result(1)

    def open_channel(self, query: str) -> bool:
        return self.search(f"{query} channel", play=False)

    def pause(self) -> bool:
        return self._press("space")

    def resume(self) -> bool:
        return self._press("space")

    def next(self) -> bool:
        return self._hotkey("shift", "n")

    def previous(self) -> bool:
        return self._hotkey("shift", "p")

    def mute(self) -> bool:
        return self._press("m")

    def unmute(self) -> bool:
        return self._press("m")

    def fullscreen(self) -> bool:
        return self._press("f")

    def exit_fullscreen(self) -> bool:
        return self._press("esc")

    def close(self) -> bool:
        tab = self._active_tab()
        return bool(tab and self.browser.close_managed_tab(tab))

    def status(self) -> dict[str, Any]:
        tab_id = self._active_tab()
        tab = self.browser.find_managed_tab(tab_id) if tab_id else None
        return {
            "available": tab is not None,
            "query": (self.active_context.collected_slots.get("query", "") if self.active_context else ""),
            "tab_id": tab_id or "",
        }

    def _active_tab(self) -> str:
        if not self.active_context:
            self.active_context = self.tasks.latest({"youtube"})
        if not self.active_context or not self.active_context.managed_browser_tabs:
            return ""
        return self.active_context.managed_browser_tabs[-1]

    def _focus_active(self) -> bool:
        tab_id = self._active_tab()
        return bool(tab_id and self.browser.focus_managed_tab(tab_id))

    def _press(self, key: str) -> bool:
        if not self._focus_active():
            return False
        import pyautogui

        pyautogui.press(key)
        return True

    def _hotkey(self, *keys: str) -> bool:
        if not self._focus_active():
            return False
        import pyautogui

        pyautogui.hotkey(*keys)
        return True
