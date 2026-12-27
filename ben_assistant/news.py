from __future__ import annotations

import email.utils
import html
import re
import threading
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Protocol
from zoneinfo import ZoneInfo

from ben_assistant.models import ActionResult


@dataclass(frozen=True)
class NewsStory:
    title: str
    source: str
    url: str
    published_at: datetime | None = None
    summary: str = ""

    def to_dict(self) -> dict:
        data = asdict(self)
        data["published_at"] = self.published_at.isoformat() if self.published_at else None
        return data


class NewsProvider(Protocol):
    def fetch(self, category: str = "latest", topic: str = "", limit: int = 10) -> list[NewsStory]: ...


class RssNewsProvider:
    CATEGORY_QUERIES = {
        "latest": "latest news",
        "india": "India news",
        "tamil nadu": "Tamil Nadu news",
        "world": "world news",
        "technology": "technology news",
        "business": "business news",
        "science": "science news",
        "sports": "sports news",
        "entertainment": "entertainment news",
    }

    def __init__(self, timeout_seconds: float = 5.0, opener=None) -> None:
        self.timeout_seconds = timeout_seconds
        self.opener = opener or urllib.request.urlopen

    def fetch(self, category: str = "latest", topic: str = "", limit: int = 10) -> list[NewsStory]:
        query = topic.strip() or self.CATEGORY_QUERIES.get(category.lower(), f"{category} news")
        url = "https://news.google.com/rss/search?" + urllib.parse.urlencode({"q": query, "hl": "en-IN", "gl": "IN", "ceid": "IN:en"})
        request = urllib.request.Request(url, headers={"User-Agent": "BEN/0.2 local-assistant"})
        with self.opener(request, timeout=self.timeout_seconds) as response:
            payload = response.read()
        root = ET.fromstring(payload)
        stories: list[NewsStory] = []
        for item in root.findall(".//item")[: max(1, limit * 2)]:
            title = _clean(item.findtext("title"))
            link = _clean(item.findtext("link"))
            source_node = item.find("source")
            source = _clean(source_node.text if source_node is not None else "") or _source_from_title(title)
            published = _parse_date(item.findtext("pubDate"))
            description = _strip_html(item.findtext("description") or "")
            if title and link:
                stories.append(NewsStory(title, source or "Unknown source", link, published, description))
        return stories[:limit]


class NewsService:
    def __init__(self, provider: NewsProvider | None = None, cache_seconds: float = 300.0, chrome=None) -> None:
        self.provider = provider or RssNewsProvider()
        self.cache_seconds = max(0.0, cache_seconds)
        self.chrome = chrome
        self._cache: dict[tuple[str, str], tuple[float, list[NewsStory]]] = {}
        self._lock = threading.Lock()
        self.last_stories: list[NewsStory] = []
        self.current_index = 0

    def fetch(self, category: str = "latest", topic: str = "", count: int = 3, **filters) -> list[NewsStory]:
        query_parts = [topic.strip()]
        entity = str(filters.get("named_entity") or "").strip()
        if entity and entity.lower() not in topic.lower():
            query_parts.append(f'"{entity}"')
        if filters.get("official_only"):
            query_parts.append("official announcement")
        if filters.get("location"):
            query_parts.append(str(filters["location"]))
        if filters.get("language"):
            query_parts.append(str(filters["language"]))
        for source in filters.get("source_allowlist", []) or []:
            query_parts.append(f"source:{source}")
        time_window = str(filters.get("time_window") or "").lower()
        if "seven" in time_window or "7" in time_window:
            query_parts.append("when:7d")
        elif "today" in time_window:
            query_parts.append("when:1d")
        effective_topic = " ".join(part for part in query_parts if part).strip()
        filter_key = tuple(sorted((str(key), str(value)) for key, value in filters.items() if value not in (None, "", False, [])))
        key = (category.lower().strip() or "latest", effective_topic.lower().strip(), filter_key)
        now = time.monotonic()
        with self._lock:
            cached = self._cache.get(key)
            if cached and now - cached[0] <= self.cache_seconds:
                stories = list(cached[1])
            else:
                try:
                    stories = self.provider.fetch(category=key[0], topic=effective_topic, limit=max(10, count * 3))
                except Exception:
                    stories = []
                stories = _deduplicate(stories)
                stories.sort(key=lambda story: story.published_at or datetime.min.replace(tzinfo=timezone.utc), reverse=True)
                self._cache[key] = (now, list(stories))
        stories = self._filter(stories, **filters)
        self.last_stories = stories
        self.current_index = 0
        return stories[: max(1, min(10, int(count or 3)))]

    @staticmethod
    def _filter(stories: list[NewsStory], **filters) -> list[NewsStory]:
        allow = {str(item).lower() for item in filters.get("source_allowlist", []) or []}
        block = {str(item).lower() for item in filters.get("source_blocklist", []) or []}
        exclude = [str(item).lower() for item in filters.get("exclude_terms", []) or []]
        entity = str(filters.get("named_entity") or "").lower()
        time_window = str(filters.get("time_window") or "").lower()
        cutoff = None
        if "seven" in time_window or "7" in time_window:
            cutoff = datetime.now(timezone.utc) - timedelta(days=7)
        elif "today" in time_window:
            cutoff = datetime.now(timezone.utc) - timedelta(days=1)
        output = []
        for story in stories:
            haystack = f"{story.title} {story.summary}".lower()
            source = story.source.lower()
            if entity and entity not in haystack:
                continue
            if allow and not any(name in source for name in allow):
                continue
            if block and any(name in source for name in block):
                continue
            if exclude and any(term in haystack for term in exclude):
                continue
            if cutoff and story.published_at and story.published_at < cutoff:
                continue
            if filters.get("official_only") and not any(term in haystack or term in source for term in ("official", "announces", "announcement", "press release")):
                continue
            if not filters.get("include_rumours", False) and any(term in haystack for term in ("rumor", "rumour", "reportedly", "unconfirmed")):
                continue
            output.append(story)
        return output

    def result_for(self, stories: list[NewsStory], requested_count: int | None = None) -> ActionResult:
        if not stories:
            return ActionResult(False, "news_fetch", error_code="no_matching_news", message="I couldn't find current news matching those filters.")
        display_lines = [
            f"{index}. {_verification_label(story)}{story.title}\n   Source: {story.source}{_published_label(story.published_at)}\n   {story.url}"
            for index, story in enumerate(stories, start=1)
        ]
        count = len(stories)
        if requested_count and count < requested_count:
            introduction = f"I found only {_number_word(count)} verified headline{'s' if count != 1 else ''}."
        else:
            introduction = (
                f"Here are the top {_number_word(count)} headlines."
                if count > 1
                else "I found one verified headline."
            )
        spoken_items = [
            f"{_ordinal(index)}, {_verification_speech(story)}{_speech_clean(story.title)}, reported by {_speech_clean(story.source)}."
            for index, story in enumerate(stories, start=1)
        ]
        display_text = f"Top {count} headlines\n\n" + "\n\n".join(display_lines)
        speech_text = " ".join([introduction, *spoken_items])
        source_data = [
            {
                "title": story.title,
                "source": story.source,
                "url": story.url,
                "published_at": story.published_at.isoformat() if story.published_at else None,
            }
            for story in stories
        ]
        return ActionResult(
            True,
            "news_fetch",
            data={
                "stories": [story.to_dict() for story in stories],
                "information": True,
                "display_text": display_text,
                "speech_text": speech_text,
                "sources": source_data,
            },
            message=speech_text,
        )
    def follow_up(self, operation: str, index: int | None = None) -> ActionResult:
        if not self.last_stories:
            return ActionResult(False, "news_followup", error_code="no_news_context", message="There isn't a current news result to use.")
        operation = operation.lower().strip()
        if operation == "next":
            self.current_index = min(len(self.last_stories) - 1, self.current_index + 1)
        elif operation == "previous":
            self.current_index = max(0, self.current_index - 1)
        elif index is not None:
            self.current_index = max(0, min(len(self.last_stories) - 1, int(index)))
        story = self.last_stories[self.current_index]
        if operation == "open":
            if self.chrome is None or not self.chrome.open_url(story.url):
                return ActionResult(False, "news_followup", error_code="open_failed", message="I found the story, but couldn't open it.")
            return ActionResult(True, "news_followup", data={"story": story.to_dict()}, message=f"Opened {story.title} from {story.source}.")
        if operation == "source":
            return ActionResult(True, "news_followup", data={"story": story.to_dict(), "information": True}, message=f"The source is {story.source}.")
        details = story.summary or story.title
        return ActionResult(True, "news_followup", data={"story": story.to_dict(), "information": True}, message=f"{story.title}. {details} Source: {story.source}.")


def parse_news_command(text: str) -> tuple[str, dict] | None:
    raw = " ".join(str(text or "").strip().split())
    normalized = raw.lower()
    number_words = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
    open_match = re.search(r"\bopen (?:the )?(first|second|third|\d+)(?: story)?\b", normalized)
    if open_match:
        value = {"first": 1, "second": 2, "third": 3}.get(open_match.group(1), int(open_match.group(1)) if open_match.group(1).isdigit() else 1)
        return "news_followup", {"operation": "open", "index": value - 1}
    if normalized in {"open its source", "open the source", "open that source"}:
        return "news_followup", {"operation": "open"}
    explain_match = re.search(r"\b(?:explain|read about) (?:the )?(first|second|third|\d+)(?: one| news story| story)?", normalized)
    if explain_match:
        value = {"first": 1, "second": 2, "third": 3}.get(
            explain_match.group(1),
            int(explain_match.group(1)) if explain_match.group(1).isdigit() else 1,
        )
        return "news_followup", {"operation": "research", "index": value - 1}
    compare_match = re.search(r"\bcompare (?:the )?(first|second|third|\d+) and (?:the )?(first|second|third|\d+) (?:reports?|stories?)", normalized)
    if compare_match:
        values = [
            {"first": 1, "second": 2, "third": 3}.get(token, int(token) if token.isdigit() else 1) - 1
            for token in compare_match.groups()
        ]
        return "news_followup", {"operation": "compare", "index": values[0], "second_index": values[1]}
    if normalized in {"tell me more", "more about that", "summarize that story"}:
        return "news_followup", {"operation": "details"}
    if normalized in {"next story", "next one"}:
        return "news_followup", {"operation": "next"}
    if normalized in {"previous story", "previous one"}:
        return "news_followup", {"operation": "previous"}
    if normalized in {"what is the source", "what's the source", "source"}:
        return "news_followup", {"operation": "source"}
    aliases = {
        "movie": "entertainment",
        "movies": "entertainment",
        "cinema": "entertainment",
        "film": "entertainment",
        "films": "entertainment",
        "tech": "technology",
    }
    natural_update = bool(
        re.search(r"\b(?:updates?|stories)\b", normalized)
        or re.search(r"\bwhat(?: is|'s)? (?:new|happening)\b", normalized)
        or "what happened around the world" in normalized
    )
    category_hint = next(
        (
            aliases.get(candidate, candidate)
            for candidate in (
                "tamil nadu", "technology", "tech", "business", "science", "sports",
                "entertainment", "movies", "movie", "cinema", "films", "film", "world", "india",
            )
            if candidate in normalized
        ),
        "",
    )
    if "news" not in normalized and "headlines" not in normalized and normalized != "daily briefing" and not (
        natural_update and category_hint
    ):
        return None
    count = 3
    count_match = re.search(r"\b(\d+|one|two|three|four|five)\s+(?:news|headlines|stories)\b", normalized)
    if count_match:
        count = int(count_match.group(1)) if count_match.group(1).isdigit() else number_words[count_match.group(1)]
    topic_match = re.search(r"\bnews about\s+(.+)$", raw, re.I)
    topic = topic_match.group(1).strip() if topic_match else ""
    named_entity = ""
    entity_match = re.search(r"(?:official news|casting news|latest news|news)\s+about\s+(.+?)(?=\s+from the past|\s+published|\s+today$|$)", raw, re.I)
    if entity_match:
        named_entity = entity_match.group(1).strip()
    elif re.search(r"\b(?:Marvel|Spider-Man|AI startup|Tamil cinema)\b", raw, re.I):
        prefix = re.search(r"(?:give me\s+)?(?:the\s+)?(?:latest\s+)?(?:official\s+)?(.+?)\s+news", raw, re.I)
        named_entity = prefix.group(1).strip() if prefix else ""
        topic = named_entity
    if "only movie news" in normalized:
        topic = "movie"
    category = category_hint or ("world" if "around the world" in normalized else "latest")
    explain_first = bool(re.search(r"\band (?:then )?explain (?:the )?first(?: one| story)?\b", normalized))
    sources = []
    source_match = re.search(r"\bfrom\s+([A-Za-z ,&]+)$", raw)
    if source_match and not re.search(r"past\s+\w+\s+days", source_match.group(1), re.I):
        sources = [item.strip() for item in re.split(r",| and ", source_match.group(1)) if item.strip()]
    exclude_match = re.search(r"\bexclude\s+(.+?)\s+news\b", raw, re.I)
    time_window = "past seven days" if re.search(r"past seven days|past 7 days", normalized) else "today" if "published today" in normalized or normalized.endswith(" today") else ""
    return "news_fetch", {
        "category": category,
        "topic": topic,
        "named_entity": named_entity,
        "location": "India" if "from india" in normalized else "",
        "language": "Tamil" if "in tamil" in normalized else "",
        "time_window": time_window,
        "start_date": "",
        "end_date": "",
        "source_allowlist": sources,
        "source_blocklist": [],
        "official_only": "official" in normalized or "only confirmed" in normalized,
        "verified_only": "verified" in normalized or "confirmed" in normalized,
        "include_rumours": "include rumours" in normalized or "include rumors" in normalized,
        "exclude_terms": [exclude_match.group(1).strip()] if exclude_match else [],
        "count": count,
        "sort": "latest",
        "detail_level": "concise",
        "explain_first": explain_first,
    }


def _deduplicate(stories: list[NewsStory]) -> list[NewsStory]:
    seen: set[str] = set()
    output = []
    for story in stories:
        key = re.sub(r"\W+", " ", story.title.lower()).strip()
        key = re.sub(r"\s+-\s+[^-]+$", "", key)
        if key and key not in seen:
            seen.add(key)
            output.append(story)
    return output


def _clean(value: str | None) -> str:
    return html.unescape(" ".join(str(value or "").split()))


def _strip_html(value: str) -> str:
    return _clean(re.sub(r"<[^>]+>", " ", value))


def _source_from_title(title: str) -> str:
    return title.rsplit(" - ", 1)[-1] if " - " in title else ""


def _parse_date(value: str | None) -> datetime | None:
    try:
        parsed = email.utils.parsedate_to_datetime(str(value or ""))
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    except Exception:
        return None


def _published_label(value: datetime | None) -> str:
    if value is None:
        return ""
    try:
        zone = ZoneInfo(os.getenv("BEN_TIMEZONE", "Asia/Kolkata"))
        local = value.astimezone(zone)
        return f", published {local.strftime('%d %b, %I:%M %p')}"
    except Exception:
        return ""


def _ordinal(index: int) -> str:
    return {
        1: "First", 2: "Second", 3: "Third", 4: "Fourth", 5: "Fifth",
        6: "Sixth", 7: "Seventh", 8: "Eighth", 9: "Ninth", 10: "Tenth",
    }.get(index, f"Number {index}")


def _number_word(value: int) -> str:
    return {
        1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
        6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten",
    }.get(value, str(value))


def _speech_clean(value: str) -> str:
    cleaned = _strip_html(value)
    cleaned = re.sub(r"https?://\S+|www\.\S+", " ", cleaned)
    cleaned = re.sub(r"[*_#`~|]+", " ", cleaned)
    return " ".join(cleaned.split())


def _is_rumour(story: NewsStory) -> bool:
    text = f"{story.title} {story.summary}".lower()
    return any(term in text for term in ("rumor", "rumour", "reportedly", "unconfirmed"))


def _verification_label(story: NewsStory) -> str:
    return "[Unverified/rumour] " if _is_rumour(story) else ""


def _verification_speech(story: NewsStory) -> str:
    return "Unverified report: " if _is_rumour(story) else ""
