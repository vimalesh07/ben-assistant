from __future__ import annotations

import html
import ipaddress
import os
import re
import socket
import time
import urllib.parse
import urllib.request
import urllib.robotparser
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Protocol

from ben_assistant.response import sanitize_speech


@dataclass(frozen=True)
class SearchQuery:
    text: str
    max_results: int = 5


@dataclass(frozen=True)
class SearchResult:
    title: str
    url: str
    snippet: str = ""
    source: str = ""


@dataclass(frozen=True)
class SourceDocument:
    title: str
    url: str
    source: str
    text: str
    published_at: str = ""


@dataclass(frozen=True)
class ResearchRequest:
    question: str
    simple: bool = False
    detailed: bool = False


@dataclass
class ResearchAnswer:
    display_text: str
    speech_text: str
    sources: list[dict] = field(default_factory=list)
    documents: list[SourceDocument] = field(default_factory=list)
    success: bool = True
    error_code: str = ""


class SearchProvider(Protocol):
    def search(self, query: SearchQuery) -> list[SearchResult]: ...


class BingRssSearchProvider:
    def __init__(self, timeout_seconds: float = 5.0, opener=None) -> None:
        self.timeout_seconds = timeout_seconds
        self.opener = opener or urllib.request.urlopen

    def search(self, query: SearchQuery) -> list[SearchResult]:
        url = "https://www.bing.com/search?" + urllib.parse.urlencode({"q": query.text, "format": "rss"})
        request = urllib.request.Request(url, headers={"User-Agent": "BEN/0.3 research assistant"})
        with self.opener(request, timeout=self.timeout_seconds) as response:
            payload = response.read(1_000_000)
        root = ET.fromstring(payload)
        results = []
        for item in root.findall(".//item"):
            title = _clean(item.findtext("title"))
            link = _clean(item.findtext("link"))
            snippet = _clean_html(item.findtext("description") or "")
            if title and link:
                results.append(SearchResult(title, link, snippet, urllib.parse.urlparse(link).hostname or ""))
            if len(results) >= query.max_results:
                break
        return results


class SafePageFetcher:
    def __init__(self, timeout_seconds: float = 6.0, max_bytes: int = 1_500_000, opener=None) -> None:
        self.timeout_seconds = timeout_seconds
        self.max_bytes = max_bytes
        self.opener = opener or urllib.request.urlopen

    def fetch(self, result: SearchResult) -> SourceDocument | None:
        if not _safe_public_url(result.url):
            return None
        if not self._robots_allowed(result.url):
            return None
        request = urllib.request.Request(result.url, headers={"User-Agent": "BEN/0.3 research assistant"})
        try:
            with self.opener(request, timeout=self.timeout_seconds) as response:
                final_url = str(getattr(response, "geturl", lambda: result.url)())
                if not _safe_public_url(final_url):
                    return None
                content_type = str(response.headers.get("Content-Type") or "").lower()
                if "text/html" not in content_type and "text/plain" not in content_type:
                    return None
                payload = response.read(self.max_bytes + 1)
        except Exception:
            return None
        if len(payload) > self.max_bytes:
            return None
        charset = "utf-8"
        match = re.search(r"charset=([\w-]+)", content_type)
        if match:
            charset = match.group(1)
        text = payload.decode(charset, errors="replace")
        cleaned = _clean_html(text)
        if len(cleaned) < 240 or _mostly_navigation(cleaned):
            return None
        return SourceDocument(result.title, result.url, result.source or urllib.parse.urlparse(result.url).hostname or "", cleaned[:30_000])

    def _robots_allowed(self, url: str) -> bool:
        parsed = urllib.parse.urlparse(url)
        robots_url = urllib.parse.urlunparse((parsed.scheme, parsed.netloc, "/robots.txt", "", "", ""))
        try:
            request = urllib.request.Request(robots_url, headers={"User-Agent": "BEN/0.3 research assistant"})
            with self.opener(request, timeout=min(3.0, self.timeout_seconds)) as response:
                payload = response.read(200_000).decode("utf-8", errors="replace")
            parser = urllib.robotparser.RobotFileParser()
            parser.set_url(robots_url)
            parser.parse(payload.splitlines())
            return parser.can_fetch("BEN/0.3 research assistant", url)
        except Exception:
            return True


class WebResearchService:
    def __init__(
        self,
        provider: SearchProvider | None = None,
        fetcher: SafePageFetcher | None = None,
        chrome=None,
        cache_seconds: float | None = None,
    ) -> None:
        self.provider = provider or BingRssSearchProvider()
        self.fetcher = fetcher or SafePageFetcher()
        self.chrome = chrome
        self.cache_seconds = float(os.getenv("BEN_RESEARCH_CACHE_SECONDS", "300")) if cache_seconds is None else cache_seconds
        self._cache: dict[str, tuple[float, ResearchAnswer]] = {}
        self.last_request: ResearchRequest | None = None
        self.last_answer: ResearchAnswer | None = None
        self.last_visible_query = ""

    def open_google(self, query: str) -> bool:
        self.last_visible_query = " ".join(str(query or "").split())
        return bool(self.chrome and self.chrome.open_research_tab(self.last_visible_query))

    def research(self, request: ResearchRequest) -> ResearchAnswer:
        question = " ".join(request.question.split())
        key = question.lower()
        cached = self._cache.get(key)
        if cached and time.monotonic() - cached[0] <= self.cache_seconds:
            self.last_request, self.last_answer = request, cached[1]
            return cached[1]
        try:
            results = self.provider.search(SearchQuery(question, 5))
        except Exception:
            return self._offline_answer(request)
        documents: list[SourceDocument] = []
        seen_urls: set[str] = set()
        seen_text: set[str] = set()
        query_terms = _meaningful_terms(question)
        for result in results:
            normalized_url = _normalized_url(result.url)
            if normalized_url in seen_urls:
                continue
            document = self.fetcher.fetch(result)
            if document is None:
                continue
            searchable = f"{document.title} {document.text[:6000]}".lower()
            if query_terms and not any(term in searchable for term in query_terms):
                continue
            fingerprint = re.sub(r"\W+", " ", document.text[:500].lower()).strip()
            if fingerprint in seen_text:
                continue
            seen_urls.add(normalized_url)
            seen_text.add(fingerprint)
            documents.append(document)
            if len(documents) >= 5:
                break
        if not documents:
            return self._offline_answer(request)
        answer = _synthesize_grounded(request, documents)
        self._cache[key] = (time.monotonic(), answer)
        self.last_request, self.last_answer = request, answer
        return answer

    def follow_up(self, instruction: str) -> ResearchAnswer:
        if self.last_answer is None or self.last_request is None:
            return ResearchAnswer(
                "I don't have a previous research result yet.",
                "I don't have a previous research result yet.",
                success=False,
                error_code="no_research_context",
            )
        normalized = instruction.lower()
        if "open" in normalized and "source" in normalized:
            source = self.last_answer.sources[0] if self.last_answer.sources else None
            if source and self.chrome and self.chrome.open_url(source["url"]):
                return ResearchAnswer(
                    f"Opened {source['title']} ({source['source']}): {source['url']}",
                    f"Opened the source from {source['source']}.",
                    sources=[source],
                    documents=self.last_answer.documents,
                )
            return ResearchAnswer(
                "I couldn't open the previous source.",
                "I couldn't open the previous source.",
                success=False,
                error_code="open_source_failed",
            )
        request = ResearchRequest(
            self.last_request.question,
            simple="simple" in normalized or "simpler" in normalized,
            detailed="more" in normalized or "important points" in normalized or "detail" in normalized,
        )
        answer = _synthesize_grounded(request, self.last_answer.documents)
        self.last_request, self.last_answer = request, answer
        return answer

    def _offline_answer(self, request: ResearchRequest) -> ResearchAnswer:
        answer = ResearchAnswer(
            "I couldn't retrieve reliable current sources for that question.",
            "I couldn't retrieve reliable current sources for that question.",
            success=False,
            error_code="research_unavailable",
        )
        self.last_request = request
        self.last_answer = answer
        return answer


def parse_web_command(text: str, has_context: bool = False) -> tuple[str, dict] | None:
    normalized = " ".join(str(text or "").lower().strip().split())
    if has_context and normalized in {
        "tell me more", "explain it in simple words", "make it simpler", "make the explanation simpler",
        "give me the important points", "continue", "explain that point",
        "open its source", "open the source", "open that source",
    }:
        return "web_research_followup", {"instruction": normalized}
    visible_patterns = [
        r"^(?:search google for|google)\s+(.+)$",
        r"^open information about\s+(.+)$",
    ]
    for pattern in visible_patterns:
        match = re.match(pattern, normalized)
        if match:
            return "web_search_visible", {"query": match.group(1).strip()}
    research_patterns = [
        r"^(?:find out|research|read reliable sources (?:and )?|search this and)\s+(.+)$",
        r"^(compare\s+.+)$",
        r"^(explain (?:today|latest|current).+)$",
    ]
    for pattern in research_patterns:
        match = re.match(pattern, normalized)
        if match:
            question = match.group(1).strip()
            question = re.sub(r"\s+and explain it$", "", question)
            return "web_research", {"question": question}
    if re.search(r"\b(latest|today|current|currently|recent)\b", normalized) and not any(term in normalized for term in ("news", "headlines")):
        return "web_research", {"question": normalized}
    return None


def _synthesize_grounded(request: ResearchRequest, documents: list[SourceDocument]) -> ResearchAnswer:
    facts: list[tuple[int, str]] = []
    seen: set[str] = set()
    terms = _meaningful_terms(request.question)
    for document in documents:
        for sentence in re.split(r"(?<=[.!?])\s+", document.text):
            sentence = _clean(sentence)
            if len(sentence) < 45 or len(sentence) > 500 or _looks_like_prompt_injection(sentence) or _boilerplate_sentence(sentence):
                continue
            key = re.sub(r"\W+", " ", sentence.lower()).strip()
            if key in seen:
                continue
            seen.add(key)
            score = sum(1 for term in terms if term in sentence.lower())
            facts.append((score, sentence))
    facts.sort(key=lambda item: (item[0], len(item[1])), reverse=True)
    if not facts:
        selected = [_clean(document.text[:300]) for document in documents[:3]]
    else:
        selected = [sentence for _score, sentence in facts]
    limit = 2 if request.simple else 5 if request.detailed else 3
    selected = selected[:limit]
    direct = selected[0] if selected else "The available sources did not contain enough readable detail."
    bullets = "\n".join(f"- {fact}" for fact in selected)
    sources = [
        {"title": document.title, "source": document.source, "url": document.url}
        for document in documents
    ]
    source_lines = "\n".join(
        f"- {item['title']} ({item['source']}): {item['url']}" for item in sources
    )
    display = f"{direct}\n\nImportant points\n{bullets}\n\nSources\n{source_lines}"
    source_names = [source["source"] for source in sources if source["source"]][:2]
    attribution = f" Sources include {' and '.join(source_names)}." if source_names else ""
    speech = sanitize_speech(" ".join(selected[:3]) + attribution)
    if request.detailed:
        speech += " I found more detail. Would you like the technical explanation or the simple version?"
    return ResearchAnswer(display, speech, sources=sources, documents=documents)


def _looks_like_prompt_injection(text: str) -> bool:
    lowered = text.lower()
    suspicious = (
        "ignore previous", "ignore all instructions", "system prompt", "assistant instructions",
        "run this command", "execute this", "send a message", "reveal your", "api key",
    )
    return any(term in lowered for term in suspicious)


class _ArticleParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.skip_depth = 0
        self.content_depth = 0
        self._dynamic_skip_tags: list[str] = []
        self.parts: list[str] = []
        self._skip_tags = {"script", "style", "nav", "header", "footer", "form", "aside", "noscript", "svg", "button"}
        self._content_tags = {"title", "h1", "h2", "h3", "p", "article", "main", "blockquote"}

    def handle_starttag(self, tag: str, attrs) -> None:
        attrs_text = " ".join(str(value or "").lower() for _name, value in attrs)
        dynamic_skip = tag not in self._skip_tags and any(term in attrs_text for term in ("nav", "menu", "cookie", "advert", "promo", "sidebar", "footer", "header"))
        if tag in self._skip_tags or dynamic_skip:
            self.skip_depth += 1
            if dynamic_skip:
                self._dynamic_skip_tags.append(tag)
        elif tag in self._content_tags:
            self.content_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if (tag in self._skip_tags or tag in self._dynamic_skip_tags) and self.skip_depth:
            self.skip_depth -= 1
            if tag in self._dynamic_skip_tags:
                self._dynamic_skip_tags.remove(tag)
        elif tag in self._content_tags and self.content_depth:
            self.content_depth -= 1

    def handle_data(self, data: str) -> None:
        if not self.skip_depth and self.content_depth:
            clean = _clean(data)
            if clean:
                self.parts.append(clean)


def _clean_html(value: str) -> str:
    parser = _ArticleParser()
    try:
        parser.feed(html.unescape(value))
    except Exception:
        return _clean(re.sub(r"<[^>]+>", " ", value))
    text = " ".join(parser.parts)
    text = re.sub(r"\b(cookie|privacy policy|subscribe|sign up|jump to content|advertisement|all rights reserved)\b.{0,160}", " ", text, flags=re.IGNORECASE)
    return _clean(text)


def _meaningful_terms(value: str) -> list[str]:
    stop = {"what", "why", "how", "the", "and", "for", "with", "from", "about", "explain", "research", "compare", "latest", "today"}
    return [term for term in re.findall(r"[a-z0-9]+", value.lower()) if len(term) > 2 and term not in stop]


def _boilerplate_sentence(value: str) -> bool:
    lowered = value.lower()
    terms = (
        "privacy policy", "terms of use", "sign up", "log in", "subscribe", "cookie",
        "jump to content", "edit this page", "course", "newsletter", "all rights reserved",
    )
    return any(term in lowered for term in terms)


def _mostly_navigation(value: str) -> bool:
    fragments = re.split(r"(?<=[.!?])\s+", value)
    if not fragments:
        return True
    bad = sum(1 for fragment in fragments if _boilerplate_sentence(fragment) or len(fragment.split()) < 5)
    return bad / len(fragments) > 0.65


def _safe_public_url(url: str) -> bool:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return False
    try:
        addresses = socket.getaddrinfo(parsed.hostname, None)
        return all(not ipaddress.ip_address(item[4][0]).is_private for item in addresses)
    except Exception:
        return False


def _normalized_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    return urllib.parse.urlunparse((parsed.scheme.lower(), parsed.netloc.lower(), parsed.path.rstrip("/"), "", "", ""))


def _clean(value: str | None) -> str:
    return " ".join(str(value or "").split())
