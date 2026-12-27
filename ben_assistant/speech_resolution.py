from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Callable

from ben_assistant.command_parser import parse_command


@dataclass(frozen=True)
class IntentCandidate:
    canonical: str
    action: str
    score: float
    source: str
    arguments: dict[str, Any] = field(default_factory=dict)
    risk: str = "low"
    matched_phrase: str = ""


@dataclass(frozen=True)
class TranscriptResolution:
    raw_transcript: str
    normalized_transcript: str
    interpreted_transcript: str
    candidates: tuple[IntentCandidate, ...] = ()
    selected: IntentCandidate | None = None
    clarification_required: bool = False
    clarification_reason: str = ""
    correction_reason: str = ""

    @property
    def confidence(self) -> float:
        return self.selected.score if self.selected else 0.0


class SpeechIntentResolver:
    """Deterministic, specificity-aware resolver for short assistant commands."""

    def __init__(
        self,
        parser: Callable[[str], dict[str, object]] = parse_command,
        phrases_path: str | Path | None = None,
        confusions_path: str | Path | None = None,
    ) -> None:
        root = Path(__file__).resolve().parent
        self.parser = parser
        self.phrases = _read_json(Path(phrases_path) if phrases_path else root / "command_phrases.json")
        self.confusions = _read_json(Path(confusions_path) if confusions_path else root / "speech_confusions.json")
        self.intents = tuple(self.phrases.get("intents") or ())

    def resolve(
        self,
        raw_transcript: str,
        *,
        normalized_hint: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> TranscriptResolution:
        raw = str(raw_transcript or "").strip()
        normalized = normalize_transcript(normalized_hint if normalized_hint is not None else raw)
        if not normalized:
            return TranscriptResolution(raw, "", "")

        google = re.match(r"^(?:search\s+google|google)(?:\s+for)?\s+(.+)$", normalized)
        if google:
            query = _original_suffix(raw, r"^(?:search\s+google|google)(?:\s+for)?\s+") or google.group(1)
            candidate = IntentCandidate(
                "chrome.search",
                "chrome_search",
                1.0,
                "exact-context",
                {"query": query},
            )
            return TranscriptResolution(raw, normalized, normalized, (candidate,), candidate)

        news = self._resolve_news(raw, normalized)
        if news is not None:
            return news

        candidates: list[IntentCandidate] = []
        parsed = self.parser(normalized)
        parsed_action = str(parsed.get("action") or "unknown")
        if parsed_action != "unknown":
            canonical = canonical_intent_name(parsed_action)
            arguments = arguments_for_resolution(parsed_action, raw, normalized, parsed.get("target"))
            candidates.append(IntentCandidate(canonical, parsed_action, 0.99, "exact-parser", arguments, _risk_for_action(parsed_action)))

        for spec in self.intents:
            candidate = self._score_spec(spec, raw, normalized)
            if candidate is not None:
                candidates.append(candidate)

        ranked = _deduplicate_candidates(candidates)
        selected = ranked[0] if ranked else None
        if selected is None or selected.score < 0.67:
            return TranscriptResolution(raw, normalized, normalized, tuple(ranked))

        second_score = ranked[1].score if len(ranked) > 1 else 0.0
        gap = selected.score - second_score
        fuzzy = selected.source == "fuzzy"
        if selected.risk == "high" and fuzzy:
            return TranscriptResolution(
                raw,
                normalized,
                selected.matched_phrase or normalized,
                tuple(ranked),
                selected,
                True,
                "risky action requires an exact phrase and confirmation",
                "weak fuzzy command match",
            )
        if fuzzy and (selected.score < 0.84 or gap < 0.08):
            return TranscriptResolution(
                raw,
                normalized,
                selected.matched_phrase or normalized,
                tuple(ranked),
                selected,
                True,
                "top candidates are too close",
                "fuzzy phrase match",
            )
        interpreted = selected.matched_phrase if fuzzy and selected.score < 0.98 else normalized
        return TranscriptResolution(
            raw,
            normalized,
            interpreted,
            tuple(ranked),
            selected,
            False,
            "",
            "high-confidence phrase match" if fuzzy else "",
        )

    def _resolve_news(self, raw: str, normalized: str) -> TranscriptResolution | None:
        followup = _news_followup(normalized)
        if followup:
            candidate = IntentCandidate("news.followup", "news_followup", 1.0, "exact-context", followup)
            return TranscriptResolution(raw, normalized, normalized, (candidate,), candidate)

        topic_match = re.search(r"\bnews\s+about\s+(.+)$", normalized)
        if topic_match:
            topic = _original_suffix(raw, r"\bnews\s+about\s+") or topic_match.group(1)
            args = {"category": "latest", "topic": topic.strip(), "count": _extract_count(normalized), "explain_first": False}
            candidate = IntentCandidate("news.search", "news_fetch", 1.0, "exact-context", args)
            return TranscriptResolution(raw, normalized, normalized, (candidate,), candidate)

        category, category_form, category_score = self._match_news_category(normalized)
        news_anchor = _has_news_anchor(normalized)
        natural_news = bool(
            re.search(r"\b(news|headlines?|stories|updates?)\b", normalized)
            or re.search(r"\bwhat(?: is|'s)? (?:new|happening)\b", normalized)
            or "what happened around the world" in normalized
        )
        if category and (news_anchor or natural_news):
            count = _extract_count(normalized)
            args = {
                "category": category,
                "topic": "",
                "count": count,
                "explain_first": bool(re.search(r"\band (?:then )?explain (?:the )?first", normalized)),
            }
            interpreted = _canonical_news_phrase(normalized, category, count)
            score = max(0.86, min(0.99, category_score))
            source = "contextual-phonetic" if category_form != category else "exact-context"
            reason = (
                "phonetic category match inside news context"
                if source == "contextual-phonetic"
                else "specific news category and context"
            )
            candidate = IntentCandidate("news.headlines", "news_fetch", score, source, args, "low", interpreted)
            return TranscriptResolution(raw, normalized, interpreted, (candidate,), candidate, correction_reason=reason)

        if natural_news:
            count = _extract_count(normalized)
            category = "world" if "around the world" in normalized else "latest"
            args = {"category": category, "topic": "", "count": count, "explain_first": False}
            candidate = IntentCandidate("news.headlines", "news_fetch", 0.96, "exact-context", args)
            return TranscriptResolution(raw, normalized, normalized, (candidate,), candidate)
        return None

    def _match_news_category(self, normalized: str) -> tuple[str, str, float]:
        best = ("", "", 0.0)
        for category, spec in (self.confusions.get("categories") or {}).items():
            required = tuple(spec.get("requires_any") or ())
            forms = tuple(spec.get("forms") or ())
            for form in forms:
                if form in normalized:
                    context_ok = any(word in normalized for word in required)
                    score = 0.99 if form == category else 0.94
                    if not context_ok and not re.search(r"\b(news|headlines?|stories|updates?)\b", normalized):
                        score = min(score, 0.55)
                    if score > best[2]:
                        best = (category, form, score)
                    continue
                phrase_score = _phrase_similarity(normalized, f"{form} news")
                if phrase_score > best[2] and phrase_score >= 0.80:
                    best = (category, form, phrase_score)
        return best

    def _score_spec(self, spec: dict[str, Any], raw: str, normalized: str) -> IntentCandidate | None:
        examples = tuple(str(item) for item in spec.get("examples") or ())
        canonical = str(spec.get("canonical") or "")
        action = str(spec.get("action") or "")
        if not canonical or not action or not examples:
            return None
        best_phrase = ""
        best_score = 0.0
        source = "fuzzy"
        for phrase in examples:
            normalized_phrase = normalize_transcript(phrase)
            if normalized == normalized_phrase:
                best_phrase, best_score, source = normalized_phrase, 1.0, "exact-alias"
                break
            score = _phrase_similarity(normalized, normalized_phrase)
            if score > best_score:
                best_phrase, best_score = normalized_phrase, score
        keywords = tuple(str(item) for item in spec.get("keywords") or ())
        keyword_hits = sum(1 for word in keywords if re.search(rf"\b{re.escape(word)}\b", normalized))
        if keywords and not keyword_hits:
            best_score *= 0.78
        else:
            best_score = min(1.0, best_score + min(0.08, keyword_hits * 0.025))
        if best_score < 0.62:
            return None
        arguments = arguments_for_resolution(action, raw, normalized, None)
        return IntentCandidate(
            canonical,
            action,
            round(best_score, 4),
            source,
            arguments,
            str(spec.get("risk") or "low"),
            best_phrase,
        )


def normalize_transcript(text: str) -> str:
    normalized = str(text or "").lower().strip()
    normalized = re.sub(r"[^\w\s%']", " ", normalized)
    normalized = re.sub(r"\b(?:um+|uh+|erm+)\b", " ", normalized)
    normalized = re.sub(r"^(?:hey|ok|okay)\s+(?:ben\s+)?", "", normalized)
    normalized = re.sub(r"^(?:ben|buddy)\b[\s,]*", "", normalized)
    normalized = re.sub(r"^(?:please|can you|could you|would you|will you)\s+", "", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip(" '")
    normalized = canonicalize_known_entities(normalized).lower()
    return normalized


def canonicalize_known_entities(text: str) -> str:
    """Correct conservative, known STT variants without fuzzy entity rewriting."""
    value = str(text or "")
    replacements = (
        (
            r"\b(?:thiru|tiru)\s*nel\s*(?:veli|valley)\b"
            r"|\b(?:thiru|tiru)nalveli\b"
            r"|\bthirunelveli\b"
            r"|\btirunel\s+valley\b"
            r"|\btamil\s+nadu\s+tamil\s+veli\b"
            r"|\btamil\s+veli\b",
            "Tirunelveli",
        ),
    )
    for pattern, replacement in replacements:
        value = re.sub(pattern, replacement, value, flags=re.IGNORECASE)
    return value


def canonical_intent_name(action: str) -> str:
    mapping = {
        "time_status": "system.time", "date_status": "system.date", "battery_status": "system.battery",
        "open_spotify": "spotify.open", "close_spotify": "spotify.close", "pause": "spotify.pause",
        "resume": "spotify.resume", "next": "spotify.next", "previous": "spotify.previous",
        "play": "spotify.play_song", "play_playlist": "spotify.playlist", "set_volume": "spotify.volume",
        "chrome_open": "chrome.open", "chrome_search": "chrome.search", "chrome_open_whatsapp": "whatsapp.open",
        "chrome_whatsapp_message_self": "whatsapp.message", "open_app": "app.open", "close_app": "app.close",
        "lock_computer": "system.lock", "sleep_computer": "system.sleep", "capabilities": "assistant.capabilities",
        "listening_status": "assistant.listening", "cancel_pending": "assistant.cancel",
        "news_fetch": "news.headlines", "news_followup": "news.followup",
    }
    return mapping.get(action, action.replace("_", "."))


def arguments_for_resolution(action: str, raw: str, normalized: str, parsed_target: Any) -> dict[str, Any]:
    if action in {"set_volume", "set_system_volume"}:
        match = re.search(r"\b(\d{1,3})\b", normalized)
        return {"level": int(match.group(1)) if match else int(parsed_target or 0)}
    if action in {"play", "search_and_play"}:
        query = _original_suffix(raw, r"\b(?:play|start)(?:\s+the)?(?:\s+song)?\s+")
        query = re.sub(r"\s+(?:on|in)\s+spotify\s*$", "", query, flags=re.IGNORECASE).strip()
        return {"query": query or str(parsed_target or "")}
    if action == "play_playlist":
        query = _original_suffix(raw, r"\b(?:play|start)\s+(?:my\s+)?(?:playlist|library)\s*")
        return {"query": query or str(parsed_target or "")}
    if action in {"chrome_search", "search"}:
        query = _original_suffix(raw, r"\b(?:search|find|google)(?:\s+chrome)?(?:\s+for)?\s+")
        query = re.sub(r"\s+(?:on|in)\s+(?:chrome|google)\s*$", "", query, flags=re.IGNORECASE).strip()
        return {"query": query or str(parsed_target or "")}
    if action in {"open_app", "close_app"}:
        name = _original_suffix(raw, r"\b(?:open|launch|start|close|quit|exit|i need)\s+(?:the\s+)?")
        return {"name": name or str(parsed_target or "")}
    if action == "chrome_whatsapp_message_self":
        message = _original_suffix(raw, r"\b(?:send|message|msg|text)(?:\s+me|\s+myself)?\s+")
        message = re.sub(r"\s+to\s+(?:me|myself)(?:\s+on\s+whatsapp)?\s*$", "", message, flags=re.IGNORECASE).strip()
        message = re.sub(r"^(?:to\s+)?", "", message or str(parsed_target or "")).strip()
        if message.lower() in {"hi", "hii", "hiii", "high", "hai", "hey"}:
            message = "hi"
        return {"text": message}
    if action == "remember_preference" and isinstance(parsed_target, dict):
        return dict(parsed_target)
    return {} if parsed_target is None else {"target": parsed_target}


def format_resolution(resolution: TranscriptResolution) -> str:
    lines = [
        f'Input: {resolution.raw_transcript}',
        f'Normalized: {resolution.normalized_transcript}',
        f'Interpreted: {resolution.interpreted_transcript}',
        "Candidates:",
    ]
    lines.extend(
        f"  {item.canonical}: {item.score:.3f} ({item.source})"
        for item in resolution.candidates[:5]
    )
    selected = resolution.selected
    lines.extend(
        [
            f"Selected: {selected.canonical if selected else 'none'}",
            f"Action: {selected.action if selected else 'unknown'}",
            f"Arguments: {json.dumps(selected.arguments if selected else {}, ensure_ascii=False, sort_keys=True)}",
            f"Confidence: {resolution.confidence:.3f}",
            f"Clarification required: {'yes' if resolution.clarification_required else 'no'}",
            f"Clarification reason: {resolution.clarification_reason or '<none>'}",
            f"Correction reason: {resolution.correction_reason or '<none>'}",
        ]
    )
    return "\n".join(lines)


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _phrase_similarity(left: str, right: str) -> float:
    sequence = SequenceMatcher(None, left, right).ratio()
    left_tokens, right_tokens = set(left.split()), set(right.split())
    token = len(left_tokens & right_tokens) / max(1, len(left_tokens | right_tokens))
    ordered = SequenceMatcher(None, left.split(), right.split()).ratio()
    return (sequence * 0.55) + (token * 0.25) + (ordered * 0.20)


def _deduplicate_candidates(candidates: list[IntentCandidate]) -> list[IntentCandidate]:
    best: dict[tuple[str, str], IntentCandidate] = {}
    source_priority = {"exact-context": 5, "contextual-phonetic": 4, "exact-parser": 3, "exact-alias": 2, "fuzzy": 1}
    for candidate in candidates:
        key = (candidate.canonical, json.dumps(candidate.arguments, sort_keys=True, default=str))
        current = best.get(key)
        if current is None or (candidate.score, source_priority.get(candidate.source, 0)) > (
            current.score,
            source_priority.get(current.source, 0),
        ):
            best[key] = candidate
    return sorted(best.values(), key=lambda item: (item.score, source_priority.get(item.source, 0), len(item.matched_phrase)), reverse=True)


def _risk_for_action(action: str) -> str:
    return "high" if action in {"close_app", "lock_computer", "sleep_computer", "chrome_whatsapp_message_self"} else "low"


def _has_news_anchor(normalized: str) -> bool:
    if re.search(r"\b(news|headlines?|stories|updates?)\b", normalized):
        return True
    return bool(re.search(r"\b(entertainment|intertainment|movie|cinema|film|technology|business|science|sports|tamil nadu|india|world)\s+use\b", normalized))


def _extract_count(normalized: str) -> int:
    words = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
    match = re.search(r"\b(\d+|one|two|three|four|five)\s+(?:news\s+)?(?:headlines?|stories|updates?)\b", normalized)
    if not match:
        match = re.search(r"\btop\s+(\d+|one|two|three|four|five)\b", normalized)
    if not match:
        return 3
    return max(1, min(10, int(match.group(1)) if match.group(1).isdigit() else words[match.group(1)]))


def _canonical_news_phrase(normalized: str, category: str, count: int) -> str:
    prefix = f"top {count} " if re.search(r"\btop\b|\b(?:one|two|three|four|five|\d+)\b", normalized) else ""
    return f"{prefix}{category} news".strip()


def _original_suffix(raw: str, prefix_pattern: str) -> str:
    match = re.search(prefix_pattern, raw, flags=re.IGNORECASE)
    return raw[match.end():].strip(" .,?!") if match else ""


def _news_followup(normalized: str) -> dict[str, Any] | None:
    match = re.search(r"\b(?:explain|tell me more about)\s+(?:the\s+)?(first|second|third|\d+)(?:\s+(?:one|story|news story))?", normalized)
    if match:
        index = {"first": 0, "second": 1, "third": 2}.get(match.group(1), int(match.group(1)) - 1 if match.group(1).isdigit() else 0)
        return {"operation": "research", "index": index}
    if normalized in {"tell me more", "explain that in simple words", "make it simpler"}:
        return {"operation": "details"}
    if normalized in {"open its source", "open the source", "open that source"}:
        return {"operation": "open"}
    return None
