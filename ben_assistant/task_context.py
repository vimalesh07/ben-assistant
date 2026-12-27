from __future__ import annotations

import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable


@dataclass
class TaskContext:
    task_type: str
    original_request: str
    normalized_intent: str = ""
    status: str = "active"
    task_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    collected_slots: dict[str, Any] = field(default_factory=dict)
    missing_slots: list[str] = field(default_factory=list)
    result_items: list[dict[str, Any]] = field(default_factory=list)
    source_references: list[dict[str, Any]] = field(default_factory=list)
    managed_browser_tabs: list[str] = field(default_factory=list)
    selected_item: int | None = None
    created_time: float = field(default_factory=time.time)
    last_interaction_time: float = field(default_factory=time.time)
    completion_state: str = "in_progress"

    def touch(self) -> None:
        self.last_interaction_time = time.time()


class NewsContext(TaskContext):
    def __init__(self, original_request: str, **kwargs: Any) -> None:
        super().__init__("news", original_request, **kwargs)


class ResearchContext(TaskContext):
    def __init__(self, original_request: str, **kwargs: Any) -> None:
        super().__init__("research", original_request, **kwargs)


class BrowserSearchContext(TaskContext):
    def __init__(self, original_request: str, **kwargs: Any) -> None:
        super().__init__("browser_search", original_request, **kwargs)


class YouTubeContext(TaskContext):
    def __init__(self, original_request: str, **kwargs: Any) -> None:
        super().__init__("youtube", original_request, **kwargs)


class WhatsAppContext(TaskContext):
    def __init__(self, original_request: str, **kwargs: Any) -> None:
        super().__init__("whatsapp", original_request, **kwargs)


class BookingContext(TaskContext):
    def __init__(self, original_request: str, **kwargs: Any) -> None:
        super().__init__("booking", original_request, **kwargs)


class SpotifyContext(TaskContext):
    def __init__(self, original_request: str, **kwargs: Any) -> None:
        super().__init__("spotify", original_request, **kwargs)


class ApplicationContext(TaskContext):
    def __init__(self, original_request: str, **kwargs: Any) -> None:
        super().__init__("application", original_request, **kwargs)


_CONTEXT_TYPES = {
    "news": NewsContext,
    "research": ResearchContext,
    "browser_search": BrowserSearchContext,
    "youtube": YouTubeContext,
    "whatsapp": WhatsAppContext,
    "booking": BookingContext,
    "spotify": SpotifyContext,
    "application": ApplicationContext,
}


class TaskContextManager:
    """Persistent recency-ordered task contexts with compatible reference lookup."""

    def __init__(self, memory: Any | None = None, limit: int = 30) -> None:
        self.memory = memory
        self.limit = max(5, int(limit))
        self._contexts: list[TaskContext] = []
        self._load()

    def create(self, task_type: str, original_request: str, **kwargs: Any) -> TaskContext:
        cls = _CONTEXT_TYPES.get(task_type)
        context = cls(original_request, **kwargs) if cls else TaskContext(task_type, original_request, **kwargs)
        self.push(context)
        return context

    def push(self, context: TaskContext) -> TaskContext:
        self._contexts = [item for item in self._contexts if item.task_id != context.task_id]
        context.touch()
        self._contexts.insert(0, context)
        self._contexts = self._contexts[: self.limit]
        self._save()
        return context

    def update(self, context: TaskContext, **changes: Any) -> TaskContext:
        for name, value in changes.items():
            if hasattr(context, name):
                setattr(context, name, value)
        return self.push(context)

    def latest(self, compatible_types: Iterable[str] | None = None) -> TaskContext | None:
        allowed = set(compatible_types or ())
        for context in self._contexts:
            if not allowed or context.task_type in allowed:
                context.touch()
                return context
        return None

    def by_id(self, task_id: str) -> TaskContext | None:
        return next((item for item in self._contexts if item.task_id == task_id), None)

    def all(self) -> list[TaskContext]:
        return list(self._contexts)

    def compatible_for_reference(self, text: str) -> list[TaskContext]:
        normalized = " ".join(str(text or "").lower().split())
        if any(term in normalized for term in ("source", "statement", "point", "tell me more", "explain it")):
            types = {"research", "news"}
        elif any(term in normalized for term in ("story", "headline", "news")):
            types = {"news"}
        elif any(term in normalized for term in ("result", "search tab", "search results")):
            types = {"browser_search", "youtube", "research"}
        elif any(term in normalized for term in ("play it", "pause", "resume", "continue", "video", "louder", "next one")):
            types = {"youtube", "spotify"}
        elif any(term in normalized for term in ("book that", "tickets", "booking", "option")):
            types = {"booking"}
        elif any(term in normalized for term in ("message", "reply", "send it", "chat")):
            types = {"whatsapp"}
        else:
            types = set()
        return [item for item in self._contexts if not types or item.task_type in types]

    def resolve(self, text: str) -> TaskContext | None:
        compatible = self.compatible_for_reference(text)
        if not compatible:
            return None
        compatible.sort(key=lambda item: item.last_interaction_time, reverse=True)
        return compatible[0]

    def _save(self) -> None:
        if self.memory is not None:
            self.memory.remember("task_contexts", [asdict(item) for item in self._contexts])

    def _load(self) -> None:
        if self.memory is None:
            return
        for payload in self.memory.recall("task_contexts", []) or []:
            if not isinstance(payload, dict):
                continue
            data = dict(payload)
            task_type = str(data.pop("task_type", ""))
            original = str(data.pop("original_request", ""))
            cls = _CONTEXT_TYPES.get(task_type)
            try:
                context = cls(original, **data) if cls else TaskContext(task_type, original, **data)
            except TypeError:
                continue
            self._contexts.append(context)
        self._contexts.sort(key=lambda item: item.last_interaction_time, reverse=True)

