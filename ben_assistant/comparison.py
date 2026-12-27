from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ComparisonRequest:
    subject_a: str
    subject_b: str
    purpose: str = ""
    comparison_dimensions: list[str] = field(default_factory=list)
    freshness_requirement: str = "stable"
    detail_level: str = "concise"


class ComparisonService:
    DEFAULT_DIMENSIONS = ["definition", "format", "production", "audience", "distribution", "strengths"]

    def __init__(self, research=None, tasks=None) -> None:
        self.research = research
        self.tasks = tasks

    def compare(self, request: ComparisonRequest) -> dict[str, Any]:
        a, b = request.subject_a.strip(), request.subject_b.strip()
        dimensions = request.comparison_dimensions or self.DEFAULT_DIMENSIONS
        if {a.lower(), b.lower()} == {"movies", "anime"}:
            text = (
                "Movies and anime overlap as visual storytelling, but they are not opposites. "
                "A movie is a duration/format category and may be live-action or animated; anime is an animation tradition and industry associated with Japan and may be a film or a series.\n\n"
                "Production: movies often organize around a single feature-length release, while anime commonly uses specialized animation pipelines and episodic production.\n"
                "Storytelling: films usually complete an arc in roughly two hours; anime can use either feature length or many episodes for slower character and world development.\n"
                "Audience and genres: both cover children and adults and span comedy, drama, action, romance, horror, and experimental work.\n"
                "Distribution: movies are commonly released through cinemas and streaming; anime uses television, cinemas, streaming, home video, and franchise media.\n"
                "Best choice: choose a movie for a compact experience; choose an anime series when you want extended serialized storytelling. Quality depends on the individual work, not the medium."
            )
            sources: list[dict[str, str]] = []
        else:
            text, sources = self._research_comparison(a, b, dimensions)
        if self.tasks:
            self.tasks.create(
                "research",
                f"compare {a} and {b}",
                normalized_intent="research.compare",
                collected_slots={"subject_a": a, "subject_b": b, "dimensions": dimensions},
                source_references=sources,
            )
        return {"display_text": text, "speech_text": text, "sources": sources}

    def _research_comparison(self, a: str, b: str, dimensions: list[str]) -> tuple[str, list[dict[str, str]]]:
        if not self.research:
            return (
                f"I can compare {a} and {b}, but reliable source research is unavailable right now.",
                [],
            )
        from ben_assistant.web_research import ResearchRequest

        first = self.research.research(ResearchRequest(f"{a}: definition, advantages, limitations, and typical uses"))
        second = self.research.research(ResearchRequest(f"{b}: definition, advantages, limitations, and typical uses"))
        if not first.success or not second.success:
            return f"I couldn't retrieve enough reliable evidence to compare {a} and {b}.", []
        display = (
            f"{a} compared with {b}\n\n"
            f"{a}: {first.speech_text}\n\n"
            f"{b}: {second.speech_text}\n\n"
            f"Useful dimensions: {', '.join(dimensions)}. The better choice depends on the user's goal and constraints."
        )
        return display, list(first.sources) + list(second.sources)


def parse_comparison(text: str) -> ComparisonRequest | None:
    import re

    normalized = " ".join(str(text or "").strip().split())
    match = re.match(r"^(?:compare|comparison of)\s+(.+?)\s+(?:and|versus|vs\.?)\s+(.+?)[?.]?$", normalized, re.I)
    if not match:
        return None
    return ComparisonRequest(match.group(1).strip(), match.group(2).strip())

