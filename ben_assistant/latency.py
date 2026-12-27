from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, field


@dataclass
class LatencyTrace:
    started_at: float = field(default_factory=time.monotonic)
    marks: dict[str, float] = field(default_factory=dict)

    def mark(self, name: str) -> None:
        self.marks[name] = time.monotonic()

    def elapsed_ms(self, start: str | None = None, end: str | None = None) -> float:
        start_time = self.marks.get(start, self.started_at) if start else self.started_at
        end_time = self.marks.get(end, time.monotonic()) if end else time.monotonic()
        return max(0.0, (end_time - start_time) * 1000.0)


def latency_percentiles(samples_ms: list[float]) -> dict[str, float]:
    if not samples_ms:
        return {"p50_ms": 0.0, "p95_ms": 0.0}
    ordered = sorted(samples_ms)
    p95_index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * 0.95)))
    return {"p50_ms": statistics.median(ordered), "p95_ms": ordered[p95_index]}

