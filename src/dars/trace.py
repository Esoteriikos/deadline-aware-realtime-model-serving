"""Records of where each millisecond went.

A :class:`StageRecord` is written for every unit of work the scheduler
handles: when it was submitted, when it first ran, when it produced its first
output, when it ended, and whether it beat its deadline. Events carry
everything else worth timestamping (speech detected, barge-in, safe stop).
The whole trace serialises to JSON so a session can be inspected later or
rendered by the viewer.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

Outcome = Literal["pending", "done", "cancelled", "rejected", "failed"]


@dataclass
class StageRecord:
    request_id: str
    session_id: str
    stage: str
    resource: str
    submitted: float
    deadline: float
    budget: float | None = None
    started: float | None = None
    first_output: float | None = None
    ended: float | None = None
    steps: int = 0
    preemptions: int = 0
    outcome: Outcome = "pending"
    met: bool | None = None
    detail: dict[str, Any] = field(default_factory=dict)

    @property
    def wait(self) -> float | None:
        """Seconds between submission and first run."""
        if self.started is None:
            return None
        return self.started - self.submitted

    @property
    def duration(self) -> float | None:
        if self.started is None or self.ended is None:
            return None
        return self.ended - self.started

    @property
    def time_to_first_output(self) -> float | None:
        if self.first_output is None:
            return None
        return self.first_output - self.submitted

    def finish(self, now: float, outcome: Outcome) -> None:
        self.ended = now
        self.outcome = outcome
        if outcome == "done":
            self.met = now <= self.deadline
        elif outcome == "rejected":
            self.met = False
        else:
            self.met = None


@dataclass
class Event:
    t: float
    session_id: str
    kind: str
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class Trace:
    records: list[StageRecord] = field(default_factory=list)
    events: list[Event] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def add_record(self, record: StageRecord) -> None:
        self.records.append(record)

    def event(self, t: float, session_id: str, kind: str, **detail: Any) -> Event:
        ev = Event(t=t, session_id=session_id, kind=kind, detail=detail)
        self.events.append(ev)
        return ev

    def for_session(self, session_id: str) -> Trace:
        return Trace(
            records=[r for r in self.records if r.session_id == session_id],
            events=[e for e in self.events if e.session_id == session_id],
            meta=dict(self.meta),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "meta": self.meta,
            "records": [asdict(r) for r in self.records],
            "events": [asdict(e) for e in self.events],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Trace:
        return cls(
            records=[StageRecord(**r) for r in data.get("records", [])],
            events=[Event(**e) for e in data.get("events", [])],
            meta=dict(data.get("meta", {})),
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Trace:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def summary(self) -> dict[str, Any]:
        """Counts and timing percentiles per stage, in milliseconds."""
        out: dict[str, Any] = {}
        stages = sorted({r.stage for r in self.records})
        for stage in stages:
            rs = [r for r in self.records if r.stage == stage]
            done = [r for r in rs if r.outcome == "done"]
            out[stage] = {
                "count": len(rs),
                "done": len(done),
                "cancelled": sum(r.outcome == "cancelled" for r in rs),
                "rejected": sum(r.outcome == "rejected" for r in rs),
                "failed": sum(r.outcome == "failed" for r in rs),
                "missed": sum(r.met is False for r in rs),
                "wait_ms": _percentiles([r.wait for r in done]),
                "first_output_ms": _percentiles([r.time_to_first_output for r in done]),
                "duration_ms": _percentiles([r.duration for r in done]),
            }
        return out


def _percentiles(values: list[float | None]) -> dict[str, float] | None:
    xs = sorted(v * 1000.0 for v in values if v is not None)
    if not xs:
        return None

    def pct(p: float) -> float:
        if len(xs) == 1:
            return xs[0]
        k = (len(xs) - 1) * p
        lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
        return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)

    return {"p50": round(pct(0.5), 2), "p95": round(pct(0.95), 2), "max": round(xs[-1], 2)}
