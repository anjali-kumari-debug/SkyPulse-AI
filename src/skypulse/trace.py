"""Per-stage timing from one monotonic, high-resolution clock.

Records hold no instructions, labels, typed text or images.
"""

import json
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from time import perf_counter_ns
from uuid import UUID, uuid4

from skypulse.models import ActionEnvelope


class Stage(StrEnum):
    CAPTURE = "capture"
    PREPARE = "prepare"
    MODEL = "model"  # Request sent until the complete response has arrived.
    VALIDATE = "validate"
    CONFIRM = "confirm"  # Waiting for a person. Present only for sensitive actions.
    EXECUTE = "execute"
    OBSERVE = "observe"  # Includes the configured settling delay.


@dataclass
class StageRecord:
    step: int
    stage: Stage
    start_ns: int
    end_ns: int = 0
    ok: bool = False

    @property
    def duration_ms(self) -> float:
        return (self.end_ns - self.start_ns) / 1e6


@dataclass
class Trace:
    run_id: str = field(default_factory=lambda: uuid4().hex)
    started_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())  # Label only.
    start_ns: int = field(default_factory=perf_counter_ns)
    end_ns: int = 0
    stages: list[StageRecord] = field(default_factory=list)

    @contextmanager
    def stage(self, step: int, stage: Stage) -> Iterator[None]:
        record = StageRecord(step, stage, perf_counter_ns())
        self.stages.append(record)
        try:
            yield
            record.ok = True
        finally:
            record.end_ns = perf_counter_ns()

    @property
    def first_action_ms(self) -> float | None:
        """Run start until the first action was issued. Excludes nothing, even confirmation."""
        for record in self.stages:
            if record.stage is Stage.EXECUTE and record.ok:
                return (record.end_ns - self.start_ns) / 1e6
        return None

    @property
    def total_ms(self) -> float:
        return (self.end_ns - self.start_ns) / 1e6

    def append_to(self, path: Path, **labels: object) -> None:
        """Write one JSON line per stage, then one for the run. Call after the run ends."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as file:
            for record in self.stages:
                entry = {"type": "stage", "run_id": self.run_id, **asdict(record)}
                file.write(json.dumps({**entry, "duration_ms": record.duration_ms}) + "\n")
            summary = {
                "type": "run",
                "run_id": self.run_id,
                "started_at": self.started_at,
                "start_ns": self.start_ns,
                "end_ns": self.end_ns,
                "first_action_ms": self.first_action_ms,
                "total_ms": self.total_ms,
                **labels,
            }
            file.write(json.dumps(summary, default=str) + "\n")


class Event(StrEnum):
    """Moments in concurrent mode, where stages overlap and cannot be simple durations."""

    INTENT_READY = "intent_ready"
    REQUEST_STARTED = "request_started"
    FIRST_CHUNK = "first_chunk"
    FIRST_COMMAND = "first_command"  # A complete, valid action, perhaps before the stream ends.
    RESPONSE_COMPLETED = "response_completed"
    REQUEST_CANCELLED = "request_cancelled"
    REQUEST_DISCARDED = "request_discarded"  # Answered after it was no longer wanted.
    REQUEST_FAILED = "request_failed"
    ACTION_QUEUED = "action_queued"
    ACTION_REJECTED = "action_rejected"
    ACTION_STARTED = "action_started"
    ACTION_FINISHED = "action_finished"
    ACTION_INTERRUPTED = "action_interrupted"
    INTENT_FINISHED = "intent_finished"


@dataclass(frozen=True)
class RequestInfo:
    """Identifies one model request."""

    intent_version: int
    frame_id: int
    step: int
    attempt: int
    speculative: bool  # Started before the user's speech was final.
    captured_at_ns: int
    request_id: UUID = field(default_factory=uuid4)


@dataclass(frozen=True)
class EventRecord:
    at_ns: int
    event: Event
    intent_version: int
    request_id: str | None = None
    action_id: str | None = None
    frame_id: int | None = None
    captured_at_ns: int | None = None  # Frame used for this request.
    created_at_ns: int | None = None  # Proposed action, before queue backpressure.
    expires_at_ns: int | None = None  # Original deadline, before human confirmation time.
    step: int | None = None
    attempt: int | None = None
    speculative: bool | None = None
    kind: str = ""
    detail: str = ""  # A status or error type, never user content.


class EventLog:
    """Bounded, so a long session cannot grow without limit."""

    def __init__(self, limit: int = 5000) -> None:
        self.session_id = uuid4().hex
        self.records: deque[EventRecord] = deque(maxlen=limit)

    def add(
        self,
        event: Event,
        about: RequestInfo | ActionEnvelope | int,
        detail: str = "",
        *,
        kind: str = "",
    ) -> None:
        now = perf_counter_ns()
        if isinstance(about, int):
            record = EventRecord(now, event, about, detail=detail)
        else:
            record = EventRecord(
                now,
                event,
                about.intent_version,
                request_id=str(about.request_id),
                action_id=str(about.action_id) if isinstance(about, ActionEnvelope) else None,
                frame_id=about.frame_id,
                captured_at_ns=about.captured_at_ns if isinstance(about, RequestInfo) else None,
                created_at_ns=about.created_at_ns if isinstance(about, ActionEnvelope) else None,
                expires_at_ns=about.expires_at_ns if isinstance(about, ActionEnvelope) else None,
                step=about.step,
                attempt=about.attempt,
                speculative=about.speculative if isinstance(about, RequestInfo) else None,
                kind=about.action.kind if isinstance(about, ActionEnvelope) else kind,
                detail=detail,
            )
        self.records.append(record)

    def of(self, version: int, event: Event | None = None) -> list[EventRecord]:
        return [
            r
            for r in self.records
            if r.intent_version == version and (event is None or r.event is event)
        ]

    def timeline(self, version: int, start_ns: int) -> dict[str, float]:
        """First occurrence of each event in ms after ``start_ns``. Negative means before it."""
        times: dict[str, float] = {}
        for record in self.of(version):
            times.setdefault(record.event, (record.at_ns - start_ns) / 1e6)
        return times

    def append_to(self, path: Path, **labels: object) -> None:
        """Write one JSON line per event. Call after the session ends."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as file:
            for record in self.records:
                entry = {"type": "event", "session_id": self.session_id, **asdict(record)}
                file.write(json.dumps({**entry, **labels}, default=str) + "\n")
