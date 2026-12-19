"""Bounded dashboard projection. Only the current preview and voice fields carry content."""

import base64
import itertools
import json
from collections import deque
from dataclasses import asdict, dataclass
from io import BytesIO
from math import isfinite
from pathlib import Path
from time import perf_counter_ns

from PIL import Image

from skypulse.agents.sequential import SequentialAgent
from skypulse.models import Frame
from skypulse.session import AgentSession
from skypulse.trace import Event, EventRecord

ROOT = Path(__file__).resolve().parents[2]


# Spoken tasks in the comparison. Idle trials and cold starts are left out.
TASKS = {
    "click": "Single click",
    "click_type": "Type, then click",
    "scroll_select": "Scroll, then select",
    "multi_step": "Four steps",
    "moving": "Button moves during inference",
    "correction": "Correction after 0.45 s",
    "late_correction": "Correction after 0.9 s",
    "busy_screen": "Busy screen, slow model",
}
PILOT_TASKS = {
    "click": "Click Search",
    "type": "Type in a field",
    "scroll": "Scroll down",
    "correction": "Correct Save to Cancel",
    "moving": "Button moves during inference",
}


def _result(
    model: str, task: str, mode: object, success: object, first_ms: object, calls: object
) -> dict[str, object]:
    if mode not in ("sequential", "concurrent") or type(success) is not bool:
        raise ValueError
    if type(calls) is not int or calls < 0:
        raise ValueError
    if success and not (isinstance(first_ms, int | float) and isfinite(first_ms)):
        raise ValueError
    # A failed trial may have acted on the wrong thing, so its time would mislead.
    return {
        "model": model,
        "task": task,
        "mode": mode,
        "success": success,
        "first_action_ms": first_ms if success else None,
        "calls": calls,
    }


def _rows(path: Path) -> list[dict[str, object]]:
    try:
        with path.open(encoding="utf-8") as file:
            return [json.loads(line) for line in file]
    except FileNotFoundError:
        return []


def benchmarks(folder: Path = ROOT / "benchmarks/results") -> dict[str, object]:
    """The two result sets of docs/BENCHMARK_REPORT.md, as labels and numbers only."""
    rows = []
    try:
        for d in _rows(folder / "compare_simulated/trials.jsonl"):
            if d["start"] == "warm" and d["scenario"] != "idle":
                task = TASKS[str(d["scenario"])]
                rows.append(
                    _result(
                        "simulated",
                        task,
                        d["mode"],
                        d["success"],
                        d["end_to_visible_ms"],
                        d["calls"],
                    )
                )
        for d in _rows(folder / "paired_groq.jsonl"):
            task = PILOT_TASKS[str(d["case"])]
            success = d["acted_correctly"] and d["completed"]
            rows.append(
                _result("groq", task, d["mode"], success, d["speech_to_action_ms"], d["calls"])
            )
    except (KeyError, TypeError, ValueError, OSError, OverflowError):
        return {"rows": [], "error": "Could not read the recorded benchmark files."}
    order = [*TASKS.values(), *PILOT_TASKS.values()]
    return {"rows": sorted(rows, key=lambda r: order.index(str(r["task"])))}


def encode_preview(frame: Frame) -> str:
    image = Image.frombytes("RGB", (frame.width, frame.height), frame.pixels)
    image.thumbnail((1100, 800))
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


@dataclass
class ActionRow:
    id: str
    version: int
    kind: str
    status: str = "pending"
    reason: str = ""
    latency: float | None = None


class Telemetry:
    def __init__(self) -> None:
        self.started = perf_counter_ns()
        self.events: deque[dict[str, object]] = deque(maxlen=100)
        self.actions: deque[ActionRow] = deque(maxlen=60)
        self.requests = 0
        self.dropped = 0
        self.fps: float | None = None
        self.elapsed = 0.0
        self.stages: dict[str, float] = {}
        self._cursor: EventRecord | None = None
        self._timings: dict[str, dict[Event, int]] = {}
        self._pending: dict[str, ActionRow] = {}
        self._offset = 0
        self._last_sample = 0
        self._samples: deque[list[float | int | None]] = deque(maxlen=40)

    def log(
        self, name: str, detail: str = "", version: int | None = None, at: int | None = None
    ) -> None:
        self.events.appendleft(
            {
                "ms": ((at or perf_counter_ns()) - self.started) / 1e6,
                "event": name,
                "detail": detail,
                "version": version,
            }
        )

    def _resolve(self, key: str, reason: str) -> None:
        action = self._pending.pop(key)
        action.status = (
            "unknown" if Event.ACTION_STARTED in self._timings.get(key, {}) else "rejected"
        )
        action.reason = reason

    def consume(self, record: EventRecord) -> None:
        event, version, key = record.event, record.intent_version, record.request_id
        self.log(event, record.detail or record.kind, version, record.at_ns)
        if event is Event.INTENT_FINISHED:
            for pending, row in list(self._pending.items()):
                if row.version == version:
                    self._resolve(pending, record.detail)
        if key is None:
            return
        if event is Event.REQUEST_STARTED:
            self.requests += 1
            self._timings[key] = {}
            if len(self._timings) > 100:
                del self._timings[next(iter(self._timings))]
        timing = self._timings.get(key, {})
        timing[event] = record.at_ns
        # An interrupted intent can finish before the executor records its final verdict.
        # Update that same row instead of counting a second action.
        if (
            event in (Event.ACTION_REJECTED, Event.ACTION_INTERRUPTED, Event.ACTION_FINISHED)
            and key not in self._pending
        ):
            existing = next(
                (row for row in self.actions if row.id == (record.action_id or key)), None
            )
            if existing:
                self._pending[key] = existing
        if event in (Event.ACTION_QUEUED, Event.ACTION_REJECTED) and key not in self._pending:
            row = ActionRow(record.action_id or key, version, record.kind)
            self.actions.appendleft(row)
            self._pending[key] = row
        if key not in self._pending:
            return
        if event in (Event.ACTION_REJECTED, Event.ACTION_INTERRUPTED):
            self._resolve(key, record.detail or "interrupted")
        if event is Event.ACTION_FINISHED:
            row = self._pending.pop(key)
            row.status = "executed"
            row.reason = ""
            stages = [
                Event.REQUEST_STARTED,
                Event.FIRST_COMMAND,
                Event.ACTION_QUEUED,
                Event.ACTION_STARTED,
                Event.ACTION_FINISHED,
            ]
            if all(s in timing for s in stages):
                durations = [(timing[b] - timing[a]) / 1e6 for a, b in itertools.pairwise(stages)]
                self.stages = dict(
                    zip(
                        ("Inference", "Preparation", "Queue & checks", "Execution"),
                        durations,
                        strict=True,
                    )
                )
                row.latency = sum(durations)

    def sample(self, session: AgentSession) -> Frame | None:
        agent = session.agent
        new = []
        for record in reversed(agent.events.records):
            if record is self._cursor:
                break
            new.append(record)
        for record in reversed(new):
            self.consume(record)
            self._cursor = record
        now = perf_counter_ns()
        if isinstance(agent, SequentialAgent):
            frame = agent.preview
            # Baseline grabs on demand. Count actual captures in the last second.
            self.fps = sum(t > now - 1_000_000_000 for t in agent.capture_times)
        else:
            assert session.observer
            observer = session.observer
            metrics = observer.metrics()
            self.fps = metrics.actual_fps
            self.dropped = self._offset + metrics.overwritten + metrics.missed_ticks
            frame = observer.peek()
        self.elapsed = (now - self.started) / 1e6
        if now - self._last_sample >= 500_000_000:
            self._last_sample = now
            self._samples.append(
                [
                    self.fps,
                    self.dropped,
                    self.requests,
                    sum(self.stages.values()) if self.stages else None,
                ]
            )
        return frame

    def finish(self, reason: str) -> None:
        for key in list(self._pending):
            self._resolve(key, reason)
        self._offset = self.dropped
        self.fps = None
        self._cursor = None
        self._timings.clear()
        self.log(reason)

    def snapshot(self) -> dict[str, object]:
        return {
            "elapsed": self.elapsed,
            "requests": self.requests,
            "dropped": self.dropped,
            "fps": self.fps,
            "stages": self.stages,
            "samples": list(self._samples),
            "events": list(self.events),
            "actions": [asdict(a) for a in self.actions],
        }
