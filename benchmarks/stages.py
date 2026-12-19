"""Where the time goes in one spoken command, for either mode.

    uv run python -m benchmarks.stages RESULTS.jsonl
    uv run python -m benchmarks.stages BEFORE.jsonl AFTER.jsonl

Files come from benchmarks.paired. All times are in ms after the true end of speech. Stages of
concurrent mode overlap, so they cannot simply be added up.
"""

import argparse
import asyncio
import json
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from skypulse.agents.sequential import SequentialAgent
from skypulse.perception.intent import IntentStore
from skypulse.perception.listener import VoiceListener
from skypulse.providers.browser import BrowserSession
from skypulse.session import AgentSession
from skypulse.trace import Event, Stage

# Two animation frames after the input event, its effect has been drawn.
WATCH_PAGE = """() => {
  window.painted = null;
  for (const kind of ["click", "input", "scroll"])
    document.addEventListener(kind, () => requestAnimationFrame(() => requestAnimationFrame(
      () => { window.painted ??= performance.now(); })), true);
}"""

MOMENTS = {  # Moment: what finishes then
    "final_text": "Speech recognition finished",
    "committed": "Instruction committed",
    "request": "Final model request started",
    "command": "Complete, valid action received",
    "released": "Quiet period over and instruction committed",
    "started": "Action sent to the desktop",
    "finished": "Action finished",
    "painted": "Effect drawn on the page",
}
STAGES = {
    "recognition": "Speech recognition",
    "scheduling": "Intent scheduling",
    "capture": "Screen capture",
    "prepare": "Image and prompt preparation",
    "provider_prepare": "Provider preparation",
    "first_token": "Model: first token",
    "first_action": "Model: first valid action",
    "waiting": "Waiting for permission to act",
    "checks": "Action checks",
    "execute": "Desktop execution",
    "visible": "Action sent until visible",
}


@dataclass
class Probe:
    """Collects what the session itself does not record. Reads only; changes nothing."""

    store: IntentStore
    page: BrowserSession
    calls: list[list[int]] = field(default_factory=list)  # Request start, first chunk
    history: list[tuple[int, bool, int, str]] = field(default_factory=list)
    clock_ns: int = 0  # Page time zero on our clock

    async def open(self) -> asyncio.Task[None]:
        await self.page.page.evaluate(WATCH_PAGE)
        best = float("inf")
        for _ in range(10):
            before = perf_counter_ns()
            now_ms = await self.page.page.evaluate("performance.now()")
            after = perf_counter_ns()
            if after - before < best:
                best = after - before
                self.clock_ns = (before + after) // 2 - int(now_ms * 1e6)
        return asyncio.create_task(self._watch())

    async def _watch(self) -> None:
        revision = -1
        while True:
            revision = await self.store.wait_change(revision)
            intent = self.store.current
            version, status = (intent.version, str(intent.status)) if intent else (0, "")
            held = self.store._audio_hold
            self.history.append((perf_counter_ns(), held, version, status))

    async def result(
        self, session: AgentSession, listener: VoiceListener, speech_end: int
    ) -> dict[str, float]:
        """Milliseconds. ``at_`` marks a moment after the end of speech; others are durations."""
        records = list(session.agent.events.records)
        started = next((r for r in records if r.event is Event.ACTION_STARTED), None)
        if started is None:
            return {}
        version, request_id = started.intent_version, started.request_id

        def at(event: Event) -> int:
            return next(
                r.at_ns
                for r in records
                if r.event is event and r.intent_version == version and r.request_id == request_id
            )

        sequential = isinstance(session.agent, SequentialAgent)
        ready = next(
            r.at_ns
            for r in records
            if r.event is Event.INTENT_READY and r.intent_version == version
        )
        request, command, queued = (
            at(Event.REQUEST_STARTED),
            at(Event.FIRST_COMMAND),
            at(Event.ACTION_QUEUED),
        )
        # The last time the hold ended before the action, and the commit.
        before = [h for h in self.history if h[0] <= started.at_ns]
        held = [i for i, h in enumerate(before) if h[1]]
        hold_end = before[held[-1] + 1][0] if held and held[-1] + 1 < len(before) else speech_end
        states = [h for h in self.history if h[2] == version]
        committed = next(h[0] for h in states if h[3] in {"committed", "executing"})
        usable = next((h[0] for h in states if h[3] == "stable"), committed)
        if sequential:
            usable = max(committed, hold_end)
        released = max(committed, hold_end)
        painted_ms = await self.page.page.evaluate("window.painted")
        painted = self.clock_ns + int(painted_ms * 1e6) if painted_ms else None
        chunks = [c for c in self.calls if len(c) > 1 and c[0] <= command]
        texts = [t.final_ns for t in listener.timings if t.final_ns <= started.at_ns]

        def since(ns: int) -> float:
            return (ns - speech_end) / 1e6

        result = {
            "at_final_text": since(texts[-1]),
            "at_committed": since(committed),
            "at_request": since(request),
            "at_command": since(command),
            "at_released": since(released),
            "at_started": since(started.at_ns),
            "at_finished": since(at(Event.ACTION_FINISHED)),
            "recognition": since(texts[-1]),
            "scheduling": max(0.0, (ready - usable) / 1e6),
            "first_token": (chunks[-1][1] - chunks[-1][0]) / 1e6,
            "first_action": (command - request) / 1e6,
            "waiting": max(0.0, (released - queued) / 1e6),
            "checks": (started.at_ns - max(released, queued)) / 1e6,
            "execute": (at(Event.ACTION_FINISHED) - started.at_ns) / 1e6,
        }
        if started.attempt == 1:  # Otherwise this would include the earlier attempts.
            result["prepare"] = (request - ready) / 1e6
        if painted:
            result |= {"at_painted": since(painted), "visible": (painted - started.at_ns) / 1e6}
        if isinstance(session.agent, SequentialAgent):
            runs = [r for r in session.results.values() if hasattr(r, "trace") and r.steps]
            stages = {s.stage: s.duration_ms for s in runs[-1].trace.stages if s.step == 1}
            result |= {"capture": stages[Stage.CAPTURE], "prepare": stages[Stage.PREPARE]}
        return result


def load(path: Path) -> list[dict[str, object]]:
    return [json.loads(x) for x in path.read_text().splitlines()]


def values(rows: list[dict[str, object]], mode: str, name: str) -> list[float]:
    found = []
    for row in rows:
        stages = row.get("stages")
        if row["mode"] == mode and row["acted_correctly"] and isinstance(stages, dict):
            if name in stages:
                found.append(float(stages[name]))
    return found


def report(rows: list[dict[str, object]]) -> None:
    for mode in ("sequential", "concurrent"):
        count = len(values(rows, mode, "at_started"))
        if not count:
            continue
        print(f"\n{mode} ({count} correct trials)\n{'':<46}{'median ms':>10}{'p95':>8}")
        for prefix, names in (("at_", MOMENTS), ("", STAGES)):
            for name, label in names.items():
                if found := values(rows, mode, prefix + name):
                    p50, p95 = np.percentile(found, [50, 95])
                    print(f"{label:<46}{p50:>10.1f}{p95:>8.1f}")
            print()
        limits = ["quiet period" if wait > 0 else "model" for wait in values(rows, mode, "waiting")]
        if mode == "concurrent":
            print(f"Last to finish: quiet period {limits.count('quiet period')}/{count}")


def compare(before: list[dict[str, object]], after: list[dict[str, object]]) -> None:
    """Only trials that were right in both files, matched by round, case and mode."""
    keys = [
        {(r["round"], r["case"], r["mode"]): r for r in rows if r["acted_correctly"]}
        for rows in (before, after)
    ]
    for mode in ("sequential", "concurrent"):
        shared = [k for k in keys[0] if k in keys[1] and k[2] == mode]
        if not shared:
            continue
        times = [np.array([float(str(k[i]["speech_to_action_ms"])) for i in shared]) for k in keys]
        rng = np.random.default_rng(1)
        saved = times[0] - times[1]
        draws = np.median(rng.choice(saved, (5000, len(saved))), axis=1)
        low, high = np.percentile(draws, [2.5, 97.5])
        calls = [sum(int(str(k[i]["calls"])) for i in shared) for k in keys]
        print(
            f"{mode:<11} pairs {len(shared):>3}   median {np.median(times[0]):.0f} -> "
            f"{np.median(times[1]):.0f} ms   p95 {np.percentile(times[0], 95):.0f} -> "
            f"{np.percentile(times[1], 95):.0f}   median saving {np.median(saved):+.0f} ms "
            f"(95% interval {low:+.0f} to {high:+.0f})   under 1 s {int((times[0] < 1000).sum())}"
            f" -> {int((times[1] < 1000).sum())}   calls {calls[0]} -> {calls[1]}"
        )
    modes = {r["mode"] for r in before} & {r["mode"] for r in after}
    for label, rows in (("before", before), ("after", after)):
        rows = [r for r in rows if r["mode"] in modes]
        passed = sum(bool(r["acted_correctly"] and r["completed"]) for r in rows)
        print(f"passed {label}: {passed}/{len(rows)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    paths = parser.parse_args().files
    report(load(paths[-1]))
    for first, second in pairwise(paths):
        print(f"\n{first.name} -> {second.name}")
        compare(load(first), load(second))
