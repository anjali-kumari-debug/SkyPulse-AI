import asyncio
import json
import threading
import time
from pathlib import Path

import pytest

from skypulse.errors import EmergencyStopError, StageTimeoutError
from skypulse.state import StopLatch, run_guarded
from skypulse.trace import Stage, Trace


async def test_stop_from_another_thread_interrupts_work() -> None:
    latch = StopLatch()
    threading.Timer(0.05, latch.trigger, ["test"]).start()
    start = time.perf_counter()
    with pytest.raises(EmergencyStopError, match="test"):
        await run_guarded(asyncio.sleep(10), latch, 10, "Work")
    assert time.perf_counter() - start < 1


async def test_stop_prevents_new_work_until_reset() -> None:
    latch = StopLatch()
    latch.trigger("first")
    latch.trigger("second")
    assert latch.reason == "first"
    with pytest.raises(EmergencyStopError):
        await run_guarded(asyncio.sleep(0), latch, 1, "Work")
    latch.reset()
    await run_guarded(asyncio.sleep(0), latch, 1, "Work")


async def test_stop_wins_over_a_simultaneous_result() -> None:
    latch = StopLatch()

    async def finish_and_stop() -> str:
        latch.trigger("same moment")
        return "done"

    with pytest.raises(EmergencyStopError):
        await run_guarded(finish_and_stop(), latch, 1, "Work")


async def test_timeout_cancels_the_work() -> None:
    cancelled = asyncio.Event()

    async def work() -> None:
        try:
            await asyncio.sleep(10)
        finally:
            cancelled.set()

    with pytest.raises(StageTimeoutError, match=r"The model took longer than 0.02 s"):
        await run_guarded(work(), StopLatch(), 0.02, "The model")
    assert cancelled.is_set()


async def test_work_that_ignores_cancellation_cannot_block_the_stop() -> None:
    release = asyncio.Event()

    async def stubborn() -> None:
        while not release.is_set():
            try:
                await release.wait()
            except asyncio.CancelledError:
                continue

    start = time.perf_counter()
    with pytest.raises(StageTimeoutError):
        await run_guarded(stubborn(), StopLatch(), 0.02, "Work")
    assert time.perf_counter() - start < 2
    release.set()


def test_trace_records_failures_and_writes_jsonl(tmp_path: Path) -> None:
    trace = Trace()
    with trace.stage(1, Stage.CAPTURE):
        pass
    with pytest.raises(RuntimeError), trace.stage(1, Stage.EXECUTE):
        raise RuntimeError
    trace.end_ns = time.perf_counter_ns()
    assert [r.ok for r in trace.stages] == [True, False]
    assert trace.first_action_ms is None
    path = tmp_path / "new" / "trace.jsonl"
    trace.append_to(path, mode="sequential")
    trace.append_to(path, mode="sequential")
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert [line["type"] for line in lines] == ["stage", "stage", "run"] * 2
    assert lines[0]["duration_ms"] >= 0
    assert lines[2]["mode"] == "sequential"
