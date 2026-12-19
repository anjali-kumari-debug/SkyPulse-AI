"""Emergency stop, and the helper that makes every stage obey it."""

import asyncio
import threading
from collections.abc import Coroutine
from typing import Any

from skypulse.errors import EmergencyStopError, ProviderError, StageTimeoutError


class StopLatch:
    """Once triggered, stays triggered until ``reset``. Safe to trigger from any thread."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._waiters: set[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = set()
        self.reason: str | None = None

    @property
    def is_set(self) -> bool:
        return self.reason is not None

    def trigger(self, reason: str) -> None:
        with self._lock:
            if self.reason is None:
                self.reason = reason
            for loop, event in self._waiters:
                if not loop.is_closed():
                    loop.call_soon_threadsafe(event.set)

    def reset(self) -> None:
        with self._lock:
            self.reason = None

    def check(self) -> None:
        if self.reason is not None:
            raise EmergencyStopError(f"Emergency stop: {self.reason}")

    async def wait(self) -> None:
        waiter = (asyncio.get_running_loop(), asyncio.Event())
        with self._lock:
            if self.is_set:
                return
            self._waiters.add(waiter)
        try:
            await waiter[1].wait()
        finally:
            with self._lock:
                self._waiters.discard(waiter)


async def run_guarded[T](
    work: Coroutine[Any, Any, T],
    latch: StopLatch,
    timeout_s: float,
    what: str,
    *,
    stop_if_stuck: bool = False,
) -> T:
    """Run ``work``, abandoning it on emergency stop or timeout.

    A stop wins even if the work finished at the same moment.
    """
    if latch.is_set:
        work.close()
        latch.check()
    task = asyncio.create_task(work)
    stop = asyncio.create_task(latch.wait())
    try:
        done, _ = await asyncio.wait(
            {task, stop}, timeout=timeout_s, return_when=asyncio.FIRST_COMPLETED
        )
        latch.check()
        if task not in done:
            raise StageTimeoutError(f"{what} took longer than {timeout_s:g} s")
        if task.cancelled():
            raise ProviderError(f"{what} was cancelled by the provider")
        return task.result()
    finally:
        task.cancel()
        stop.cancel()
        # Let cancellation clean up, but never let a stuck task block the stop.
        _, pending = await asyncio.wait({task, stop}, timeout=1)
        if stop_if_stuck and task in pending:
            latch.trigger("The previous action did not stop")
        # Consume late provider failures too, without waiting for stuck tasks.
        for item in (task, stop):
            item.add_done_callback(lambda done: None if done.cancelled() else done.exception())
