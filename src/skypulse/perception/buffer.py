"""Holds only the newest frame. Safe to use from any thread and any event loop."""

import asyncio
import threading

from skypulse.errors import ProviderError
from skypulse.models import Frame


class LatestFrameBuffer:
    """Capacity one. Publishing replaces the old frame and never waits for a reader.

    Frames are immutable, so a reader keeps a consistent image after it has been replaced.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._frame: Frame | None = None
        self._read = False
        self._closed: str | None = None
        self._waiters: set[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = set()
        self._close_waiters: set[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = set()
        self._published = 0
        self._overwritten = 0

    def publish(self, frame: Frame) -> None:
        with self._lock:
            if self._closed is not None:
                return
            if self._frame is not None:
                if frame.frame_id <= self._frame.frame_id:
                    raise ValueError("frame IDs must increase")
                if not self._read:
                    self._overwritten += 1
            self._frame, self._read = frame, False
            self._published += 1
            self._wake()

    def peek(self) -> Frame | None:
        """Preview without counting the frame as consumed by inference."""
        with self._lock:
            return self._frame

    def latest(self) -> Frame | None:
        """The newest frame, without waiting. Reading does not remove it."""
        with self._lock:
            self._read = self._frame is not None
            return self._frame

    async def wait_newer(self, after_id: int = 0) -> Frame:
        """Wait for a frame newer than ``after_id`` and return the newest available."""
        while True:
            waiter = (asyncio.get_running_loop(), asyncio.Event())
            with self._lock:
                if self._closed is not None:
                    raise ProviderError(self._closed)
                if self._frame is not None and self._frame.frame_id > after_id:
                    self._read = True
                    return self._frame
                self._waiters.add(waiter)
            try:
                await waiter[1].wait()
            finally:
                with self._lock:
                    self._waiters.discard(waiter)

    async def wait_closed(self) -> str:
        """Watch for capture failure without reading frames or waking on publications."""
        waiter = (asyncio.get_running_loop(), asyncio.Event())
        with self._lock:
            if self._closed is not None:
                return self._closed
            self._close_waiters.add(waiter)
        try:
            await waiter[1].wait()
            with self._lock:
                assert self._closed is not None
                return self._closed
        finally:
            with self._lock:
                self._close_waiters.discard(waiter)

    def close(self, reason: str = "Screen observation has stopped") -> None:
        """Drop the frame and fail current and future waits."""
        with self._lock:
            if self._closed is None:
                self._closed = reason
            self._frame = None
            self._waiters.update(self._close_waiters)
            self._close_waiters.clear()
            self._wake()

    def counts(self) -> tuple[int, int]:
        """Frames published, and frames replaced before anyone read them."""
        with self._lock:
            return self._published, self._overwritten

    def _wake(self) -> None:
        # Each waiter is notified once and forgotten, so a busy event loop never
        # accumulates more than one callback per waiter however fast frames arrive.
        for loop, event in self._waiters:
            if not loop.is_closed():
                loop.call_soon_threadsafe(event.set)
        self._waiters.clear()
