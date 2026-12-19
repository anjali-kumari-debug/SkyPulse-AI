"""Continuously captures the screen on its own thread and keeps only the latest frame."""

import asyncio
import logging
import threading
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from time import perf_counter, perf_counter_ns
from typing import Self

import numpy as np
import psutil
from PIL import Image

from skypulse.config import Settings
from skypulse.errors import ProviderError
from skypulse.models import Frame, Rect
from skypulse.perception.buffer import LatestFrameBuffer
from skypulse.perception.change import ChangeDetector, thumbnail
from skypulse.perception.source import FrameSource, MssSource, RawImage

logger = logging.getLogger(__name__)

# Deliberately absent from the approved-app list: a raw screen region may show anything.
APP_ID = "macos.screen"
MAX_CONSECUTIVE_ERRORS = 5
SAMPLES = 300  # Recent timings kept for statistics.
JOIN_TIMEOUT_S = 3


@dataclass(frozen=True)
class Timing:
    p50_ms: float
    p95_ms: float
    max_ms: float

    @classmethod
    def of(cls, samples: Iterable[float]) -> Self:
        values = np.fromiter(samples, dtype=float)
        if not values.size:
            return cls(0, 0, 0)
        p50, p95 = np.percentile(values, [50, 95])
        return cls(float(p50), float(p95), float(values.max()))


@dataclass(frozen=True)
class ObserverMetrics:
    target_fps: float
    actual_fps: float  # Over recent captures.
    captured: int
    changed: int  # Published to the buffer.
    unchanged: int
    overwritten: int  # Replaced before anyone read them. Expected with a slow reader.
    missed_ticks: int  # Capture slots skipped because earlier work ran late.
    errors: int
    capture: Timing  # Taking the image.
    processing: Timing  # Change detection, resizing and fingerprinting.
    frame_age_ms: float | None  # Since the latest frame was captured. Grows on a still screen.
    checked_age_ms: float | None  # Since the screen was last confirmed to match that frame.
    memory_mb: float  # Resident memory of the whole process.


def to_frame(
    raw: RawImage, image: Image.Image, frame_id: int, at_ns: int, max_edge: int | None
) -> Frame:
    if max_edge and max(image.size) > max_edge:
        ratio = max_edge / max(image.size)
        size = (max(1, round(image.width * ratio)), max(1, round(image.height * ratio)))
        image = image.resize(size, Image.Resampling.BILINEAR, reducing_gap=2)
    frame = Frame(
        frame_id=frame_id,
        captured_at_ns=at_ns,
        region=raw.region,
        window_id=raw.window_id,
        app_id=raw.app_id or APP_ID,
        width=image.width,
        height=image.height,
        pixels=image.tobytes(),
    )
    _ = frame.fingerprint  # Compute it here, not later on the event loop.
    return frame


class ScreenObserver:
    """Use once: ``async with ScreenObserver(source) as observer``."""

    def __init__(
        self, source: FrameSource, *, fps: float = 15, max_edge: int | None = None
    ) -> None:
        if not 0 < fps <= 30:
            raise ValueError("fps must be above 0 and at most 30")
        self._source = source
        self._fps = fps
        self._max_edge = max_edge
        self._buffer = LatestFrameBuffer()
        self._detector = ChangeDetector()
        self._surface: tuple[str | None, int, Rect, int, int] | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._process = psutil.Process()

        # Written by the capture thread and read by metrics(), under one lock.
        self._lock = threading.Lock()
        self._captured = self._changed = self._missed = self._errors = 0
        self._checked_ns: int | None = None
        self._frame_ns: int | None = None
        self._times: deque[float] = deque(maxlen=SAMPLES)
        self._capture_ms: deque[float] = deque(maxlen=SAMPLES)
        self._process_ms: deque[float] = deque(maxlen=SAMPLES)

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        source = MssSource(settings.observe_monitor, settings.observe_region)
        return cls(source, fps=settings.observe_fps, max_edge=settings.observe_max_edge)

    async def __aenter__(self) -> Self:
        await self.start()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    async def start(self) -> None:
        """Start capturing and return once the first frame is ready."""
        if self._thread:
            raise RuntimeError("a ScreenObserver can be started only once")
        self._thread = threading.Thread(target=self._run, name="screen-observer", daemon=True)
        self._thread.start()
        try:
            await self._buffer.wait_newer()
        except BaseException:
            await self.close()
            raise

    async def close(self) -> None:
        """Stop the thread and release the screen. Safe to call more than once."""
        self._stop.set()
        self._buffer.close()
        self._source.interrupt()
        thread = self._thread
        if thread and thread.is_alive():
            await asyncio.to_thread(thread.join, JOIN_TIMEOUT_S)
            if thread.is_alive():
                logger.error("screen capture did not stop in time")

    def peek(self) -> Frame | None:
        return self._buffer.peek()

    def latest(self) -> Frame | None:
        return self._buffer.latest()

    async def wait_newer(self, after_id: int = 0) -> Frame:
        """Wait for a frame newer than ``after_id``. Raises ProviderError if capture stops."""
        return await self._buffer.wait_newer(after_id)

    async def wait_closed(self) -> str:
        return await self._buffer.wait_closed()

    def metrics(self) -> ObserverMetrics:
        _, overwritten = self._buffer.counts()
        memory = self._process.memory_info().rss / 2**20
        now = perf_counter_ns()
        with self._lock:
            times = self._times
            span = times[-1] - times[0] if len(times) > 1 else 0.0
            return ObserverMetrics(
                target_fps=self._fps,
                actual_fps=(len(times) - 1) / span if span else 0.0,
                captured=self._captured,
                changed=self._changed,
                unchanged=self._captured - self._changed,
                overwritten=overwritten,
                missed_ticks=self._missed,
                errors=self._errors,
                capture=Timing.of(self._capture_ms),
                processing=Timing.of(self._process_ms),
                frame_age_ms=(now - self._frame_ns) / 1e6 if self._frame_ns else None,
                checked_age_ms=(now - self._checked_ns) / 1e6 if self._checked_ns else None,
                memory_mb=memory,
            )

    # Everything below runs on the capture thread.

    def _run(self) -> None:
        reason = "Screen observation has stopped"
        try:
            self._source.open()
            self._capture_until_stopped()
        except ProviderError as error:
            reason = str(error)
        except Exception:
            logger.exception("screen observation failed")
            reason = "Screen observation failed; see the log"
        finally:
            self._buffer.close(reason)
            try:
                self._source.close()
            except Exception:
                logger.exception("could not release the screen")

    def _capture_until_stopped(self) -> None:
        interval = 1 / self._fps
        due = perf_counter()
        failures = 0
        while not self._stop.is_set():
            try:
                self._observe_once()
                failures = 0
            except ProviderError:
                if self._stop.is_set():
                    return
                failures += 1
                with self._lock:
                    self._errors += 1
                if failures >= MAX_CONSECUTIVE_ERRORS:
                    raise
            due += interval
            skipped = int((perf_counter() - due) / interval)
            if skipped > 0:
                # Skip slots missed entirely: a burst to catch up would only add stale work.
                # Being slightly late costs no slot, or a 34 ms cycle would halve 30 FPS.
                due += skipped * interval
                with self._lock:
                    self._missed += skipped
            self._stop.wait(max(0.0, due - perf_counter()))

    def _observe_once(self) -> None:
        # Stamped before the grab, so reported ages are never too optimistic.
        started_ns = perf_counter_ns()
        raw = self._source.grab()
        grabbed_ns = perf_counter_ns()
        image = Image.frombuffer("RGB", (raw.width, raw.height), raw.data, "raw", raw.layout, 0, 1)
        surface = (raw.app_id, raw.window_id, raw.region, raw.width, raw.height)
        if surface != self._surface:
            # Identical pixels in a different window still invalidate the old frame.
            self._surface = surface
            self._detector = ChangeDetector()
        changed = self._detector.changed(thumbnail(image))
        if changed:
            frame = to_frame(raw, image, self._changed + 1, started_ns, self._max_edge)
            self._buffer.publish(frame)
        finished_ns = perf_counter_ns()
        with self._lock:
            self._captured += 1
            self._checked_ns = started_ns
            if changed:
                self._changed += 1
                self._frame_ns = started_ns
            self._times.append(started_ns / 1e9)
            self._capture_ms.append((grabbed_ns - started_ns) / 1e6)
            self._process_ms.append((finished_ns - grabbed_ns) / 1e6)
