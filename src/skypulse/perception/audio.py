"""Audio input: the source interface, a bounded buffer, a level meter and a mock source."""

import asyncio
import threading
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import AsyncIterator, Iterable
from enum import StrEnum
from typing import override

import numpy as np

from skypulse.errors import ProviderError
from skypulse.models import AudioChunk

SAMPLE_RATE = 16_000
CHUNK_SAMPLES = 512  # 32 ms: short enough to feel immediate.
BUFFER_S = 2.0


class AudioState(StrEnum):
    OFF = "off"
    STARTING = "starting"
    ACTIVE = "active"
    NO_SIGNAL = "no signal"  # Perfect digital silence: muted, or permission is missing.
    RECONNECTING = "reconnecting"


class AudioSource(ABC):
    name: str
    state: AudioState = AudioState.OFF

    @abstractmethod
    async def start(self) -> None:
        """Open the device. Raises ProviderError with a message the user can act on."""

    @abstractmethod
    def chunks(self) -> AsyncIterator[AudioChunk]:
        """Yield audio until closed. Raises ProviderError if the device is lost for good."""

    @abstractmethod
    async def close(self) -> None:
        """Release the device and end ``chunks``. Safe to call more than once."""


class AudioBuffer:
    """Bounded queue from the audio driver's thread to the event loop.

    Dropping single chunks would silently remove words ("do not" could become "do"). On
    overflow it therefore discards everything waiting and marks the gap for the recognizer.
    """

    def __init__(self, max_seconds: float = BUFFER_S) -> None:
        self._max_s = max_seconds
        self._lock = threading.Lock()
        self._chunks: deque[AudioChunk] = deque()
        self._seconds = 0.0
        self._gap = False
        self._closed = False
        self._waiter: tuple[asyncio.AbstractEventLoop, asyncio.Event] | None = None
        self.overflows = 0

    def put(self, chunk: AudioChunk) -> None:
        with self._lock:
            if self._closed:
                return
            if self._seconds + chunk.duration_s > self._max_s:
                self._chunks.clear()
                self._seconds = 0.0
                self._gap = True
                self.overflows += 1
            if self._gap:
                chunk = chunk.model_copy(update={"after_gap": True})
                self._gap = False
            self._chunks.append(chunk)
            self._seconds += chunk.duration_s
            self._wake()

    def mark_gap(self) -> None:
        """Audio was lost before reaching the buffer, for example while reconnecting."""
        with self._lock:
            self._gap = True

    async def get(self) -> AudioChunk | None:
        """The next chunk, or None once closed. One reader at a time."""
        while True:
            waiter = (asyncio.get_running_loop(), asyncio.Event())
            with self._lock:
                if self._closed:
                    return None
                if self._chunks:
                    chunk = self._chunks.popleft()
                    self._seconds = max(0.0, self._seconds - chunk.duration_s)
                    return chunk
                self._waiter = waiter
            await waiter[1].wait()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._chunks.clear()
            self._seconds = 0.0
            self._wake()

    @property
    def seconds(self) -> float:
        with self._lock:
            return self._seconds

    def _wake(self) -> None:
        if self._waiter:
            loop, event = self._waiter
            self._waiter = None
            if not loop.is_closed():
                loop.call_soon_threadsafe(event.set)


class LevelMeter:
    """Loudness relative to a slowly adapting noise floor.

    Used for the microphone display and to time the end of speech. It never decides what
    counts as a command; the recognizer's own voice detection does that.
    """

    def __init__(self) -> None:
        self.level_db = -100.0
        self._floor_db: float | None = None
        self.last_voice_ns: int | None = None

    def add(self, chunk: AudioChunk) -> None:
        samples = np.frombuffer(chunk.samples, dtype="<i2").astype(np.float32) / 32768
        rms = float(np.sqrt(np.mean(samples**2))) if samples.size else 0.0
        self.level_db = 20 * float(np.log10(max(rms, 1e-5)))
        floor = self.level_db if self._floor_db is None else self._floor_db
        # Falls at once and rises slowly, so speech does not become the floor.
        self._floor_db = min(self.level_db, floor + 2.0 * chunk.duration_s)
        if self.level_db > max(self._floor_db + 10, -55):
            self.last_voice_ns = chunk.captured_at_ns


class MockAudio(AudioSource):
    """Plays prepared audio. An item of None imitates lost audio, and an error a lost device."""

    name = "mock"

    def __init__(
        self,
        items: Iterable[bytes | ProviderError | None] | None = None,
        *,
        realtime: bool = False,
        start_error: ProviderError | None = None,
    ) -> None:
        self._items = items
        self._realtime = realtime
        self._start_error = start_error
        self._closed = asyncio.Event()

    @override
    async def start(self) -> None:
        if self._start_error:
            raise self._start_error
        self.state = AudioState.ACTIVE

    @override
    async def chunks(self) -> AsyncIterator[AudioChunk]:
        gap = False
        silence = bytes(CHUNK_SAMPLES * 2)
        for item in self._items if self._items is not None else iter(lambda: silence, b""):
            if self._closed.is_set():
                return
            if isinstance(item, ProviderError):
                raise item
            if item is None:
                gap = True
                continue
            # Real time by default for endless silence; otherwise just let other tasks run.
            await asyncio.sleep(len(item) / 2 / SAMPLE_RATE if self._realtime else 0)
            yield AudioChunk(samples=item, after_gap=gap)
            gap = False

    @override
    async def close(self) -> None:
        self._closed.set()
        self.state = AudioState.OFF
