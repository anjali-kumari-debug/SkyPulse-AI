import asyncio
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest

from skypulse.errors import ProviderError
from skypulse.models import AudioChunk
from skypulse.perception import microphone as module
from skypulse.perception.audio import AudioBuffer, AudioState, LevelMeter
from skypulse.perception.microphone import Microphone
from tests.waiting import until


def chunk(level: float = 0, seconds: float = 0.1) -> AudioChunk:
    noise = np.random.default_rng(1).normal(0, 1, int(16_000 * seconds)) * level * 32767
    return AudioChunk(samples=noise.clip(-32768, 32767).astype("<i2").tobytes())


async def test_buffer_is_bounded_and_marks_lost_audio() -> None:
    buffer = AudioBuffer(max_seconds=0.5)
    for _ in range(23):
        buffer.put(chunk())
        assert buffer.seconds <= 0.5 + 1e-9
    assert buffer.overflows == 4
    first, second = await buffer.get(), await buffer.get()
    assert first and first.after_gap
    assert second and not second.after_gap


async def test_buffer_wakes_and_closes() -> None:
    buffer = AudioBuffer()
    reader = asyncio.create_task(buffer.get())
    await asyncio.sleep(0)
    await asyncio.to_thread(buffer.put, chunk())
    assert await asyncio.wait_for(reader, 1)
    reader = asyncio.create_task(buffer.get())
    await asyncio.sleep(0)
    buffer.close()
    assert await asyncio.wait_for(reader, 1) is None
    buffer.put(chunk())
    assert buffer.seconds == 0


def test_level_meter_ignores_silence_and_steady_noise() -> None:
    meter = LevelMeter()
    for _ in range(20):
        meter.add(chunk(0))
    assert meter.last_voice_ns is None
    meter = LevelMeter()
    for _ in range(50):
        meter.add(chunk(0.01))
    assert meter.last_voice_ns is None
    loud = chunk(0.2)
    meter.add(loud)
    assert meter.last_voice_ns == loud.captured_at_ns


class FakeStream:
    def __init__(self, deliver: Any) -> None:
        self.deliver, self.open = deliver, True

    def abort(self) -> None: ...

    def close(self) -> None:
        self.open = False


class Driver:
    """Replaces PortAudio. ``failures`` is how many of the next opens fail."""

    def __init__(self) -> None:
        self.streams: list[FakeStream] = []
        self.failures = 0

    def open(self, mic: Microphone, refresh: bool) -> None:
        if self.failures:
            self.failures -= 1
            raise OSError("no input device")
        self.streams.append(FakeStream(lambda data: mic._on_audio(data, 0, None, None)))
        mic._stream = self.streams[-1]


@pytest.fixture
def driver(monkeypatch: pytest.MonkeyPatch) -> Iterator[Driver]:
    driver = Driver()
    monkeypatch.setattr(module, "microphone_denied", lambda: False)
    monkeypatch.setattr(module, "STALL_S", 0.03)
    monkeypatch.setattr(module, "RECONNECT_DELAYS_S", (0.0, 0.0, 0.0))
    monkeypatch.setattr(Microphone, "_open_stream", lambda mic, refresh: driver.open(mic, refresh))
    yield driver
    assert not any(s.open for s in driver.streams), "a microphone stream was left open"


async def test_permission_denied(monkeypatch: pytest.MonkeyPatch, driver: Driver) -> None:
    monkeypatch.setattr(module, "microphone_denied", lambda: True)
    with pytest.raises(ProviderError, match="System Settings"):
        await Microphone().start()
    assert driver.streams == []


async def test_no_device(driver: Driver) -> None:
    driver.failures = 1
    with pytest.raises(ProviderError, match="no input device"):
        await Microphone().start()


async def test_reconnects_after_disconnection(driver: Driver) -> None:
    mic = Microphone()
    await mic.start()
    chunks = mic.chunks()
    driver.streams[0].deliver(chunk(0.1).samples)
    assert not (await anext(chunks)).after_gap
    driver.failures = 2  # Then nothing arrives, and reopening fails twice.
    waiting = asyncio.ensure_future(anext(chunks))
    await until(lambda: len(driver.streams) == 2)
    assert str(mic.state) == "reconnecting"
    driver.streams[-1].deliver(chunk(0.1).samples)
    assert (await waiting).after_gap
    assert str(mic.state) == "active"
    await mic.close()
    await mic.close()
    assert mic.state is AudioState.OFF


async def test_gives_up_when_the_device_stays_away(driver: Driver) -> None:
    mic = Microphone()
    await mic.start()
    driver.failures = 99
    with pytest.raises(ProviderError, match="disconnected"):
        await anext(mic.chunks())
    await mic.close()


async def test_gives_up_when_the_device_stays_mute(driver: Driver) -> None:
    mic = Microphone()
    await mic.start()
    with pytest.raises(ProviderError, match="sends no audio"):
        await anext(mic.chunks())
    await mic.close()


async def test_permission_removed_while_listening(
    monkeypatch: pytest.MonkeyPatch, driver: Driver
) -> None:
    mic = Microphone()
    await mic.start()
    monkeypatch.setattr(module, "microphone_denied", lambda: True)
    with pytest.raises(ProviderError, match="not allowed"):
        await anext(mic.chunks())
    await mic.close()


async def test_digital_silence_is_reported(driver: Driver) -> None:
    mic = Microphone()
    await mic.start()
    chunks = mic.chunks()
    for _ in range(21):
        driver.streams[0].deliver(chunk(0).samples)
        await anext(chunks)
    assert mic.state is AudioState.NO_SIGNAL
    driver.streams[0].deliver(chunk(0.01).samples)
    await anext(chunks)
    assert str(mic.state) == "active"
    await mic.close()
    assert [c async for c in chunks] == []


async def test_closed_before_a_late_open(driver: Driver) -> None:
    mic = Microphone()
    await mic.close()
    await asyncio.to_thread(mic._open, True)
    assert driver.streams == []
