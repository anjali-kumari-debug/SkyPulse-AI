"""Voice sessions with mock audio, and with the real recognizer on synthetic speech."""

import asyncio
import subprocess
import sys
import wave
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import override

import numpy as np
import pytest

from skypulse.cli import microphone_line
from skypulse.config import Settings
from skypulse.errors import ProviderError
from skypulse.models import AudioChunk, IntentStatus, Transcript
from skypulse.perception.audio import CHUNK_SAMPLES, MockAudio
from skypulse.perception.intent import IntentStore
from skypulse.perception.listener import MicStatus, VoiceListener
from skypulse.providers.mock import MockSpeech
from skypulse.providers.moonshine import MoonshineSpeech
from tests.waiting import until

SILENCE = bytes(CHUNK_SAMPLES * 2)
Script = Sequence[tuple[int, Transcript]]


def part(utterance: int, text: str) -> Transcript:
    return Transcript(utterance_id=utterance, text=text)


def final(utterance: int, text: str) -> Transcript:
    return Transcript(utterance_id=utterance, text=text, is_final=True)


def scripted(script: Script, audio: MockAudio | None = None) -> VoiceListener:
    return VoiceListener(
        audio or MockAudio([SILENCE] * 50), MockSpeech(script=script), IntentStore(), stable_ms=20
    )


async def test_silence_produces_nothing() -> None:
    async with scripted([]) as listener:
        await listener.wait()
        assert listener.store.current is None
        assert listener.error is None


async def test_rapid_corrections_leave_only_the_last_one() -> None:
    words = ["save", "cancel", "open", "close", "next"]
    script = [(i + 1, part(1, f"click {w}")) for i, w in enumerate(words)]
    script += [(10, final(1, "click next")), (12, part(2, "click")), (14, final(2, "click back"))]
    async with scripted(script) as listener:
        await listener.wait()
        store = listener.store
        assert store.current
        assert (store.current.version, store.current.text) == (6, "click back")
        assert [store.claim(v) for v in range(1, 7)] == [False] * 5 + [True]


async def test_unchanged_partial_becomes_stable_but_not_actionable() -> None:
    audio = MockAudio(realtime=True)
    async with scripted([(1, part(1, "click save"))], audio) as listener:
        store = listener.store
        await until(lambda: store.current is not None and store.current.status == "stable")
        assert not listener.store.claim(1)
        assert listener.status is MicStatus.HEARING
        assert "MIC ON" in microphone_line(listener)
    assert str(listener.status) == "off"
    assert "MIC OFF" in microphone_line(listener)


async def test_text_is_not_stable_while_sound_continues() -> None:
    """A request prepared in the middle of a sentence would almost always be wasted."""
    loud = (np.ones(CHUNK_SAMPLES, dtype="<i2") * 8000).tobytes()
    audio = MockAudio([loud] * 12 + [SILENCE] * 12, realtime=True)
    async with scripted([(1, part(1, "click save"))], audio) as listener:
        store = listener.store
        await until(lambda: store.current is not None and store.current.status == "stable")
        sound_ended = listener.meter.last_voice_ns
        await asyncio.sleep(0.05)
        assert sound_ended == listener.meter.last_voice_ns
        assert not store.claim(1)


async def test_lost_audio_aborts_the_utterance() -> None:
    audio = MockAudio([SILENCE, SILENCE, None, SILENCE])
    script = [(1, final(1, "click save")), (2, part(2, "do not"))]
    async with scripted(script, audio) as listener:
        await listener.wait()
        assert listener.store.current
        assert listener.store.current.status is IntentStatus.CANCELLED


async def test_disconnection_cancels_pending_work_and_is_visible() -> None:
    audio = MockAudio([SILENCE, ProviderError("The microphone was disconnected")])
    async with scripted([(1, final(1, "click save"))], audio) as listener:
        await listener.wait()
        assert listener.status is MicStatus.FAILED
        assert listener.error == "The microphone was disconnected"
        assert not listener.store.claim(1)


async def test_denied_permission_fails_the_start() -> None:
    listener = scripted([], MockAudio(start_error=ProviderError("Microphone access is off")))
    with pytest.raises(ProviderError):
        await listener.start()
    assert listener.status is MicStatus.FAILED


async def test_shutdown_cancels_what_was_pending() -> None:
    listener = scripted([(1, final(1, "click save"))], MockAudio(realtime=True))
    await listener.start()
    async with asyncio.timeout(2):
        await listener.store.wait_change(0)
    await listener.close()
    await listener.close()
    assert not listener.store.claim(1)
    assert not [t for t in asyncio.all_tasks() if t.get_name() == "voice-listener"]


async def test_unexpected_recognizer_error_is_contained() -> None:
    class Broken(MockSpeech):
        @override
        async def transcribe(self, audio: AsyncIterator[AudioChunk]) -> AsyncIterator[Transcript]:
            async for _ in audio:
                raise ValueError("private words")
            yield Transcript(text="")

    async with VoiceListener(MockAudio([SILENCE]), Broken(), IntentStore()) as listener:
        await listener.wait()
        assert listener.status is MicStatus.FAILED
        assert "private" not in (listener.error or "")


async def test_mock_session_from_settings(settings: Settings) -> None:
    async with VoiceListener.from_settings(settings) as listener:
        store = listener.store
        await until(lambda: store.current is not None and "button" in store.current.text)
        assert store.current and not store.claim(store.current.version)


# Real recognizer


def _cached() -> bool:
    root = Path.home() / "Library/Caches/moonshine_voice"
    return sys.platform == "darwin" and any(root.rglob("medium-streaming-en*"))


def _speak(tmp_path: Path, text: str) -> np.ndarray:
    path = tmp_path / "speech.wav"
    command = ["say", "-o", str(path), "--data-format=LEI16@16000", "--", text]
    subprocess.run(command, check=True, timeout=30)
    with wave.open(str(path)) as file:
        return np.frombuffer(file.readframes(file.getnframes()), dtype="<i2")


def _chunks(*parts: np.ndarray, noise: float = 0) -> list[bytes | ProviderError | None]:
    samples = np.concatenate(parts).astype(np.float64)
    samples += np.random.default_rng(7).normal(0, noise * 32767, len(samples))
    data = samples.clip(-32768, 32767).astype("<i2").tobytes()
    size = CHUNK_SAMPLES * 2
    return [data[i : i + size] for i in range(0, len(data), size)]


def _pause(seconds: float) -> np.ndarray:
    return np.zeros(int(16_000 * seconds), dtype="<i2")


async def _hear(items: list[bytes | ProviderError | None]) -> VoiceListener:
    audio = MockAudio(items, realtime=True)
    listener = VoiceListener(audio, MoonshineSpeech(), IntentStore())
    await listener.start()
    await listener.wait()
    return listener


speech = [
    pytest.mark.speech,
    pytest.mark.skipif(not _cached(), reason="needs macOS and the cached Moonshine model"),
]


class TestMoonshine:
    pytestmark = speech

    async def test_silence_then_noise(self) -> None:
        listener = await _hear(_chunks(_pause(1.5)) + _chunks(_pause(1.5), noise=0.03))
        assert listener.error is None
        assert listener.store.current is None
        await listener.close()

    async def test_noisy_instruction(self, tmp_path: Path) -> None:
        words = _speak(tmp_path, "Click the search button")
        listener = await _hear(_chunks(_pause(0.5), words, _pause(1), noise=0.01))
        intent = listener.store.current
        assert intent and intent.status is IntentStatus.COMMITTED
        assert "search" in intent.text.casefold()
        delay = listener.timings[-1].end_to_final_ms
        assert delay is not None and 0 < delay < 1000
        await listener.close()

    @pytest.mark.parametrize("gap", [0.1, 0.8])
    async def test_interruption(self, tmp_path: Path, gap: float) -> None:
        save = _speak(tmp_path, "Click save")
        cancel = _speak(tmp_path, "Actually, click cancel")
        listener = await _hear(_chunks(_pause(0.5), save, _pause(gap), cancel, _pause(1)))
        store = listener.store
        assert store.current and store.current.status is IntentStatus.COMMITTED
        assert "cancel" in store.current.text.casefold()
        assert not any(store.claim(v) for v in range(1, store.current.version))
        assert store.claim(store.current.version)
        await listener.close()


async def test_save_final_keeps_room_for_a_late_correction(monkeypatch: pytest.MonkeyPatch) -> None:
    from skypulse.perception import listener as module

    listener = scripted([])
    # A late final can arrive even after the ordinary quiet timer fired.
    listener.meter.last_voice_ns = 1_000_000_000
    monkeypatch.setattr(module, "perf_counter_ns", lambda: 1_900_000_000)
    try:
        listener._handle(final(1, "Click Save."))
        assert not listener.store.claim(1)
        listener._handle(final(2, "Actually click cancel"))
        listener._release_hold()
        assert not listener.store.claim(1)
        assert listener.store.claim(2)
    finally:
        await listener.close()


async def test_short_noise_burst_cannot_shorten_save_hold() -> None:
    from time import perf_counter_ns

    listener = scripted([])
    now = perf_counter_ns()
    listener.meter.last_voice_ns = now
    try:
        listener._handle(final(1, "click save"))
        assert listener._quiet is not None
        deadline = listener._quiet.when()
        listener._hold_until(now + 50_000_000, 0.65)
        assert listener._quiet.when() >= deadline
    finally:
        await listener.close()


@pytest.mark.parametrize("sound", [False, True])
async def test_listen_reports_missing_final(
    sound: bool, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from argparse import Namespace

    from skypulse.cli import listen

    listener = scripted([])
    if sound:
        listener.meter.last_voice_ns = 1
    monkeypatch.setattr(VoiceListener, "from_settings", lambda settings: listener)
    monkeypatch.setattr(asyncio.get_running_loop(), "add_signal_handler", lambda *args: None)
    assert await listen(Namespace(mock=True, seconds=1)) == 0
    message = "Sound detected without a final transcript" if sound else "No sound above"
    assert message in capsys.readouterr().out
    assert listener.status == MicStatus.OFF
