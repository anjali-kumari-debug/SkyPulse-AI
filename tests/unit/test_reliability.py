"""Reproductions for speech, buffer, capture and dispatch lifetime failures."""

import asyncio
import threading
from io import BytesIO
from time import perf_counter_ns
from unittest.mock import AsyncMock, Mock

import pytest
from PIL import Image

from skypulse.errors import PolicyError, ProviderError, SupersededError
from skypulse.execution.guard import still_valid
from skypulse.models import AudioChunk, Key, PressKey, Transcript, TypeText
from skypulse.perception.audio import AudioBuffer, MockAudio
from skypulse.perception.intent import IntentStore
from skypulse.perception.listener import VoiceListener
from skypulse.perception.microphone import Microphone
from skypulse.providers import moonshine
from skypulse.providers.browser.session import BrowserScreen, BrowserSession
from skypulse.providers.mock import MockDesktop, MockDesktopExecutor, MockScreen, MockSpeech


@pytest.mark.parametrize("terminal", ["cancel", "finish"])
async def test_wait_clear_ends_when_held_intent_retires(terminal: str) -> None:
    store = IntentStore()
    version = store.submit("click save").version
    store.hold_for_audio(True)
    waiter = asyncio.create_task(store.wait_clear(version))
    await asyncio.sleep(0)
    assert not waiter.done()
    getattr(store, terminal)(version)
    with pytest.raises(SupersededError):
        await asyncio.wait_for(waiter, 0.25)


async def test_lost_final_cannot_strand_a_repeated_instruction() -> None:
    store = IntentStore()
    store.apply(Transcript(utterance_id=1, text="click save"))
    store.mark_stable(1)
    latest = store.apply(Transcript(utterance_id=2, text="click save", is_final=True))
    assert latest and latest.utterance_id == 2 and store.claim(latest.version)
    assert not store.is_active(1)


async def test_listener_forgets_abandoned_partials_and_ignores_late_finals() -> None:
    listener = VoiceListener(MockAudio([]), MockSpeech(), IntentStore())
    try:
        for i in range(1, 501):
            listener._handle(Transcript(utterance_id=i, text="click save"))
        assert len(listener._started) <= 1
        listener._handle(Transcript(utterance_id=1, text="click delete", is_final=True))
        assert listener.heard == "click save" and not listener.timings
        final = Transcript(utterance_id=500, text="click save", is_final=True)
        listener._handle(final)
        listener._handle(final)
        assert len(listener.timings) == 1 and listener.timings[0].committed
    finally:
        await listener.close()


@pytest.mark.parametrize("size", [0, 6400])
async def test_bad_pcm_cannot_escape_buffer_budget(size: int) -> None:
    buffer = AudioBuffer(max_seconds=0.1)
    for _ in range(100):
        buffer.put(AudioChunk(samples=bytes(size)))
    assert buffer.seconds <= 0.1
    good = AudioChunk(samples=bytes(512))
    buffer.put(good)
    first = await buffer.get()
    assert first and first.samples == good.samples
    assert first.after_gap == bool(size)


@pytest.mark.parametrize("failure", ["start", "abort"])
def test_failed_portaudio_lifecycle_closes_stream(
    monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    import sounddevice

    stream = Mock()
    getattr(stream, failure).side_effect = RuntimeError("device lost")
    monkeypatch.setattr(sounddevice, "RawInputStream", Mock(return_value=stream))
    mic = Microphone()
    if failure == "start":
        with pytest.raises(RuntimeError):
            mic._open_stream(False)
    else:
        mic._open_stream(False)
    mic._release()
    stream.close.assert_called_once()


async def test_stalled_speech_worker_does_not_block_close(monkeypatch: pytest.MonkeyPatch) -> None:
    gate, cleaned = threading.Event(), threading.Event()
    speech = moonshine.MoonshineSpeech()
    monkeypatch.setattr(moonshine, "OPERATION_TIMEOUT_S", 0.05)
    monkeypatch.setattr(speech, "_load", lambda: None)
    monkeypatch.setattr(speech, "_open", lambda: None)
    monkeypatch.setattr(speech, "_unload", cleaned.set)
    monkeypatch.setattr(speech, "_feed", lambda chunk: gate.wait(3))
    await speech.start()
    try:
        async with asyncio.timeout(0.8):
            with pytest.raises(ProviderError, match="timed out"):
                async for _ in speech.transcribe(MockAudio([bytes(512)]).chunks()):
                    pytest.fail("a stale transcript escaped")
            await speech.close()
            assert not cleaned.is_set()
            with pytest.raises(ProviderError, match="still stopping"):
                await speech.start()
    finally:
        gate.set()
        await speech.close()
    assert await asyncio.to_thread(cleaned.wait, 1)


async def test_key_action_rejects_visible_focus_change() -> None:
    desktop = MockDesktop()
    screen = MockScreen(desktop)
    desktop.focused = "Name"
    before = await screen.capture()
    desktop.focused = "Query"
    after = await screen.capture()
    key = PressKey(key=Key.BACKSPACE)
    assert still_valid(key, before, before)
    assert not still_valid(key, before, after)


async def test_typing_preflight_rejects_wrong_field_and_background() -> None:
    desktop = MockDesktop()
    executor = MockDesktopExecutor(desktop)
    action = TypeText(target_label="Name", box=desktop.box_for("Query"), text="sample")
    with pytest.raises(PolicyError):
        await executor.check_target(action, desktop.region)
    desktop.widgets.clear()
    with pytest.raises(PolicyError):
        await executor.check_target(action, desktop.region)


async def test_browser_frame_age_includes_screenshot_and_decode_is_off_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    png = BytesIO()
    Image.new("RGB", (16, 16)).save(png, "PNG")
    session = Mock(spec=BrowserSession)
    session.app_id.return_value = "skypulse.testapp"
    started = []

    def screenshot(**kwargs: str) -> bytes:
        started.append(perf_counter_ns())
        return png.getvalue()

    session.page.screenshot = AsyncMock(side_effect=screenshot)
    thread_ids = []
    original = Image.open

    def decode(data: BytesIO) -> Image.Image:
        thread_ids.append(threading.get_ident())
        return original(data)

    monkeypatch.setattr(Image, "open", decode)
    frame = await BrowserScreen(session).capture()
    assert frame.captured_at_ns <= started[0]
    assert thread_ids and threading.get_ident() not in thread_ids
