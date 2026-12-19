"""Reproducible reliability tests at subsystem boundaries."""

import asyncio
import json
from collections.abc import AsyncIterator
from time import perf_counter
from typing import Literal

import httpx2
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from skypulse.agents.sequential import Outcome, RunStatus
from skypulse.app import create_app
from skypulse.config import Settings
from skypulse.errors import ModelError, ProviderError
from skypulse.inference.prompt import build_request
from skypulse.models import Action, Frame, Intent, ModelRequest, NoAction, Rect, Stop
from skypulse.perception.observer import ScreenObserver
from skypulse.perception.source import ProviderSource, has_screen_permission
from skypulse.providers.gemini import GeminiModel
from skypulse.providers.mock import MockDesktop, MockModel, MockScreen
from skypulse.providers.registry import create_providers
from skypulse.session import agent_session
from skypulse.trace import Event
from tests.integration.test_concurrent import Rig, running
from tests.integration.test_dashboard import HEADERS, wait_state

type Mode = Literal["sequential", "concurrent"]


async def test_fifteen_frames_per_blocked_inference_no_backlog() -> None:
    """Drive 30:2 as an event ratio. This is deliberately not a wall-clock throughput claim."""
    # Twelve wait commands and a final stop require 13 steps.
    async with running(Rig(settle_s=0, max_steps=13)) as rig:
        run = asyncio.create_task(rig.agent.run("click search"))
        call = await rig.call(1)
        for batch in range(1, 13):
            previous = rig.feed.peek()
            # At y=20 the Query field would fully cover the button by batch 10.
            for i in range(15):
                rig.desktop.move_widget("Search", (batch * 15 + i) % 300, 48)
                latest = await rig.look()
            assert previous and latest.fingerprint != previous.fingerprint
            assert len(rig.model.requests) == batch
            call.answer(NoAction())
            call = await rig.call(batch + 1)
            assert call.request.frame_id == latest.frame_id
        call.answer(Stop())
        assert (await asyncio.wait_for(run, 2)).status == RunStatus.COMPLETED
        assert rig.feed.counts() == (181, 168)
        assert rig.model.peak == 1 and not rig.clicked


async def test_late_old_chunk_after_new_action_was_dispatched() -> None:
    async with running(Rig(settle_s=0)) as rig:
        rig.model.stubborn = True
        try:
            rig.say(1, "click save")
            first = await rig.call(1)
            rig.say(2, "click cancel")
            (await rig.call(2)).answer(rig.click("Cancel"))
            followup = await rig.call(3)
            assert rig.clicked == ["Cancel"]
            first.answer(rig.click("Save"))
            followup.answer(Stop())
            await asyncio.wait_for(rig.agent.wait_result(2), 2)
            assert rig.clicked == ["Cancel"]
            assert rig.count(Event.REQUEST_DISCARDED) == 1
            assert rig.model.peak == 2
        finally:
            rig.model.stubborn = False
            for call in rig.model.requests:
                if not call.finished:
                    call.answer(Stop())


@pytest.mark.parametrize("mode", ["sequential", "concurrent"])
async def test_loss_of_desktop_ack_never_replays_input(
    mode: Mode, desktop: MockDesktop, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = Settings(mode=mode, settle_s=0)
    providers = create_providers(config, desktop)
    original = providers.desktop.execute

    async def lost(action: Action, region: Rect) -> None:
        await original(action, region)
        raise ProviderError("acknowledgement lost")

    monkeypatch.setattr(providers.desktop, "execute", lost)
    async with agent_session(config, providers=providers, live=True) as agent:
        result = await agent.run("click save")
        assert result.status == RunStatus.FAILED
        assert result.steps[0].outcome == Outcome.UNKNOWN
        assert [e.target for e in desktop.events] == ["Save"]
        assert isinstance(providers.model, MockModel) and providers.model.calls == 1
        monkeypatch.setattr(providers.desktop, "execute", original)
        assert (await agent.run("click cancel")).status == RunStatus.COMPLETED
        assert [e.target for e in desktop.events] == ["Save", "Cancel"]


@pytest.mark.parametrize("mode", ["sequential", "concurrent"])
async def test_unapproved_screen_has_no_model_or_input(mode: Mode, desktop: MockDesktop) -> None:
    desktop.app_id = "private.unapproved"
    config = Settings(mode=mode)
    providers = create_providers(config, desktop)
    async with agent_session(config, providers=providers, live=True) as agent:
        result = await agent.run("click save")
        assert result.status == RunStatus.FAILED
        assert isinstance(providers.model, MockModel) and providers.model.calls == 0
        assert not desktop.events


@pytest.mark.parametrize("mode", ["sequential", "concurrent"])
async def test_invalid_numeric_action_cannot_execute(
    mode: Mode, desktop: MockDesktop, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def malformed(_: ModelRequest) -> AsyncIterator[str]:
        yield '{"actions":[{"kind":"scroll","direction":"down","amount":'
        yield "true}]}"

    config = Settings(mode=mode, model_retries=0, max_steps=1)
    providers = create_providers(config, desktop)
    monkeypatch.setattr(providers.model, "stream", malformed)
    async with agent_session(config, providers=providers, live=True) as agent:
        result = await agent.run("scroll down")
        assert not desktop.events
        assert result.status == RunStatus.FAILED


async def test_close_interrupts_blocked_provider_before_capture_timeout(
    desktop: MockDesktop, monkeypatch: pytest.MonkeyPatch
) -> None:
    screen = MockScreen(desktop)
    entered, cancelled, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    capture = screen.capture

    async def block() -> Frame:
        entered.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return await capture()

    monkeypatch.setattr(screen, "capture", block)
    observer = ScreenObserver(ProviderSource(screen, asyncio.get_running_loop(), timeout_s=10))
    start = asyncio.create_task(observer.start())
    try:
        await asyncio.wait_for(entered.wait(), 1)
        async with asyncio.timeout(1):
            await observer.close()
            await cancelled.wait()
        assert observer.peek() is None
    finally:
        release.set()
        await asyncio.gather(start, return_exceptions=True)
        await observer.close()


async def test_emergency_latch_stops_capture_while_caller_stays_in_session() -> None:
    async with agent_session(Settings(mode="concurrent"), live=True) as session:
        observer = session.observer
        assert observer and observer.peek()
        session.stop()
        await asyncio.wait_for(observer.wait_closed(), 1)
        assert observer.peek() is None
        assert (await session.run("click save")).status == RunStatus.STOPPED


@pytest.mark.screen
@pytest.mark.skipif(not has_screen_permission(), reason="screen recording not allowed")
async def test_stop_real_capture_without_waiting_for_next_tick() -> None:
    # Only a small region in memory. A ten-second interval separates an interrupt
    # from waiting until the next scheduled tick.
    settings = Settings(observe_fps=0.1, observe_region=Rect(x=10, y=10, width=120, height=80))
    observer = ScreenObserver.from_settings(settings)
    await observer.start()
    assert observer.peek() is not None
    start = perf_counter()
    await asyncio.wait_for(observer.close(), 1)
    print(f"Real screen stop {(perf_counter() - start) * 1000:.3f} ms")
    assert observer.peek() is None
    assert observer.metrics().captured == 1
    with pytest.raises(ProviderError):
        await observer.wait_newer()


def test_sentinel_keys_never_reach_websocket_health_or_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    canary = "synthetic-private-canary-001"
    config = Settings(
        GEMINI_API_KEY=SecretStr(canary), GROQ_API_KEY=SecretStr(canary), dashboard_target="mock"
    )
    with TestClient(create_app(config)) as client:
        assert canary not in client.get("/health").text
        with client.websocket_connect("/ws", headers=HEADERS) as ws:
            assert canary not in ws.receive_text()
            ws.send_json({"command": "start", "mode": "concurrent"})
            assert canary not in json.dumps(wait_state(ws, "running"))
            ws.send_json({"command": "stop"})
            assert canary not in json.dumps(wait_state(ws, "stopped"))
    assert canary not in caplog.text


async def test_provider_error_cannot_echo_header_secret(desktop: MockDesktop) -> None:
    canary = "synthetic-private-canary-002"

    def respond(req: httpx2.Request) -> httpx2.Response:
        leaked = req.headers["x-goog-api-key"]
        body = json.dumps({"candidates": [{"finishReason": leaked}]})
        return httpx2.Response(200, text=f"data: {body}\n\n")

    model = GeminiModel(SecretStr(canary), "test", httpx2.MockTransport(respond))
    await model.start()
    try:
        request = build_request(
            await MockScreen(desktop).capture(),
            Intent(version=1, utterance_id=0, text="click save"),
        )
        with pytest.raises(ModelError) as error:
            async for _ in model.stream(request):
                pytest.fail("no valid action")
        assert canary not in str(error.value)
    finally:
        await model.close()


async def test_identical_gemini_requests_and_actions_for_same_static_task() -> None:
    """Compare serialized model inputs including schema, image bytes and model settings."""
    from dataclasses import replace

    async def trial(mode: Mode) -> list[tuple[str, bytes]]:
        calls: list[tuple[str, bytes]] = []

        def respond(req: httpx2.Request) -> httpx2.Response:
            calls.append((str(req.url), req.content))
            command: dict[str, object] = (
                {"kind": "click", "target_label": "Search", "box": [76, 825, 154, 975]}
                if len(calls) == 1
                else {"kind": "stop"}
            )
            part = {"text": json.dumps({"actions": [command]})}
            response = {"candidates": [{"content": {"parts": [part]}, "finishReason": "STOP"}]}
            return httpx2.Response(200, text=f"data: {json.dumps(response)}\n\n")

        config = Settings(mode=mode, settle_s=0)
        desktop = MockDesktop()
        model = GeminiModel(
            SecretStr("mock-key"), config.gemini_model, httpx2.MockTransport(respond)
        )
        providers = replace(create_providers(config, desktop), model=model)
        async with agent_session(config, providers=providers, live=True) as session:
            result = await session.run("click the search button")
            assert result.status == RunStatus.COMPLETED
            assert [event.target for event in desktop.events] == ["Search"]
            assert len(calls) == 2
        return calls

    sequential = await trial("sequential")
    concurrent = await trial("concurrent")
    assert sequential == concurrent


@pytest.mark.parametrize("mode", ["sequential", "concurrent"])
async def test_mislabeled_sensitive_click_never_reaches_mock_desktop(
    mode: Mode, desktop: MockDesktop
) -> None:
    from skypulse.models import Click

    config = Settings(mode=mode)
    providers = create_providers(config, desktop)
    assert isinstance(providers.model, MockModel)
    providers.model.responses["click save"] = [
        Click(target_label="Save", box=desktop.box_for("Delete"))
    ]
    async with agent_session(config, providers=providers, live=True) as session:
        result = await session.run("click save")
        assert not desktop.events
        assert result.status == RunStatus.FAILED
        assert result.steps[0].outcome == Outcome.REJECTED
        assert session.agent.events.of(1, Event.ACTION_REJECTED)[0].detail == "target_mismatch"


async def test_new_audio_before_recognizer_start_keeps_final_on_hold() -> None:
    """A just-finished line is still followed by sound before the next STT callback."""
    from skypulse.models import AudioChunk, Transcript
    from skypulse.perception.audio import MockAudio
    from skypulse.perception.intent import IntentStore
    from skypulse.perception.listener import VoiceListener
    from skypulse.providers.mock import MockSpeech

    loud = b"\x00\x40" * 512
    store = IntentStore()
    ready, next_line = asyncio.Event(), asyncio.Event()

    class Continuing(MockSpeech):
        async def transcribe(self, audio: AsyncIterator[AudioChunk]) -> AsyncIterator[Transcript]:
            await anext(audio)
            yield Transcript(utterance_id=1, text="click save", is_final=True)
            await anext(audio)
            ready.set()
            await next_line.wait()
            yield Transcript(utterance_id=2, text="actually click cancel", is_final=True)

    async with VoiceListener(MockAudio([loud, loud]), Continuing(), store) as listener:
        await asyncio.wait_for(ready.wait(), 1)
        assert not store.claim(1)
        next_line.set()
        await asyncio.wait_for(listener.wait(), 1)
        assert not store.claim(1) and store.claim(2)


@pytest.mark.speech
@pytest.mark.parametrize("speculate", [False, True])
async def test_synthesized_reversal_emits_only_cancel(speculate: bool) -> None:
    from benchmarks.listen import speak
    from benchmarks.voice_to_action import trial
    from tests.integration.test_listener import _cached

    if not _cached():
        pytest.skip("macOS speech synthesis and cached Moonshine model required")
    speech = speak("Click save, actually, click cancel")
    # trial returns None on a missed click, an unwanted Save, or a duplicate click.
    latency = await trial(speech, "Cancel", speculate, 0.05)
    assert latency is not None and latency >= 0


@pytest.mark.parametrize("mode", ["sequential", "concurrent"])
async def test_benchmark_failed_request_has_no_command_or_action_latency(
    mode: Mode, monkeypatch: pytest.MonkeyPatch
) -> None:
    from benchmarks.baseline_demo import perform
    from skypulse.state import StopLatch

    async def unavailable(_: ModelRequest) -> AsyncIterator[str]:
        yield '{"actions":['
        raise ModelError("unavailable")

    config = Settings(mode=mode)
    providers = create_providers(config)
    monkeypatch.setattr(providers.model, "stream", unavailable)
    await providers.start()
    try:
        report = await perform(mode, providers, config, StopLatch(), "click save")
    finally:
        await providers.close()
    assert report.status == RunStatus.FAILED
    assert report.first_action_ms is None and report.model_ms == [None]
