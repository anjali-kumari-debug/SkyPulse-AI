import asyncio
from typing import Literal
from unittest.mock import AsyncMock

import pytest

from skypulse.__main__ import _parse
from skypulse.agents.concurrent import ConcurrentAgent
from skypulse.agents.sequential import RunStatus
from skypulse.cli import settings_for
from skypulse.config import Settings
from skypulse.errors import ProviderError
from skypulse.perception.audio import AudioState, MockAudio
from skypulse.providers.mock import MockDesktop, MockSpeech
from skypulse.providers.registry import Providers, create_providers
from skypulse.session import agent_session
from tests.integration.test_concurrent import GatedModel
from tests.integration.test_listener import SILENCE, final, part
from tests.waiting import until

type Mode = Literal["sequential", "concurrent"]


def test_cli_mode_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    assert settings_for(_parse(["voice"])).mode == "concurrent"
    monkeypatch.setenv("SKYPULSE_MODE", "sequential")
    assert settings_for(_parse(["voice"])).mode == "sequential"
    assert settings_for(_parse(["voice", "--mode", "concurrent"])).mode == "concurrent"
    monkeypatch.setenv("SKYPULSE_MODE", "concurrent")
    assert settings_for(_parse(["run", "click save"])).mode == "concurrent"
    assert settings_for(_parse(["run", "click save", "--mode", "sequential"])).mode == "sequential"


@pytest.mark.parametrize("mode", ["sequential", "concurrent"])
async def test_typed_session(mode: Mode) -> None:
    config = Settings(mode=mode, settle_s=0.01)
    desktop = MockDesktop()
    providers = create_providers(config, desktop)
    async with agent_session(config, providers=providers, live=True) as session:
        assert isinstance(session.agent, ConcurrentAgent) == (mode == "concurrent")
        result = await session.run("search for mira")
        assert result.status == RunStatus.COMPLETED
        assert desktop.widget("Query").text == "Mira"
        assert [e.target for e in desktop.events if e.kind == "click"] == ["Query", "Search"]
    assert not any(h.healthy for h in (await providers.health()).values())
    with pytest.raises(ProviderError):
        await session.run("click save")


@pytest.mark.parametrize("mode", ["sequential", "concurrent"])
async def test_finite_voice_drains_correction_and_owns_speech_once(
    mode: Mode, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = Settings(mode=mode, settle_s=0.01)
    desktop = MockDesktop()
    base = create_providers(config, desktop)
    speech = MockSpeech(script=[(1, part(1, "click save")), (2, final(1, "actually click cancel"))])
    start, close = AsyncMock(wraps=speech.start), AsyncMock(wraps=speech.close)
    monkeypatch.setattr(speech, "start", start)
    monkeypatch.setattr(speech, "close", close)
    providers = Providers(base.screen, speech, base.model, base.desktop)
    audio = MockAudio([SILENCE, SILENCE])
    async with agent_session(
        config, providers=providers, voice=True, audio=audio, live=True
    ) as session:
        assert await asyncio.wait_for(session.wait(), 2) is None
        assert session.results[2].status == RunStatus.COMPLETED
        assert [e.target for e in desktop.events] == ["Cancel"]
    start.assert_awaited_once()
    close.assert_awaited_once()
    assert audio.state == AudioState.OFF


@pytest.mark.parametrize("mode", ["sequential", "concurrent"])
async def test_voice_startup_failure_unwinds_providers(mode: Mode) -> None:
    config = Settings(mode=mode)
    providers = create_providers(config)
    audio = MockAudio(start_error=ProviderError("Access denied"))
    with pytest.raises(ProviderError, match="Access denied"):
        async with agent_session(config, providers=providers, voice=True, audio=audio):
            pytest.fail("Session started without audio")
    assert audio.state == AudioState.OFF
    assert not any(h.healthy for h in (await providers.health()).values())
    assert not [t for t in asyncio.all_tasks() if t.get_name().startswith("skypulse-")]


@pytest.mark.parametrize("mode", ["sequential", "concurrent"])
async def test_voice_failure_cancels_pending_and_reports_reason(mode: Mode) -> None:
    config = Settings(mode=mode)
    base = create_providers(config)
    providers = Providers(
        base.screen, MockSpeech(script=[(1, final(1, "click save"))]), GatedModel(), base.desktop
    )
    audio = MockAudio([SILENCE, ProviderError("Device lost")])
    async with agent_session(
        config, providers=providers, voice=True, audio=audio, live=True
    ) as session:
        assert await asyncio.wait_for(session.wait(), 2) == "Device lost"
    assert audio.state == AudioState.OFF


@pytest.mark.parametrize("mode", ["sequential", "concurrent"])
async def test_cancel_during_voice_request_leaves_no_tasks(mode: Mode) -> None:
    config = Settings(mode=mode)
    base = create_providers(config)
    model = GatedModel()
    providers = Providers(
        base.screen, MockSpeech(script=[(1, final(1, "click save"))]), model, base.desktop
    )
    audio = MockAudio()

    async def operate() -> None:
        async with agent_session(
            config, providers=providers, voice=True, audio=audio, live=True
        ) as session:
            await session.wait()

    task = asyncio.create_task(operate())
    await until(lambda: model.active == 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 2)
    assert model.requests[0].cancelled
    assert audio.state == AudioState.OFF
    assert not [
        t for t in asyncio.all_tasks() if t.get_name().startswith(("skypulse-", "voice-listener"))
    ]


@pytest.mark.parametrize("mode", ["sequential", "concurrent"])
async def test_repeated_search_is_rejected_without_claiming_success(mode: Mode) -> None:
    from skypulse.agents.sequential import Outcome
    from skypulse.models import Click
    from skypulse.providers.mock import MockModel

    config = Settings(mode=mode, settle_s=0.01)
    desktop = MockDesktop()
    providers = create_providers(config, desktop)
    model = providers.model
    assert isinstance(model, MockModel)
    first = Click(target_label="Search", box=desktop.box_for("Search"))
    repeat = Click(target_label="Search button", box=first.box.model_copy(update={"x_min": 830}))
    model.responses["click search"] = [first, repeat]
    async with agent_session(config, providers=providers, live=True) as session:
        result = await session.run("click search")
        assert result.status == RunStatus.FAILED
        assert result.steps[-1].outcome == Outcome.REJECTED
        assert [e.target for e in desktop.events] == ["Search"]
        again = await session.run("click the search button")
        assert again.status == RunStatus.COMPLETED
        assert [e.target for e in desktop.events] == ["Search", "Search"]


async def test_expired_intent_reports_the_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    from skypulse.models import Click

    config = Settings(mode="concurrent")
    desktop = MockDesktop()
    base = create_providers(config, desktop)
    model = GatedModel()
    providers = Providers(base.screen, base.speech, model, base.desktop)
    async with agent_session(config, providers=providers, live=True) as session:
        run = asyncio.create_task(session.run("click search"))
        await until(lambda: model.active == 1)
        call = model.requests[0]
        committed = call.request.intent.committed_at_ns
        assert committed is not None
        monkeypatch.setattr(
            "skypulse.perception.intent.perf_counter_ns", lambda: committed + 11_000_000_000
        )
        call.answer(Click(target_label="Search", box=desktop.box_for("Search")))
        result = await asyncio.wait_for(run, 2)
        assert result.status == RunStatus.SUPERSEDED
        assert "expired" in result.message
        assert not desktop.events


@pytest.mark.parametrize("stage", ["provider", "audio"])
async def test_emergency_stop_during_startup_unwinds_without_waiting_for_device(
    stage: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from skypulse.errors import EmergencyStopError
    from skypulse.state import StopLatch

    latch = StopLatch()
    settings = Settings(mode="concurrent")
    providers = create_providers(settings, latch=latch)
    audio = MockAudio()
    starting = asyncio.Event()

    async def blocked() -> None:
        starting.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(providers.model if stage == "provider" else audio, "start", blocked)

    async def enter() -> None:
        async with agent_session(settings, providers=providers, voice=True, audio=audio):
            pytest.fail("Stopped session reached ready state")

    task = asyncio.create_task(enter())
    await asyncio.wait_for(starting.wait(), 2)
    latch.trigger("cancel start")
    with pytest.raises(EmergencyStopError, match="cancel start"):
        await asyncio.wait_for(task, 1)
    assert not any(h.healthy for h in (await providers.health()).values())
    assert audio.state == AudioState.OFF
    assert not [t for t in asyncio.all_tasks() if t.get_name().startswith("skypulse-")]


async def test_cancelled_startup_keeps_caller_cancellation(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(mode="concurrent")
    providers = create_providers(settings)
    starting = asyncio.Event()

    async def blocked() -> None:
        starting.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(providers.model, "start", blocked)

    async def enter() -> None:
        async with agent_session(settings, providers=providers):
            pytest.fail("Cancelled session reached ready state")

    task = asyncio.create_task(enter())
    await asyncio.wait_for(starting.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 1)
    assert not any(h.healthy for h in (await providers.health()).values())
