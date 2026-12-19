"""The whole sequential pipeline against mocks. Deterministic, offline and display-free."""

import asyncio
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any

import pytest

from skypulse.agents.sequential import Outcome, RunResult, RunStatus, SequentialAgent
from skypulse.config import Settings
from skypulse.models import Action, ModelRequest, NoAction, Rect
from skypulse.providers.mock import MockDesktop, MockDesktopExecutor, MockModel
from skypulse.providers.registry import Providers, create_providers
from skypulse.state import StopLatch
from skypulse.trace import Stage


async def _yes(_: str) -> bool:
    return True


@dataclass
class Harness:
    desktop: MockDesktop = field(default_factory=MockDesktop)
    latch: StopLatch = field(default_factory=StopLatch)

    def __post_init__(self) -> None:
        self.settings = Settings(settle_s=0)
        self.providers: Providers = create_providers(self.settings, self.desktop)

    @property
    def model(self) -> MockModel:
        assert isinstance(self.providers.model, MockModel)
        return self.providers.model

    @property
    def executor(self) -> MockDesktopExecutor:
        assert isinstance(self.providers.desktop, MockDesktopExecutor)
        return self.providers.desktop

    async def run(self, text: str, *, live: bool = True, **options: Any) -> RunResult:
        settings = self.settings.model_copy(update=options.pop("settings", {}))
        agent = SequentialAgent(self.providers, settings, self.latch, live=live, **options)
        return await agent.run(text)

    @property
    def received(self) -> list[tuple[str, str | None]]:
        return [(e.kind, e.target) for e in self.desktop.events]


@pytest.fixture
def harness() -> Harness:
    return Harness()


def _before_answer(
    harness: Harness, monkeypatch: pytest.MonkeyPatch, effect: Callable[[], None]
) -> None:
    """Make something happen while the model is thinking."""
    original = harness.model.stream

    async def stream(request: ModelRequest) -> AsyncIterator[str]:
        effect()
        async for chunk in original(request):
            yield chunk

    monkeypatch.setattr(harness.model, "stream", stream)


async def test_one_step_task(harness: Harness) -> None:
    result = await harness.run("click the search button")
    assert result.status is RunStatus.COMPLETED
    assert harness.received == [("click", "Search")]
    assert [s.outcome for s in result.steps] == [Outcome.EXECUTED]


async def test_repeats_until_the_task_is_done(harness: Harness) -> None:
    result = await harness.run("enter asha as the name and save")
    assert result.status is RunStatus.COMPLETED
    assert harness.received == [("click", "Name"), ("type", "Name"), ("click", "Save")]
    assert harness.desktop.widget("Name").text == "Asha"
    assert harness.model.calls == 3
    assert result.steps[0].screen_changed is True


@pytest.mark.parametrize(("text", "kind"), [("scroll down", "scroll"), ("press tab", "key")])
async def test_scroll_and_key(harness: Harness, text: str, kind: str) -> None:
    assert (await harness.run(text)).status is RunStatus.COMPLETED
    assert [e.kind for e in harness.desktop.events] == [kind]


async def test_stages_run_strictly_in_order(harness: Harness) -> None:
    trace = (await harness.run("click the search button")).trace
    first = [Stage.CAPTURE, Stage.PREPARE, Stage.MODEL, Stage.VALIDATE]
    assert [r.stage for r in trace.stages] == [*first, Stage.EXECUTE, Stage.OBSERVE, *first]
    edges = [trace.start_ns, *(t for r in trace.stages for t in (r.start_ns, r.end_ns))]
    assert [*edges, trace.end_ns] == sorted([*edges, trace.end_ns])
    assert trace.first_action_ms is not None
    assert 0 < trace.first_action_ms < trace.total_ms


async def test_dry_run_is_the_default_and_touches_nothing(harness: Harness) -> None:
    agent = SequentialAgent(harness.providers, harness.settings, harness.latch)
    result = await agent.run("click the search button")
    assert result.status is RunStatus.DRY_RUN
    assert result.steps[0].outcome is Outcome.PLANNED
    assert harness.desktop.events == []
    assert result.trace.first_action_ms is None


async def test_no_operation_observes_and_continues(harness: Harness) -> None:
    harness.model.responses["wait"] = [NoAction(), NoAction()]
    result = await harness.run("wait")
    assert result.status is RunStatus.COMPLETED
    assert harness.desktop.events == []
    assert [s.screen_changed for s in result.steps] == [False, False]


async def test_step_limit(harness: Harness) -> None:
    harness.model.responses["wait"] = [NoAction()] * 10
    result = await harness.run("wait", settings={"max_steps": 3})
    assert result.status is RunStatus.MAX_STEPS
    assert harness.model.calls == 3


async def test_unapproved_app_is_never_sent_to_the_model(harness: Harness) -> None:
    harness.desktop.app_id = "private.mail"
    result = await harness.run("click the search button")
    assert result.status is RunStatus.FAILED
    assert "not approved" in result.message
    assert harness.model.calls == 0


async def test_switching_app_during_inference_blocks_the_action(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    _before_answer(harness, monkeypatch, lambda: setattr(harness.desktop, "app_id", "private.mail"))
    result = await harness.run("click the search button")
    assert result.status is RunStatus.FAILED
    assert harness.desktop.events == []
    assert result.steps[0].outcome is Outcome.PLANNED


async def test_sensitive_action_needs_approval(harness: Harness) -> None:
    result = await harness.run("delete the record")
    assert result.status is RunStatus.DECLINED
    assert harness.desktop.events == []
    result = await harness.run("delete the record", confirm=_yes)
    assert result.status is RunStatus.COMPLETED
    assert harness.received == [("click", "Delete")]


async def test_stop_before_start(harness: Harness) -> None:
    harness.latch.trigger("test")
    result = await harness.run("click the search button")
    assert result.status is RunStatus.STOPPED
    assert (harness.model.calls, harness.desktop.events) == (0, [])


async def test_stop_while_the_model_is_thinking(harness: Harness) -> None:
    harness.model.chunk_delay_s = 5
    asyncio.get_running_loop().call_later(0.05, harness.latch.trigger, "test")
    async with asyncio.timeout(1):
        result = await harness.run("click the search button")
    assert result.status is RunStatus.STOPPED
    assert harness.desktop.events == []
    assert harness.executor.releases == 1


async def test_stop_while_waiting_for_confirmation(harness: Harness) -> None:
    async def never(_: str) -> bool:
        await asyncio.sleep(60)
        return True

    asyncio.get_running_loop().call_later(0.05, harness.latch.trigger, "test")
    result = await harness.run("delete the record", confirm=never)
    assert result.status is RunStatus.STOPPED
    assert harness.desktop.events == []


async def test_interrupted_action_is_reported_as_unknown(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def hang(action: Action, region: Rect) -> None:
        await asyncio.sleep(60)

    monkeypatch.setattr(harness.providers.desktop, "execute", hang)
    result = await harness.run("click the search button", settings={"action_timeout_s": 0.05})
    assert result.status is RunStatus.FAILED
    assert result.steps[0].outcome is Outcome.UNKNOWN
    assert harness.model.calls == 1  # Not retried: the click might have happened.


async def test_model_timeout(harness: Harness) -> None:
    harness.model.chunk_delay_s = 5
    result = await harness.run("click the search button", settings={"model_timeout_s": 0.05})
    assert result.status is RunStatus.FAILED
    assert "The model took longer than 0.05 s" in result.message
    assert result.trace.stages[-1].stage is Stage.MODEL
    assert not result.trace.stages[-1].ok
    assert harness.desktop.events == []


@pytest.mark.parametrize("document", ["not json", "x" * 30_000, '{"actions": [{"kind": "rm"}]}'])
async def test_bad_model_output_does_nothing(
    harness: Harness, monkeypatch: pytest.MonkeyPatch, document: str
) -> None:
    async def stream(_: ModelRequest) -> AsyncIterator[str]:
        yield document

    monkeypatch.setattr(harness.model, "stream", stream)
    result = await harness.run("click the search button")
    assert result.status is RunStatus.FAILED
    assert harness.desktop.events == []


async def test_unexpected_errors_are_contained(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def broken() -> None:
        raise RuntimeError("private detail")

    monkeypatch.setattr(harness.providers.screen, "capture", broken)
    result = await harness.run("click the search button")
    assert result.status is RunStatus.FAILED
    assert "private" not in result.message


async def test_known_limitation_clicks_a_stale_position(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Baseline behaviour: the button moves during inference, the click misses, nobody notices."""
    _before_answer(harness, monkeypatch, lambda: harness.desktop.move_widget("Search", x=20, y=20))
    result = await harness.run("click the search button")
    assert harness.received == [("click", None)]
    assert result.status is RunStatus.COMPLETED


async def test_provider_self_cancellation_is_a_failed_run(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def cancelled(request: ModelRequest) -> AsyncIterator[str]:
        yield "{"
        raise asyncio.CancelledError

    monkeypatch.setattr(harness.model, "stream", cancelled)
    result = await harness.run("click the search button")
    assert result.status is RunStatus.FAILED
    assert "cancel" in result.message.lower() and not harness.received


async def test_unresponsive_dispatch_blocks_a_second_run(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    gate = asyncio.Event()
    calls = 0

    async def stubborn(action: Action, region: Rect) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            try:
                await gate.wait()
            except asyncio.CancelledError:
                await gate.wait()

    monkeypatch.setattr(harness.executor, "execute", stubborn)
    try:
        first = await harness.run("click the search button", settings={"action_timeout_s": 0.05})
        assert first.steps[0].outcome is Outcome.UNKNOWN
        second = await harness.run("click the search button")
        assert calls == 1 and second.status is RunStatus.STOPPED
    finally:
        gate.set()


async def test_sequential_encoding_does_not_block_the_loop(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    from skypulse.inference.prompt import build_request

    threads: list[int] = []

    def encode(*args: Any) -> ModelRequest:
        threads.append(threading.get_ident())
        return build_request(*args)

    monkeypatch.setattr("skypulse.agents.sequential.build_request", encode)
    result = await harness.run("click the search button")
    assert result.status is RunStatus.COMPLETED
    assert threads and threading.get_ident() not in threads
