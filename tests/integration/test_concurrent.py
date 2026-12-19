"""Race conditions in concurrent mode.

Tests decide exactly when each model chunk, action and spoken word happens, through
``GatedModel``, ``GatedDesktop`` and the intent store. They wait for states, not for time.
"""

import asyncio
import json
import random
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, override
from uuid import uuid4

import pytest

from skypulse.agents.concurrent import ConcurrentAgent, open_session
from skypulse.agents.sequential import Outcome, RunStatus
from skypulse.config import Settings
from skypulse.errors import ModelError, ProviderError
from skypulse.execution.queue import QueuedAction, Verdict
from skypulse.inference.prompt import build_request
from skypulse.models import (
    Action,
    ActionEnvelope,
    Click,
    Frame,
    Intent,
    ModelRequest,
    NoAction,
    Rect,
    Scroll,
    Stop,
    Transcript,
    TypeText,
)
from skypulse.perception.buffer import LatestFrameBuffer
from skypulse.providers.mock import MockDesktop, MockDesktopExecutor, MockModel, MockScreen
from skypulse.providers.registry import Providers, create_providers
from skypulse.session import agent_session
from skypulse.state import StopLatch
from skypulse.trace import Event
from tests.waiting import until


def text_of(action: Action) -> str:
    return json.dumps({"actions": [action.model_dump(mode="json")]})


class Call:
    def __init__(self, request: ModelRequest) -> None:
        self.request = request
        self.chunks: asyncio.Queue[str | Exception | None] = asyncio.Queue()
        self.cancelled = False
        self.finished = False

    def say(self, *chunks: str | Exception, end: bool = True) -> None:
        for chunk in chunks:
            self.chunks.put_nowait(chunk)
        if end:
            self.chunks.put_nowait(None)

    def answer(self, action: Action) -> None:
        self.say(text_of(action))


class GatedModel(MockModel):
    """Each request waits for the test to answer it. ``stubborn`` ignores cancellation."""

    def __init__(self) -> None:
        super().__init__()
        self.requests: list[Call] = []
        self.active = self.peak = 0
        self.stubborn = False

    @override
    async def stream(self, request: ModelRequest) -> AsyncIterator[str]:
        call = Call(request)
        self.requests.append(call)
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            while True:
                try:
                    chunk = await call.chunks.get()
                except asyncio.CancelledError:
                    call.cancelled = True
                    if self.stubborn:
                        continue
                    raise
                if chunk is None:
                    return
                if isinstance(chunk, Exception):
                    raise chunk
                yield chunk
        finally:
            self.active -= 1
            call.finished = True


class GatedDesktop(MockDesktopExecutor):
    """Set ``gate`` to hold an action part-way."""

    def __init__(self, desktop: MockDesktop) -> None:
        super().__init__(desktop)
        self.gate: asyncio.Event | None = None
        self.started = 0
        self.active = self.peak = 0

    @override
    async def execute(self, action: Action, region: Rect) -> None:
        self.started += 1
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            if self.gate:
                await self.gate.wait()
            await super().execute(action, region)
        finally:
            self.active -= 1


class Rig:
    def __init__(self, **settings: Any) -> None:
        defaults: dict[str, Any] = {"settle_s": 0.02, "retry_delay_s": 0, "change_wait_s": 1}
        self.settings = Settings(**{**defaults, **settings})
        self.desktop = MockDesktop()
        self.model = GatedModel()
        self.executor = GatedDesktop(self.desktop)
        self.screen = MockScreen(self.desktop)
        base = create_providers(self.settings)
        self.providers = Providers(self.screen, base.speech, self.model, self.executor)
        self.latch = StopLatch()
        self.feed = LatestFrameBuffer()
        self.agent = self.make()

    def make(self, **options: Any) -> ConcurrentAgent:
        return ConcurrentAgent(
            self.providers,
            self.settings,
            self.latch,
            self.feed,
            **{"live": True, **options},
        )

    async def look(self) -> Frame:
        """Publish what the screen shows now."""
        frame = await self.screen.capture()
        self.feed.publish(frame)
        return frame

    def click(self, label: str) -> Click:
        return Click(target_label=label, box=self.desktop.box_for(label))

    def say(self, utterance: int, text: str, *, final: bool = True) -> None:
        self.agent.store.apply(Transcript(utterance_id=utterance, text=text, is_final=final))

    async def call(self, number: int) -> Call:
        await until(lambda: len(self.model.requests) >= number)
        return self.model.requests[number - 1]

    @property
    def clicked(self) -> list[str | None]:
        return [e.target for e in self.desktop.events if e.kind == "click"]

    def count(self, event: Event) -> int:
        return sum(r.event is event for r in self.agent.events.records)


@asynccontextmanager
async def running(rig: Rig) -> AsyncIterator[Rig]:
    await rig.look()
    async with rig.agent:
        yield rig
    assert rig.model.stubborn or rig.model.active == 0
    left = [t.get_name() for t in asyncio.all_tasks() if t.get_name().startswith("skypulse-")]
    assert left == []


async def settle(turns: int = 50) -> None:
    """Give every ready task many chances to run, to show that nothing more happens."""
    for _ in range(turns):
        await asyncio.sleep(0)
    await asyncio.sleep(0.03)


# The normal path


async def test_two_steps_then_stop() -> None:
    async with running(Rig()) as rig:
        run = asyncio.create_task(rig.agent.run("save as asha"))
        name = TypeText(target_label="Name", box=rig.desktop.box_for("Name"), text="Asha")
        (await rig.call(1)).answer(name)
        await until(lambda: rig.desktop.widget("Name").text == "Asha")
        await rig.look()
        (await rig.call(2)).answer(rig.click("Save"))
        call = await rig.call(3)
        assert "1. type_text" in call.request.prompt
        assert "2. click Save" in call.request.prompt
        call.answer(Stop(reason="done"))
        result = await run
        assert result.status is RunStatus.COMPLETED
        assert [s.outcome for s in result.steps] == [Outcome.EXECUTED] * 2
        assert rig.clicked == ["Name", "Save"]


async def test_acts_on_the_first_complete_command_before_the_stream_ends() -> None:
    async with running(Rig()) as rig:
        run = asyncio.create_task(rig.agent.run("click save"))
        call, text = await rig.call(1), text_of(rig.click("Save"))
        call.say(text[:-1], end=False)
        await until(lambda: rig.count(Event.FIRST_CHUNK) == 1)
        assert rig.count(Event.FIRST_COMMAND) == 0
        assert rig.desktop.events == []
        call.say(text[-1:], end=False)
        await until(lambda: rig.clicked == ["Save"])
        assert not call.finished
        call.say()
        (await rig.call(2)).answer(Stop())
        assert (await run).status is RunStatus.COMPLETED


async def test_events_carry_ids_and_are_in_order(tmp_path: Path) -> None:
    async with running(Rig()) as rig:
        run = asyncio.create_task(rig.agent.run("click save"))
        (await rig.call(1)).answer(rig.click("Save"))
        (await rig.call(2)).answer(Stop())
        version = (await run).version
        records = [r for r in rig.agent.events.of(version) if r.step in {None, 1}]
        order = [
            Event.INTENT_READY,
            Event.REQUEST_STARTED,
            Event.FIRST_CHUNK,
            Event.FIRST_COMMAND,
            Event.ACTION_QUEUED,
            Event.ACTION_STARTED,
            Event.ACTION_FINISHED,
        ]
        found = [r for r in records if r.event in order]
        assert [r.event for r in found] == order
        assert [r.at_ns for r in found] == sorted(r.at_ns for r in found)
        assert len({r.request_id for r in found[1:]}) == 1
        assert found[-1].action_id == found[-2].action_id is not None
        assert {r.frame_id for r in found[1:]} == {1}
        path = tmp_path / "run.jsonl"
        rig.agent.events.append_to(path)
        events = [json.loads(line) for line in path.read_text().splitlines()]
        by_name = {e["event"]: e for e in events if e["request_id"] == found[1].request_id}
        request, queued = by_name["request_started"], by_name["action_queued"]
        assert request["captured_at_ns"] <= request["at_ns"]
        assert by_name["first_command"]["at_ns"] <= queued["created_at_ns"] <= queued["at_ns"]
        assert queued["expires_at_ns"] - queued["created_at_ns"] == int(
            rig.settings.action_ttl_s * 1e9
        )
        for name in ("action_started", "action_finished"):
            assert by_name[name]["action_id"] == queued["action_id"]
            assert by_name[name]["expires_at_ns"] == queued["expires_at_ns"]
        assert "click save" not in path.read_text().lower()


async def test_dry_run_and_declined_actions_never_touch_the_desktop() -> None:
    rig = Rig()
    rig.agent = rig.make(live=False)
    async with running(rig):
        run = asyncio.create_task(rig.agent.run("click save"))
        (await rig.call(1)).answer(rig.click("Save"))
        assert (await run).status is RunStatus.DRY_RUN
    rig = Rig()
    async with running(rig):
        run = asyncio.create_task(rig.agent.run("delete it"))
        (await rig.call(1)).answer(rig.click("Delete"))
        assert (await run).status is RunStatus.DECLINED
        assert rig.executor.started == 0


@pytest.mark.parametrize("mode", ["sequential", "concurrent"])
async def test_a_single_scroll_is_not_repeated_by_an_eager_model(mode: str) -> None:
    """Seen live: the model scrolled three times for one "scroll down"."""
    desktop = MockDesktop()
    settings = Settings.model_validate({"settle_s": 0, "mode": mode})
    providers = create_providers(settings, desktop)
    assert isinstance(providers.model, MockModel)
    providers.model.responses["scroll down"] = [Scroll(direction="down")] * 5
    async with agent_session(settings, providers=providers, live=True) as session:
        result = await session.run("Scroll down.")
    assert result.status is RunStatus.COMPLETED
    assert [e.kind for e in desktop.events] == ["scroll"]
    assert providers.model.calls == 1


# When the model is asked


async def test_screen_changes_alone_never_call_the_model() -> None:
    async with running(Rig()) as rig:
        for x in range(50):
            rig.desktop.move_widget("Save", x, 100)
            await rig.look()
            await asyncio.sleep(0)
        await settle()
        assert rig.model.requests == []
        # A health monitor must not count as a consumer of any of the 51 frames.
        assert rig.feed.counts() == (51, 50)


async def test_wait_ignores_identical_republished_frames() -> None:
    async with running(Rig(change_wait_s=0.05, model_timeout_s=0.5)) as rig:
        run = asyncio.create_task(rig.agent.run("click save"))
        call = await rig.call(1)
        await rig.look()  # New ID and time, same pixels and window.
        call.answer(NoAction())
        result = await asyncio.wait_for(run, 2)
        assert "screen did not change" in result.message
        assert len(rig.model.requests) == 1
        assert not rig.desktop.events


async def test_wait_detects_identical_pixels_in_a_new_window() -> None:
    async with running(Rig()) as rig:
        run = asyncio.create_task(rig.agent.run("click save"))
        call = await rig.call(1)
        rig.desktop.window_id += 1
        latest = await rig.look()
        call.answer(NoAction())
        next_call = await rig.call(2)
        assert next_call.request.frame_id == latest.frame_id
        next_call.answer(Stop())
        assert (await run).status is RunStatus.COMPLETED


async def test_waiting_model_is_asked_again_only_after_a_change() -> None:
    async with running(Rig()) as rig:
        run = asyncio.create_task(rig.agent.run("click save"))
        (await rig.call(1)).answer(NoAction())
        await settle()
        assert len(rig.model.requests) == 1  # Nothing changed, so no second question
        for x in (10, 20, 30):  # A burst of changes is one question, about the last of them
            rig.desktop.move_widget("Save", x, 100)
            newest = await rig.look()
        call = await rig.call(2)
        assert call.request.frame_id == newest.frame_id
        call.answer(Stop())
        assert (await run).status is RunStatus.COMPLETED
        assert len(rig.model.requests) == 2


async def test_gives_up_if_the_screen_never_changes() -> None:
    async with running(Rig(change_wait_s=0.05)) as rig:
        run = asyncio.create_task(rig.agent.run("click save"))
        (await rig.call(1)).answer(NoAction())
        result = await run
        assert result.status is RunStatus.FAILED
        assert "did not change" in result.message


async def test_a_finished_intent_is_not_pursued_again() -> None:
    async with running(Rig()) as rig:
        run = asyncio.create_task(rig.agent.run("click save"))
        (await rig.call(1)).answer(Stop())
        await run
        rig.desktop.move_widget("Save", 10, 100)
        await rig.look()
        rig.say(1, "nice weather")
        await settle()
        assert len(rig.model.requests) == 1


async def test_a_burst_of_instructions_asks_only_about_the_last() -> None:
    async with running(Rig()) as rig:
        for utterance in range(1, 21):
            rig.say(utterance, f"click button {utterance}")
        call = await rig.call(1)
        assert call.request.intent.text == "click button 20"
        await settle()
        assert len(rig.model.requests) == 1


async def test_recheck_snapshot_after_encoding(monkeypatch: pytest.MonkeyPatch) -> None:
    async with running(Rig()) as rig:
        rig.desktop.move_widget("Save", 20, 20)
        newest = await rig.screen.capture()

        def encode(
            frame: Frame, intent: Intent, history: Sequence[Action], step: int
        ) -> ModelRequest:
            request = build_request(frame, intent, history, step)
            if frame.frame_id == 1:
                rig.feed.publish(newest)
                rig.say(1, "Click save.")
            return request

        monkeypatch.setattr("skypulse.agents.concurrent.build_request", encode)
        rig.say(1, "click save", final=False)
        rig.agent.store.mark_stable(1)
        call = await rig.call(1)
        assert call.request.frame_id == newest.frame_id
        assert call.request.intent.committed_at_ns is not None
        assert not rig.agent.events.of(1, Event.REQUEST_STARTED)[0].speculative
        call.answer(Stop())
        await rig.agent.wait_result(1)
        assert len(rig.model.requests) == 1


# Speculation


async def test_speculative_answer_waits_for_the_final_words() -> None:
    async with running(Rig()) as rig:
        rig.say(1, "click save", final=False)
        await settle()
        assert rig.model.requests == []  # Still changing
        rig.agent.store.mark_stable(1)
        (await rig.call(1)).answer(rig.click("Save"))
        await until(lambda: rig.count(Event.ACTION_QUEUED) == 1)
        await settle()
        assert rig.desktop.events == []
        rig.say(1, "Click save.")
        await until(lambda: rig.clicked == ["Save"])
        started = rig.agent.events.of(1, Event.REQUEST_STARTED)[0]
        assert started.speculative
        assert len(rig.agent.events.of(1, Event.INTENT_READY)) == 1


async def test_wrong_guess_is_discarded() -> None:
    async with running(Rig()) as rig:
        rig.say(1, "click delete", final=False)
        rig.agent.store.mark_stable(1)
        first = await rig.call(1)
        first.answer(rig.click("Delete"))
        await until(lambda: rig.count(Event.ACTION_QUEUED) == 1)
        rig.say(1, "click save")
        (await rig.call(2)).answer(rig.click("Save"))
        await until(lambda: rig.clicked == ["Save"])


async def test_speculation_can_be_turned_off() -> None:
    async with running(Rig(speculate=False)) as rig:
        rig.say(1, "click save", final=False)
        rig.agent.store.mark_stable(1)
        await settle()
        assert rig.model.requests == []
        rig.say(1, "click save")
        await rig.call(1)


# Stale answers and corrections


async def test_cancel_typed_run_withdraws_only_its_own_intent() -> None:
    async with running(Rig()) as rig:
        run = asyncio.create_task(rig.agent.run("click save"))
        first = await rig.call(1)
        run.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run
        assert not rig.agent.store.is_active(1)
        await until(lambda: first.cancelled)
        assert not rig.desktop.events

        older = asyncio.create_task(rig.agent.run("click save"))
        await rig.call(2)
        rig.say(1, "click cancel")
        older.cancel()
        with pytest.raises(asyncio.CancelledError):
            await older
        assert rig.agent.store.is_active(3)
        (await rig.call(3)).answer(rig.click("Cancel"))
        await until(lambda: rig.clicked == ["Cancel"])


async def test_cancellation_stops_the_tail_of_an_already_parsed_stream() -> None:
    async with running(Rig()) as rig:
        rig.say(1, "click save")
        call = await rig.call(1)
        call.say(text_of(Stop()), end=False)
        assert (await rig.agent.wait_result(1)).status is RunStatus.COMPLETED
        await until(lambda: call.cancelled)
        assert rig.model.active == 0


async def test_correction_during_inference_cancels_the_request() -> None:
    async with running(Rig()) as rig:
        rig.say(1, "click save")
        first = await rig.call(1)
        rig.say(2, "actually click cancel")
        await until(lambda: first.cancelled)
        (await rig.call(2)).answer(rig.click("Cancel"))
        await until(lambda: rig.clicked == ["Cancel"])
        assert rig.agent.results[1].status is RunStatus.SUPERSEDED
        assert rig.count(Event.REQUEST_CANCELLED) == 1


async def test_correction_and_response_in_same_turn_discard_old_command() -> None:
    async with running(Rig()) as rig:
        rig.say(1, "click save")
        first = await rig.call(1)
        first.answer(rig.click("Save"))
        rig.say(2, "click cancel")  # Before the stream reader resumes.
        second = await rig.call(2)
        assert not rig.agent.events.of(1, Event.FIRST_COMMAND)
        assert not rig.agent.events.of(1, Event.ACTION_QUEUED)
        assert rig.agent.events.of(1, Event.REQUEST_DISCARDED)
        second.answer(rig.click("Cancel"))
        await until(lambda: rig.clicked == ["Cancel"])


async def test_late_answer_is_discarded_if_the_provider_ignores_cancellation() -> None:
    rig = Rig()
    rig.model.stubborn = True
    async with running(rig):
        rig.say(1, "click save")
        first = await rig.call(1)
        rig.say(2, "click cancel")
        second = await rig.call(2)  # Not delayed by the stubborn one
        assert not first.finished
        first.answer(rig.click("Save"))
        await until(lambda: first.finished)
        await settle()
        assert rig.desktop.events == []
        assert rig.count(Event.REQUEST_DISCARDED) == 1
        second.answer(rig.click("Cancel"))
        await until(lambda: rig.clicked == ["Cancel"])
        (await rig.call(3)).answer(Stop())
        await until(lambda: 2 in rig.agent.results)


async def test_requests_in_flight_are_bounded_even_if_never_cancelled() -> None:
    rig = Rig(max_inflight=2)
    rig.model.stubborn = True
    async with running(rig):
        for utterance in range(1, 8):
            rig.say(utterance, f"click button {utterance}")
            await settle(10)
        assert rig.model.active == rig.model.peak == 2
        for call in rig.model.requests:
            call.say()
        newest = await rig.call(3)
        assert newest.request.intent.text == "click button 7"  # Skipped everything between
        assert rig.model.peak == 2
        newest.answer(rig.click("Save"))
        await until(lambda: rig.clicked == ["Save"])
        (await rig.call(4)).answer(Stop())
        await until(lambda: 7 in rig.agent.results)


async def test_correction_after_queueing_but_before_acting() -> None:
    """The new words arrive while the executor is taking its final look at the screen."""
    rig = Rig()
    original = rig.screen.capture

    async def capture() -> Frame:
        if rig.model.requests and rig.agent.store.is_active(1):
            rig.say(2, "click cancel")
        return await original()

    async with running(rig):
        rig.screen.capture = capture  # type: ignore[method-assign]
        rig.say(1, "click save")
        (await rig.call(1)).answer(rig.click("Save"))
        (await rig.call(2)).answer(rig.click("Cancel"))
        await until(lambda: rig.clicked == ["Cancel"])


async def test_speech_holds_an_action_and_chatter_releases_it() -> None:
    async with running(Rig()) as rig:
        rig.say(1, "click save")
        call = await rig.call(1)
        rig.say(2, "", final=False)
        call.answer(rig.click("Save"))
        await until(lambda: rig.count(Event.ACTION_QUEUED) == 1)
        await settle()
        assert rig.desktop.events == []
        rig.say(2, "nice weather")
        await until(lambda: rig.clicked == ["Save"])


async def test_expired_action_is_asked_again_once_the_user_is_quiet() -> None:
    async with running(Rig(action_ttl_s=0.03)) as rig:
        rig.say(1, "click save")
        call = await rig.call(1)
        rig.say(2, "", final=False)
        call.answer(rig.click("Save"))
        await until(lambda: rig.count(Event.ACTION_REJECTED) == 1)
        await settle()
        assert len(rig.model.requests) == 1  # No guessing during the hold
        rig.say(2, "nice weather")
        (await rig.call(2)).answer(rig.click("Save"))
        await until(lambda: rig.clicked == ["Save"])


async def test_moved_target_is_looked_up_again() -> None:
    """The situation the sequential baseline gets wrong."""
    async with running(Rig()) as rig:
        run = asyncio.create_task(rig.agent.run("click search"))
        call, old = await rig.call(1), rig.click("Search")
        rig.desktop.move_widget("Search", 20, 20)
        newest = await rig.look()
        call.answer(old)
        second = await rig.call(2)
        assert second.request.frame_id == newest.frame_id
        second.answer(rig.click("Search"))
        (await rig.call(3)).answer(Stop())
        result = await run
        assert rig.clicked == ["Search"]
        assert [s.outcome for s in result.steps] == [Outcome.REJECTED, Outcome.EXECUTED]


async def test_stale_retry_never_reuses_rejected_frame() -> None:
    async with running(Rig(settle_s=0, capture_timeout_s=0.1)) as rig:
        run = asyncio.create_task(rig.agent.run("click search"))
        call, old = await rig.call(1), rig.click("Search")
        rig.desktop.move_widget("Search", 20, 20)
        call.answer(old)  # The observer has not yet published the moved target.
        result = await asyncio.wait_for(run, 2)
        assert result.status is RunStatus.FAILED
        assert len(rig.model.requests) == 1
        assert not rig.desktop.events


async def test_target_that_never_holds_still_is_given_up() -> None:
    async with running(Rig(model_retries=1)) as rig:
        run = asyncio.create_task(rig.agent.run("click search"))
        for number in (1, 2):
            call, old = await rig.call(number), rig.click("Search")
            rig.desktop.move_widget("Search", 20 * number, 20)
            await rig.look()
            call.answer(old)
        result = await run
        assert result.status is RunStatus.FAILED
        assert "kept changing" in result.message
        assert rig.desktop.events == []


async def test_correction_interrupts_a_running_action() -> None:
    async with running(Rig()) as rig:
        rig.executor.gate = asyncio.Event()
        rig.say(1, "type hello in the name field")
        (await rig.call(1)).answer(rig.click("Name"))
        await until(lambda: rig.executor.active == 1)
        rig.say(2, "stop")
        await until(lambda: rig.executor.active == 0)
        await until(lambda: rig.executor.releases == 1)
        assert rig.desktop.events == []
        await until(lambda: rig.agent.results[1].steps[0].outcome is Outcome.UNKNOWN)


# Duplicates and the queue


def envelope(rig: Rig, version: int, step: int, label: str = "Save") -> ActionEnvelope:
    return ActionEnvelope(
        action=rig.click(label),
        request_id=uuid4(),
        intent_version=version,
        frame_id=1,
        step=step,
        expires_at_ns=2**62,
    )


async def test_the_same_step_is_never_performed_twice() -> None:
    async with running(Rig()) as rig:
        frame = await rig.look()
        rig.say(1, "click save")
        await rig.call(1)
        items = [QueuedAction(envelope(rig, 1, 1), frame, False) for _ in range(4)]
        for item in items:
            await rig.agent._queue.put(item)
        verdicts = [await item.result for item in items]
        assert verdicts == [Verdict.EXECUTED] + [Verdict.DUPLICATE] * 3
        assert rig.clicked == ["Save"]


async def test_saturated_queue_never_overlaps_and_is_cleared_by_a_correction() -> None:
    async with running(Rig(action_queue_size=2)) as rig:
        frame = await rig.look()
        rig.executor.gate = asyncio.Event()
        rig.say(1, "click save")
        await rig.call(1)
        items = [QueuedAction(envelope(rig, 1, step), frame, False) for step in range(1, 7)]
        puts = [asyncio.create_task(rig.agent._queue.put(i)) for i in items]
        await until(lambda: rig.executor.active == 1)
        await settle()
        assert len(rig.agent._queue) == 2
        assert sum(p.done() for p in puts) == 3  # One running, two waiting, three held back
        rig.say(2, "click cancel")
        rig.executor.gate.set()
        verdicts = [await asyncio.wait_for(i.result, 2) for i in items]
        assert verdicts[0] in {Verdict.UNKNOWN, Verdict.EXECUTED}
        assert set(verdicts[1:]) == {Verdict.SUPERSEDED}
        assert rig.executor.started == rig.executor.peak == 1


async def test_an_unconfirmed_action_is_never_repeated() -> None:
    async with running(Rig(action_timeout_s=0.05)) as rig:
        rig.executor.gate = asyncio.Event()
        run = asyncio.create_task(rig.agent.run("click save"))
        (await rig.call(1)).answer(rig.click("Save"))
        result = await run
        assert result.status is RunStatus.FAILED
        assert result.steps[0].outcome is Outcome.UNKNOWN
        await settle()
        assert (rig.executor.started, len(rig.model.requests)) == (1, 1)


async def test_desktop_ignoring_cancellation_blocks_further_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with running(Rig()) as rig:
        started, release, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()
        attempted: list[Action] = []

        async def stubborn(action: Action, region: Rect) -> None:
            attempted.append(action)
            started.set()
            try:
                await release.wait()
            except asyncio.CancelledError:
                await release.wait()
            finally:
                finished.set()

        monkeypatch.setattr(rig.executor, "execute", stubborn)
        rig.say(1, "click save")
        (await rig.call(1)).answer(rig.click("Save"))
        await asyncio.wait_for(started.wait(), 1)
        try:
            rig.say(2, "click cancel")
            (await rig.call(2)).answer(rig.click("Cancel"))
            await asyncio.wait_for(rig.agent.wait_ended(), 2)
            assert rig.latch.is_set
            assert attempted == [rig.click("Save")]
            assert not finished.is_set()
        finally:
            release.set()
            await asyncio.wait_for(finished.wait(), 1)


# Failures


async def test_temporary_model_errors_are_retried_within_a_limit() -> None:
    async with running(Rig(model_retries=2)) as rig:
        run = asyncio.create_task(rig.agent.run("click save"))
        (await rig.call(1)).say(ModelError("HTTP 503", retryable=True))
        (await rig.call(2)).say("not json at all")
        (await rig.call(3)).say(ModelError("HTTP 503", retryable=True))
        assert (await run).message == "HTTP 503"
        await settle()
        assert len(rig.model.requests) == 3


@pytest.mark.parametrize("kind", [ModelError, ValueError])
async def test_permanent_errors_fail_once_and_the_next_instruction_works(
    kind: type[Exception],
) -> None:
    async with running(Rig()) as rig:
        run = asyncio.create_task(rig.agent.run("click save"))
        (await rig.call(1)).say(kind("private detail") if kind is ValueError else kind("quota"))
        result = await run
        assert result.status is RunStatus.FAILED
        assert "private" not in result.message
        run = asyncio.create_task(rig.agent.run("click cancel"))
        (await rig.call(2)).answer(rig.click("Cancel"))
        (await rig.call(3)).answer(Stop())
        assert (await run).status is RunStatus.COMPLETED


@pytest.mark.parametrize("missing", [1, 2, 3])
async def test_truncated_response_does_nothing(missing: int) -> None:
    async with running(Rig(model_retries=0)) as rig:
        run = asyncio.create_task(rig.agent.run("click save"))
        (await rig.call(1)).say(text_of(rig.click("Save"))[:-missing])
        result = await run
        assert result.status is RunStatus.FAILED
        assert rig.desktop.events == []


async def test_error_after_an_accepted_command_changes_nothing() -> None:
    async with running(Rig()) as rig:
        run = asyncio.create_task(rig.agent.run("click save"))
        call, text = await rig.call(1), text_of(rig.click("Save"))
        call.say(text, ModelError("connection lost", retryable=True))
        (await rig.call(2)).answer(Stop())
        assert (await run).status is RunStatus.COMPLETED
        assert rig.clicked == ["Save"]


async def test_model_timeout() -> None:
    async with running(Rig(model_timeout_s=0.05)) as rig:
        result = await rig.agent.run("click save")
        assert "took longer than 0.05 s" in result.message
        await until(lambda: rig.model.active == 0)
        assert len(rig.model.requests) == 1


async def test_timeout_detaches_even_when_provider_ignores_cancellation() -> None:
    async with running(Rig(model_timeout_s=0.1)) as rig:
        rig.model.stubborn = True
        run = asyncio.create_task(rig.agent.run("click save"))
        first = await rig.call(1)
        try:
            result = await asyncio.wait_for(run, 2)
            assert result.status is RunStatus.FAILED
            assert "took longer" in result.message
            assert first.cancelled and rig.model.active == 1
            assert rig.count(Event.REQUEST_FAILED) == 1
        finally:
            rig.model.stubborn = False
            first.answer(rig.click("Save"))
        await until(lambda: first.finished)
        assert rig.count(Event.REQUEST_DISCARDED) == 1
        assert not rig.desktop.events


async def test_desktop_failure_is_isolated(monkeypatch: pytest.MonkeyPatch) -> None:
    async with running(Rig()) as rig:

        async def broken() -> str:
            raise RuntimeError("private detail")

        with monkeypatch.context() as patch:
            patch.setattr(rig.executor, "active_app", broken)
            run = asyncio.create_task(rig.agent.run("click save"))
            (await rig.call(1)).answer(rig.click("Save"))
            result = await run
            assert result.status is RunStatus.FAILED
            assert "private" not in result.message
        run = asyncio.create_task(rig.agent.run("click save"))
        (await rig.call(2)).answer(rig.click("Save"))
        (await rig.call(3)).answer(Stop())
        assert (await run).status is RunStatus.COMPLETED


@pytest.mark.parametrize("stage", ["active_app", "execute"])
async def test_provider_cancelling_its_own_call_does_not_kill_executor(
    stage: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with running(Rig()) as rig:

        async def cancelled(*args: object) -> None:
            raise asyncio.CancelledError

        with monkeypatch.context() as patch:
            patch.setattr(rig.executor, stage, cancelled)
            run = asyncio.create_task(rig.agent.run("click save"))
            (await rig.call(1)).answer(rig.click("Save"))
            result = await asyncio.wait_for(run, 1)
            assert result.status is RunStatus.FAILED
            expected = Outcome.UNKNOWN if stage == "execute" else Outcome.REJECTED
            assert result.steps[0].outcome is expected
        run = asyncio.create_task(rig.agent.run("click cancel"))
        (await rig.call(2)).answer(rig.click("Cancel"))
        (await rig.call(3)).answer(Stop())
        assert (await run).status is RunStatus.COMPLETED
        assert rig.clicked == ["Cancel"]


async def test_unexpected_executor_cancellation_ends_session() -> None:
    async with running(Rig()) as rig:
        run = asyncio.create_task(rig.agent.run("click save"))
        call = await rig.call(1)
        executor = next(t for t in rig.agent._core if t.get_name() == "skypulse-execute")
        executor.cancel()
        await asyncio.wait_for(rig.agent.wait_ended(), 1)
        assert (await run).status is RunStatus.FAILED
        await until(lambda: call.cancelled)
        assert rig.agent.fault
        assert not rig.desktop.events


async def test_unapproved_app_is_never_sent_to_the_model() -> None:
    rig = Rig()
    rig.desktop.app_id = "private.mail"
    async with running(rig):
        result = await rig.agent.run("click save")
        assert "not approved" in result.message
        assert rig.model.requests == []


async def test_lost_screen_ends_the_session() -> None:
    async with running(Rig()) as rig:
        run = asyncio.create_task(rig.agent.run("click save"))
        await rig.call(1)
        rig.feed.close("The screen went away")
        result = await run
        assert (result.status, result.message) == (RunStatus.FAILED, "The screen went away")
        await asyncio.wait_for(rig.agent.wait_ended(), 1)
        assert (await rig.agent.run("click save")).message == "The screen went away"


# Stopping


@pytest.mark.parametrize("acting", [False, True])
async def test_emergency_stop(acting: bool) -> None:
    async with running(Rig()) as rig:
        rig.executor.gate = asyncio.Event()
        run = asyncio.create_task(rig.agent.run("click save"))
        call = await rig.call(1)
        if acting:
            call.answer(rig.click("Save"))
            await until(lambda: rig.executor.active == 1)
        rig.latch.trigger("test")
        result = await asyncio.wait_for(run, 1)
        assert result.status is RunStatus.STOPPED
        await until(lambda: rig.executor.active == 0 and rig.model.active == 0)
        assert rig.desktop.events == []
        assert rig.executor.releases >= 1
        assert (await rig.agent.run("click save")).status is RunStatus.STOPPED
        assert len(rig.model.requests) == 1


@pytest.mark.parametrize("moment", ["idle", "inferring", "holding", "acting"])
async def test_shutdown_at_any_moment(moment: str) -> None:
    rig = Rig()
    async with running(rig):
        rig.executor.gate = asyncio.Event()
        if moment != "idle":
            rig.say(1, "click save")
            call = await rig.call(1)
            if moment == "holding":
                rig.say(2, "", final=False)
            if moment in {"holding", "acting"}:
                call.answer(rig.click("Save"))
                await until(lambda: rig.count(Event.ACTION_QUEUED) == 1)
            if moment == "acting":
                await until(lambda: rig.executor.active == 1)
    await rig.agent.close()
    assert rig.executor.active == 0
    assert rig.desktop.events == []


# Many random timings


@pytest.mark.parametrize("seed", range(5))
async def test_random_timings_never_act_on_an_old_instruction(seed: int) -> None:
    """200 random interleavings per seed of corrections, chunks, errors and slow actions."""
    rng = random.Random(seed)
    labels = ["Search", "Save", "Cancel"]
    violations: list[str] = []

    class RandomModel(GatedModel):
        @override
        async def stream(self, request: ModelRequest) -> AsyncIterator[str]:
            self.active += 1
            self.peak = max(self.peak, self.active)
            try:
                last = request.intent.text.split()[-1].capitalize()
                action = rig.click(last) if request.step == 1 else Stop()
                text = text_of(action)
                cut = rng.randrange(len(text))
                for chunk in (text[:cut], text[cut:]):
                    for _ in range(rng.randrange(6)):
                        await asyncio.sleep(0)
                    if rng.random() < 0.05:
                        raise ModelError("busy", retryable=True)
                    yield chunk
            finally:
                self.active -= 1

    class CheckedDesktop(GatedDesktop):
        @override
        async def execute(self, action: Action, region: Rect) -> None:
            intent = rig.agent.store.current
            assert isinstance(action, Click)
            wanted = intent.text.split()[-1].capitalize() if intent else None
            if action.target_label != wanted or rig.agent.store.speaking:
                violations.append(f"{action.target_label} instead of {wanted}")
            performed.append(intent.version if intent else 0)
            self.active += 1
            self.peak = max(self.peak, self.active)
            try:
                await asyncio.sleep(0)
            finally:
                self.active -= 1

    performed: list[int] = []
    rig = Rig(settle_s=0)
    rig.model = RandomModel()
    rig.executor = CheckedDesktop(rig.desktop)
    rig.providers = Providers(rig.screen, rig.providers.speech, rig.model, rig.executor)
    rig.agent = rig.make()
    async with running(rig):
        for utterance in range(1, 201):
            words = f"click {rng.choice(labels)}"
            rig.say(utterance, "", final=False)
            if rng.random() < 0.5:
                rig.say(utterance, words, final=False)
                current = rig.agent.store.current
                if current and rng.random() < 0.7:
                    rig.agent.store.mark_stable(current.version)
                for _ in range(rng.randrange(8)):
                    await asyncio.sleep(0)
            rig.say(utterance, words)
            if rng.random() < 0.3:
                await asyncio.sleep(0.002)
            for _ in range(rng.randrange(12)):
                await asyncio.sleep(0)
        await asyncio.sleep(0.1)
    assert violations == []
    assert performed, "nothing ran, so nothing was tested"
    assert len(performed) == len(set(performed)), "an instruction was performed twice"
    assert rig.executor.peak == 1
    assert rig.model.peak <= rig.settings.max_inflight


# The real observer and listener with mock devices


async def test_session_with_the_real_observer() -> None:
    settings = Settings(settle_s=0.1, observe_fps=30)
    desktop = MockDesktop()
    providers = create_providers(settings, desktop)
    async with open_session(providers, settings, StopLatch(), live=True) as session:
        result = await session.agent.run("enter asha as the name and save")
        assert result.status is RunStatus.COMPLETED
        assert desktop.widget("Name").text == "Asha"
        assert [e.target for e in desktop.events if e.kind == "click"] == ["Name", "Save"]
        assert session.observer.metrics().captured > 2


async def test_voice_session_from_audio_to_action(monkeypatch: pytest.MonkeyPatch) -> None:
    from skypulse.perception.audio import MockAudio
    from skypulse.providers.mock import MockSpeech
    from tests.integration.test_listener import final, part

    settings = Settings(settle_s=0.05, observe_fps=30)
    desktop = MockDesktop()
    base = create_providers(settings, desktop)
    script = [
        (2, part(1, "Click the")),
        (3, part(1, "Click the search button")),
        (12, final(1, "Click the search button.")),
        (13, part(2, "actually click")),
        (14, final(2, "Actually, click save no cancel.")),
    ]
    # The second utterance corrects the first before a slow model can answer it.
    assert isinstance(base.model, MockModel)
    base.model.chunk_delay_s = 0.02
    base.model.responses["click save no cancel"] = [
        Click(target_label="Cancel", box=desktop.box_for("Cancel"))
    ]
    providers = Providers(base.screen, MockSpeech(script=script), base.model, base.desktop)
    monkeypatch.setattr(
        "skypulse.agents.concurrent.create_audio", lambda _: MockAudio(realtime=True)
    )
    async with open_session(providers, settings, StopLatch(), live=True, voice=True) as session:

        def finished() -> bool:
            return any(r.status is RunStatus.COMPLETED for r in session.agent.results.values())

        await until(finished, 5)
    clicks = [e.target for e in desktop.events if e.kind == "click"]
    assert clicks[-1] == "Cancel"
    assert len(clicks) == len(set(clicks))


async def test_session_ends_when_the_screen_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(observe_fps=30)
    providers = create_providers(settings)
    async with open_session(providers, settings, StopLatch()) as session:

        async def broken() -> Frame:
            raise ProviderError("The window was closed")

        monkeypatch.setattr(providers.screen, "capture", broken)
        assert await asyncio.wait_for(session.wait(), 3) == "The window was closed"


async def test_revised_drafts_share_one_speculation_but_final_can_run() -> None:
    async with running(Rig()) as rig:
        rig.say(1, "click save", final=False)
        rig.agent.store.mark_stable(1)
        first = await rig.call(1)
        rig.say(1, "click search", final=False)
        rig.agent.store.mark_stable(2)
        await until(lambda: first.cancelled)
        await settle()
        assert len(rig.model.requests) == 1
        rig.say(1, "click search")
        (await rig.call(2)).answer(rig.click("Search"))
        await until(lambda: rig.clicked == ["Search"])
        assert not rig.agent.events.of(2, Event.REQUEST_STARTED)[0].speculative
