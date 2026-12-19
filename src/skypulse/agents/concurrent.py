"""Concurrent agent: observe, listen, infer and execute at the same time.

It uses the same model, prompt, schema, image settings and policy as the sequential baseline.
Only the order of work differs. See docs/CONCURRENCY.md for states and guarantees.
"""

import asyncio
import logging
from collections.abc import AsyncIterator, Sequence
from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass, field
from time import perf_counter_ns
from typing import Protocol, Self

from skypulse.agents.sequential import Confirm, Outcome, RunStatus, StepRecord, decline
from skypulse.config import Settings
from skypulse.errors import (
    EmergencyStopError,
    InvalidResponseError,
    ModelError,
    PolicyError,
    SkyPulseError,
    StageTimeoutError,
    SupersededError,
)
from skypulse.execution.executor import ActionExecutor
from skypulse.execution.policy import (
    completes,
    needs_confirmation,
    require_approved,
    require_new_input,
    require_requested_action,
)
from skypulse.execution.queue import ActionQueue, QueuedAction, Verdict
from skypulse.inference.prompt import build_request
from skypulse.inference.stream_parser import StreamParser
from skypulse.models import (
    Action,
    ActionEnvelope,
    Frame,
    Intent,
    IntentStatus,
    ModelRequest,
    NoAction,
    Stop,
)
from skypulse.perception.intent import IntentStore
from skypulse.perception.listener import VoiceListener
from skypulse.perception.observer import ScreenObserver
from skypulse.perception.source import ProviderSource
from skypulse.providers.registry import Providers, create_audio
from skypulse.state import StopLatch
from skypulse.trace import Event, EventLog, RequestInfo

logger = logging.getLogger(__name__)

RESULTS_KEPT = 100
_OUTCOMES = {
    Verdict.EXECUTED: Outcome.EXECUTED,
    Verdict.PLANNED: Outcome.PLANNED,
    Verdict.DECLINED: Outcome.PLANNED,
    Verdict.UNKNOWN: Outcome.UNKNOWN,
}


class FrameFeed(Protocol):
    """The newest frame. Provided by ScreenObserver, or by a plain buffer in tests."""

    def latest(self) -> Frame | None: ...

    async def wait_newer(self, after_id: int = 0) -> Frame: ...

    async def wait_closed(self) -> str: ...


@dataclass
class IntentResult:
    version: int
    status: RunStatus = RunStatus.FAILED
    steps: list[StepRecord] = field(default_factory=list)
    message: str = ""


class ConcurrentAgent:
    """Use once: ``async with ConcurrentAgent(...) as agent``. An emergency stop is final."""

    def __init__(
        self,
        providers: Providers,
        settings: Settings,
        latch: StopLatch,
        feed: FrameFeed,
        store: IntentStore | None = None,
        *,
        live: bool = False,
        confirm: Confirm = decline,
    ) -> None:
        self.store = store or IntentStore(settings.voice_intent_ttl_s)
        self.events = EventLog()
        self.results: dict[int, IntentResult] = {}
        self.fault: str | None = None  # Why the session cannot continue.
        self._model = providers.model
        self._settings = settings
        self._latch = latch
        self._feed = feed
        self._queue = ActionQueue(settings.action_queue_size)
        self._executor = ActionExecutor(
            providers,
            settings,
            latch,
            self.store,
            self._queue,
            self.events,
            live=live,
            confirm=confirm,
        )
        self._slots = asyncio.Semaphore(settings.max_inflight)
        self._requests: dict[asyncio.Task[None], int] = {}  # To intent version
        self._pursuits: dict[int, asyncio.Task[None]] = {}
        self._core: list[asyncio.Task[None]] = []
        self._ended = asyncio.Event()

    # Lifecycle

    async def __aenter__(self) -> Self:
        if self._core:
            raise RuntimeError("a ConcurrentAgent can be started only once")
        for name, work in (
            ("infer", self._schedule()),
            ("execute", self._executor.run()),
            ("watch-screen", self._watch_screen()),
            ("watch-stop", self._watch_stop()),
        ):
            task = asyncio.create_task(work, name=f"skypulse-{name}")
            task.add_done_callback(self._on_core_done)
            self._core.append(task)
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    async def close(self) -> None:
        """Stop everything, in an order that cannot start anything new. Safe to repeat."""
        self._ended.set()
        self.store.reset_speech()  # Cancels the intent, so nothing more can be claimed.
        tasks = {*self._core, *self._pursuits.values(), *self._requests}
        for task in tasks:
            task.cancel()
        if tasks:
            _, stuck = await asyncio.wait(tasks, timeout=3)
            if stuck:
                logger.error("tasks did not stop in time", extra={"count": len(stuck)})
        self._queue.discard(self.store.current.version if self.store.current else 0)
        await self._executor.release()

    async def wait_ended(self) -> None:
        """Wait for an emergency stop or a fault."""
        await self._ended.wait()

    def _end(self, fault: str | None = None) -> None:
        self.fault = self.fault or fault
        self._ended.set()
        self.store.cancel()

    def _on_core_done(self, task: asyncio.Task[None]) -> None:
        error = None if task.cancelled() else task.exception()
        if error:
            logger.error("a core task failed", exc_info=error)
            self._end("Unexpected error; see the log")
        elif not self._ended.is_set():
            # Without a scheduler or executor an accepted instruction could wait forever.
            self._end(f"{task.get_name()} stopped unexpectedly")

    async def _watch_stop(self) -> None:
        await self._latch.wait()
        self._end()
        if isinstance(self._feed, ScreenObserver):
            await asyncio.gather(self._feed.close(), self._executor.release())
        else:
            await self._executor.release()

    async def _watch_screen(self) -> None:
        """Notice at once if observation fails, even while idle. Never calls the model."""
        reason = await self._feed.wait_closed()
        self._end(None if self._latch.is_set else reason)

    # Use

    async def run(self, instruction: str) -> IntentResult:
        """Carry out one typed instruction. Expected failures are returned, not raised."""
        if self._ended.is_set() or self._latch.is_set:
            status = RunStatus.STOPPED if self._latch.is_set else RunStatus.FAILED
            return IntentResult(0, status, message=self.fault or "The session has ended")
        intent = self.store.submit(instruction)
        try:
            return await self.wait_result(intent.version)
        except asyncio.CancelledError:
            self.store.cancel(intent.version)
            raise

    async def wait_result(self, version: int) -> IntentResult:
        await self.store.wait_inactive(version)
        if pursuit := self._pursuits.get(version):
            await asyncio.wait({pursuit})
        return self.results.get(version) or IntentResult(
            version, RunStatus.SUPERSEDED, message="Replaced before it started"
        )

    # Inference: one pursuit at a time, and at most one per intent version

    async def _schedule(self) -> None:
        handled = 0
        speculated_utterance = 0
        while not self._ended.is_set():
            # Read the revision first: a change in between then wakes us instead of being lost.
            revision = self.store.revision
            intent = self.store.current
            if (
                intent is None
                or intent.version <= handled
                or not self._ready(intent)
                or (
                    intent.status is IntentStatus.STABLE
                    and intent.utterance_id == speculated_utterance
                )
            ):
                await self.store.wait_change(revision)
                continue
            # Changing drafts can waste a request on every pause. Reserve the
            # next request for the final words, even if the first draft was cancelled.
            if intent.status is IntentStatus.STABLE:
                speculated_utterance = intent.utterance_id
            handled = version = intent.version
            self.events.add(Event.INTENT_READY, version, detail=intent.status)
            pursuit = asyncio.create_task(self._pursue(version), name=f"pursue-{version}")
            self._pursuits[version] = pursuit
            replaced = asyncio.create_task(self.store.wait_inactive(version))
            try:
                await asyncio.wait({pursuit, replaced}, return_when=asyncio.FIRST_COMPLETED)
            finally:
                if not pursuit.done():
                    pursuit.cancel()
                self._cancel_requests(version)
                replaced.cancel()
                self._queue.discard(version)
            await asyncio.wait({pursuit})
            for old in [v for v in self._pursuits if v <= version - RESULTS_KEPT]:
                del self._pursuits[old]
                self.results.pop(old, None)

    def _cancel_requests(self, version: int) -> None:
        """Includes a response whose action was accepted but whose end is still arriving."""
        for task, owner in self._requests.items():
            if owner == version:
                task.cancel()

    def _ready(self, intent: Intent) -> bool:
        stable = self._settings.speculate and intent.status is IntentStatus.STABLE
        return stable or intent.status is IntentStatus.COMMITTED

    async def _pursue(self, version: int) -> None:
        result = IntentResult(version)
        try:
            result.status = await self._work(version, result)
        except asyncio.CancelledError:
            result.status = RunStatus.SUPERSEDED
            result.message = "The instruction was replaced, cancelled or expired"
        except SupersededError as error:
            result.status, result.message = RunStatus.SUPERSEDED, str(error)
        except EmergencyStopError as error:
            result.status, result.message = RunStatus.STOPPED, str(error)
        except SkyPulseError as error:
            result.message = str(error)
        except Exception:
            logger.exception("intent failed", extra={"intent_version": version})
            result.message = "Unexpected error; see the log"
        if self._latch.is_set:
            result.status, result.message = (
                RunStatus.STOPPED,
                f"Emergency stop: {self._latch.reason}",
            )
        elif self.fault:
            result.status, result.message = RunStatus.FAILED, self.fault
        elif self.store.expired(version):
            result.status = RunStatus.SUPERSEDED
            result.message = "Instruction expired before execution"
        self.results[version] = result
        self.events.add(Event.INTENT_FINISHED, version, detail=result.status)
        self.store.finish(version)

    async def _work(self, version: int, result: IntentResult) -> RunStatus:
        history: list[Action] = []
        for step in range(1, self._settings.max_steps + 1):
            action, frame, verdict = await self._step(version, step, history, result)
            if isinstance(action, Stop):
                result.message = action.reason
                return RunStatus.COMPLETED
            if isinstance(action, NoAction):
                await self._wait_for_change(frame)
            elif verdict is Verdict.PLANNED:
                return RunStatus.DRY_RUN
            elif verdict is Verdict.DECLINED:
                return RunStatus.DECLINED
            else:
                if completes(action, self._intent(version).text):
                    result.message = "done"
                    return RunStatus.COMPLETED
                history.append(action)
        result.message = f"Stopped after {self._settings.max_steps} steps without finishing"
        return RunStatus.MAX_STEPS

    async def _step(
        self, version: int, step: int, history: Sequence[Action], result: IntentResult
    ) -> tuple[Action, Frame, Verdict | None]:
        """Get one action and have it performed, asking again only when that is safe."""
        attempts = self._settings.model_retries + 1
        after_id = 0
        for attempt in range(1, attempts + 1):
            try:
                action, frame, info = await self._infer(version, step, attempt, history, after_id)
            except (ModelError, InvalidResponseError) as error:
                retryable = isinstance(error, InvalidResponseError) or error.retryable
                if attempt == attempts or not retryable:
                    raise
                await asyncio.sleep(self._settings.retry_delay_s * 2 ** (attempt - 1))
                continue

            if isinstance(action, Stop | NoAction):
                record = StepRecord(step, action, Outcome.PLANNED)
                if isinstance(action, NoAction):
                    result.steps.append(record)
                await self.store.wait_clear(version)  # The guess may have been premature.
                return action, frame, None

            record = StepRecord(step, action, Outcome.REJECTED)
            result.steps.append(record)
            try:
                require_new_input(action, history)
            except PolicyError:
                self.events.add(Event.ACTION_REJECTED, info, "duplicate", kind=action.kind)
                raise
            try:
                require_requested_action(action, self._intent(version).text)
            except PolicyError:
                self.events.add(Event.ACTION_REJECTED, info, "intent_mismatch", kind=action.kind)
                raise
            verdict, message = await self._submit(action, frame, info, record)
            if verdict is Verdict.STALE:
                after_id = frame.frame_id  # The old picture is known to be wrong.
            elif verdict is Verdict.EXPIRED:
                await self.store.wait_clear(version)  # Do not guess again while on hold.
            elif verdict in _OUTCOMES and verdict is not Verdict.UNKNOWN:
                return action, frame, verdict
            else:
                raise SkyPulseError(message or f"The action was not performed ({verdict})")
        raise SkyPulseError("The target kept changing, so nothing was done")

    async def _submit(
        self, action: Action, frame: Frame, info: RequestInfo, record: StepRecord
    ) -> tuple[Verdict, str]:
        intent = self._intent(info.intent_version)
        now = perf_counter_ns()
        envelope = ActionEnvelope(
            action=action,
            request_id=info.request_id,
            intent_version=info.intent_version,
            frame_id=frame.frame_id,
            step=info.step,
            attempt=info.attempt,
            created_at_ns=now,
            expires_at_ns=now + int(self._settings.action_ttl_s * 1e9),
        )
        item = QueuedAction(envelope, frame, needs_confirmation(action, intent.text))
        # A callback, so the record is right even if this pursuit has been cancelled by then.
        item.result.add_done_callback(
            lambda done: (
                None
                if done.cancelled()
                else setattr(record, "outcome", _OUTCOMES.get(done.result(), Outcome.REJECTED))
            )
        )
        await self._queue.put(item)
        self.events.add(Event.ACTION_QUEUED, envelope)
        return await asyncio.shield(item.result), item.message

    async def _infer(
        self, version: int, step: int, attempt: int, history: Sequence[Action], after_id: int
    ) -> tuple[Action, Frame, RequestInfo]:
        """Ask the model, and return its action as soon as it is complete."""
        timeout_s = self._settings.model_timeout_s
        try:
            async with asyncio.timeout(timeout_s):
                await self._slots.acquire()
        except TimeoutError:
            raise StageTimeoutError("Earlier model requests did not stop in time") from None

        task: asyncio.Task[None] | None = None
        answer: asyncio.Future[Action] = asyncio.get_running_loop().create_future()
        try:
            frame, request = await self._prepare(version, step, history, after_id)
            speculative = request.intent.status is IntentStatus.STABLE
            info = RequestInfo(
                version, frame.frame_id, step, attempt, speculative, frame.captured_at_ns
            )
            task = asyncio.create_task(self._read(request, info, answer))
            self._requests[task] = version
            task.add_done_callback(self._release_slot)
            # Enforce the deadline on the consumer too. A provider may swallow
            # CancelledError inside its stream, but cannot keep this intent waiting.
            try:
                async with asyncio.timeout(timeout_s):
                    return await answer, frame, info
            except TimeoutError:
                self.events.add(Event.REQUEST_FAILED, info, detail="StageTimeoutError")
                raise StageTimeoutError(f"The model took longer than {timeout_s:g} s") from None
        except BaseException:
            answer.cancel()
            if task:
                task.cancel()
            raise
        finally:
            if task is None:
                self._slots.release()

    def _release_slot(self, task: asyncio.Task[None]) -> None:
        self._requests.pop(task, None)
        self._slots.release()

    async def _prepare(
        self, version: int, step: int, history: Sequence[Action], after_id: int
    ) -> tuple[Frame, ModelRequest]:
        # Encoding runs off-loop. A frame or final transcript can replace the
        # snapshot during that work. Coalesce directly to the latest pair.
        try:
            async with asyncio.timeout(self._settings.capture_timeout_s):
                while True:
                    frame = await self._current_frame(after_id)
                    require_approved(frame.app_id, self._settings.approved_apps)
                    intent = self._intent(version)
                    request = await asyncio.to_thread(build_request, frame, intent, history, step)
                    latest = self._feed.latest()
                    if (
                        latest
                        and latest.frame_id == frame.frame_id
                        and self._intent(version) == intent
                    ):
                        return frame, request
        except TimeoutError:
            raise StageTimeoutError("No current screen image arrived in time") from None

    async def _read(
        self, request: ModelRequest, info: RequestInfo, answer: asyncio.Future[Action]
    ) -> None:
        """Read one response. Once ``answer`` is done or cancelled, nothing here has effect."""
        events, timeout_s = self.events, self._settings.model_timeout_s
        parser = StreamParser(self._model.decode_action)
        error: Exception
        try:
            self._intent(info.intent_version)
            events.add(Event.REQUEST_STARTED, info)
            started = False
            async with (
                asyncio.timeout(timeout_s),
                aclosing(self._model.stream(request)) as chunks,  # type: ignore[type-var]
            ):
                async for chunk in chunks:
                    # A correction can arrive before the scheduler gets its next turn.
                    if answer.cancelled() or not self.store.is_active(info.intent_version):
                        events.add(Event.REQUEST_DISCARDED, info)
                        return
                    if not started:
                        started = True
                        events.add(Event.FIRST_CHUNK, info)
                    if action := parser.feed(chunk):
                        if answer.done():
                            events.add(Event.REQUEST_DISCARDED, info)
                            return
                        events.add(Event.FIRST_COMMAND, info)
                        answer.set_result(action)
                parser.finish()
            events.add(Event.RESPONSE_COMPLETED, info)
            return
        except asyncio.CancelledError:
            events.add(Event.REQUEST_CANCELLED, info)
            if not answer.done():
                answer.set_exception(ModelError("The provider cancelled its response"))
            raise
        except TimeoutError:
            error = StageTimeoutError(f"The model took longer than {timeout_s:g} s")
        except SkyPulseError as problem:
            error = problem
        except Exception:
            logger.exception("model request failed")
            error = ModelError("The model request failed unexpectedly")
        events.add(Event.REQUEST_FAILED, info, detail=type(error).__name__)
        if not answer.done():
            answer.set_exception(error)

    # Helpers

    def _intent(self, version: int) -> Intent:
        self._latch.check()
        intent = self.store.current
        if self._ended.is_set() or intent is None or not self.store.is_active(version):
            raise SupersededError("The instruction was replaced or cancelled")
        return intent

    async def _current_frame(self, after_id: int) -> Frame:
        """The newest frame.

        Just after an action, prefer one captured later, so the model sees the result. If the
        screen stays the same for ``settle_s``, the existing frame is still correct.
        """
        # A target check proved this picture stale. Never fall back to it,
        # even if settling is disabled or capture falls behind.
        if after_id:
            return await self._feed.wait_newer(after_id)
        acted_ns = self._executor.acted_ns
        settled_ns = acted_ns + int(self._settings.settle_s * 1e9)
        while True:
            frame = self._feed.latest()
            remaining = (settled_ns - perf_counter_ns()) / 1e9
            if frame is None:
                return await self._feed.wait_newer()
            if frame.captured_at_ns >= acted_ns or remaining <= 0:
                return frame
            try:
                async with asyncio.timeout(remaining):
                    await self._feed.wait_newer(frame.frame_id)
            except TimeoutError:
                continue  # Re-read the latest image after settling.

    async def _wait_for_change(self, frame: Frame) -> None:
        """The model chose to wait. Asking again about the same picture would be pointless."""
        wait_s = self._settings.change_wait_s
        try:
            async with asyncio.timeout(wait_s):
                newest = frame
                while True:
                    newest = await self._feed.wait_newer(newest.frame_id)
                    if (
                        newest.app_id != frame.app_id
                        or newest.window_id != frame.window_id
                        or newest.region != frame.region
                        or newest.fingerprint != frame.fingerprint
                    ):
                        return
        except TimeoutError:
            raise StageTimeoutError(
                f"The model was waiting, but the screen did not change for {wait_s:g} s"
            ) from None


@dataclass(frozen=True)
class Session:
    agent: ConcurrentAgent
    observer: ScreenObserver
    listener: VoiceListener | None

    async def wait(self) -> str | None:
        """Wait until the session ends. Returns the reason if something failed."""
        waits = [asyncio.create_task(self.agent.wait_ended())]
        if self.listener:
            waits.append(asyncio.create_task(self.listener.wait()))
        try:
            await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in waits:
                task.cancel()
            await asyncio.gather(*waits, return_exceptions=True)
        return self.agent.fault or (self.listener.error if self.listener else None)


@asynccontextmanager
async def open_session(
    providers: Providers,
    settings: Settings,
    latch: StopLatch,
    *,
    live: bool = False,
    confirm: Confirm = decline,
    voice: bool = False,
) -> AsyncIterator[Session]:
    """Connect the observer, the optional listener and the agent. Providers must be started."""
    loop = asyncio.get_running_loop()
    source = ProviderSource(providers.screen, loop, settings.capture_timeout_s)
    store = IntentStore(settings.voice_intent_ttl_s)
    # Full-size images, because the baseline sends them too.
    async with (
        ScreenObserver(source, fps=settings.observe_fps) as observer,
        ConcurrentAgent(
            providers, settings, latch, observer, store, live=live, confirm=confirm
        ) as agent,
    ):
        if not voice:
            yield Session(agent, observer, None)
            return
        listener = VoiceListener(
            create_audio(settings),
            providers.speech,
            store,
            stable_ms=settings.voice_stable_ms,
            manage_recognizer=False,
        )
        async with listener:
            yield Session(agent, observer, listener)
