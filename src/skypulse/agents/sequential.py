"""Traditional sequential agent: the benchmark baseline.

Every stage waits for the one before it. While the model is thinking, nothing watches the
screen, so an action can land on a layout that has since changed. That is the behaviour the
concurrent agent will be compared against, so it is intentionally not fixed here.
"""

import asyncio
import logging
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import StrEnum
from time import perf_counter_ns

from skypulse.config import Settings
from skypulse.errors import (
    EmergencyStopError,
    InvalidResponseError,
    PolicyError,
    SkyPulseError,
    SupersededError,
)
from skypulse.execution.policy import (
    completes,
    needs_confirmation,
    require_approved,
    require_new_input,
    require_requested_action,
)
from skypulse.inference.parser import MAX_RESPONSE_CHARS, parse_response
from skypulse.inference.prompt import build_request, describe
from skypulse.models import Action, Frame, Intent, IntentStatus, ModelRequest, NoAction, Stop
from skypulse.providers.registry import Providers
from skypulse.state import StopLatch, run_guarded
from skypulse.trace import Event, EventLog, RequestInfo, Stage, Trace

logger = logging.getLogger(__name__)

type Confirm = Callable[[str], Awaitable[bool]]

CONFIRM_TIMEOUT_S = 30


class RunStatus(StrEnum):
    COMPLETED = "completed"  # The model chose stop. This does not prove the task succeeded.
    DRY_RUN = "dry_run"
    DECLINED = "declined"
    MAX_STEPS = "max_steps"
    STOPPED = "stopped"
    FAILED = "failed"
    SUPERSEDED = "superseded"  # Concurrent mode: replaced, cancelled or expired.


class Outcome(StrEnum):
    EXECUTED = "executed"
    PLANNED = "planned"  # Dry run or declined: never sent to the desktop.
    REJECTED = "rejected"  # Concurrent mode: failed a check, so never sent.
    UNKNOWN = "unknown"  # Interrupted while executing, so it may or may not have happened.


@dataclass
class StepRecord:
    step: int
    action: Action
    outcome: Outcome
    screen_changed: bool | None = None


@dataclass
class RunResult:
    status: RunStatus
    trace: Trace
    steps: list[StepRecord] = field(default_factory=list)
    message: str = ""


async def decline(_: str) -> bool:
    """Default confirmation: refuse, so nothing sensitive runs unattended."""
    return False


class SequentialAgent:
    def __init__(
        self,
        providers: Providers,
        settings: Settings,
        latch: StopLatch,
        *,
        live: bool = False,
        confirm: Confirm = decline,
    ) -> None:
        self._providers = providers
        self._settings = settings
        self._latch = latch
        self._live = live
        self._confirm = confirm
        self.events = EventLog()
        self.capture_times: deque[int] = deque(maxlen=300)
        self.preview: Frame | None = None
        self.preview_enabled = False

    async def run(
        self, instruction: str, *, current: Callable[[], bool] | None = None, version: int = 1
    ) -> RunResult:
        """Carry out one instruction. Expected failures are returned, not raised."""
        result = RunResult(RunStatus.FAILED, Trace())
        now = result.trace.start_ns
        intent = Intent(
            version=version,
            utterance_id=1,
            text=" ".join(instruction.split()),
            status=IntentStatus.COMMITTED,
            committed_at_ns=now,
        )
        self.events.add(Event.INTENT_READY, version, detail=intent.status)
        try:
            result.status = await self._loop(intent, result, current)
        except SupersededError as error:
            result.status, result.message = RunStatus.SUPERSEDED, str(error)
        except EmergencyStopError as error:
            result.status, result.message = RunStatus.STOPPED, str(error)
        except SkyPulseError as error:
            result.message = str(error)
        except Exception:
            logger.exception("sequential run failed", extra={"run_id": result.trace.run_id})
            result.message = "Unexpected error; see the log"
        finally:
            result.trace.end_ns = perf_counter_ns()
            self.events.add(Event.INTENT_FINISHED, version, detail=result.status)
            if self._live:
                await self._release()
        return result

    async def _loop(
        self, intent: Intent, result: RunResult, current: Callable[[], bool] | None
    ) -> RunStatus:
        trace, settings = result.trace, self._settings
        model, desktop = self._providers.model, self._providers.desktop
        history: list[Action] = []

        for step in range(1, settings.max_steps + 1):
            if current and not current():
                raise SupersededError("Voice instruction changed")
            with trace.stage(step, Stage.CAPTURE):
                frame = await self._capture()

            with trace.stage(step, Stage.PREPARE):
                request = await run_guarded(
                    asyncio.to_thread(build_request, frame, intent, history, step),
                    self._latch,
                    settings.capture_timeout_s,
                    "Preparing the screen image",
                )

            info = RequestInfo(intent.version, frame.frame_id, step, 1, False, frame.captured_at_ns)
            self.events.add(Event.REQUEST_STARTED, info)
            with trace.stage(step, Stage.MODEL):
                document = await run_guarded(
                    self._complete_response(request),
                    self._latch,
                    settings.model_timeout_s,
                    "The model",
                )

            self.events.add(Event.RESPONSE_COMPLETED, info)
            with trace.stage(step, Stage.VALIDATE):
                action = parse_response(document, model.decode_action)
                sensitive = needs_confirmation(action, intent.text)

            self.events.add(Event.FIRST_COMMAND, info)
            if isinstance(action, Stop):
                result.message = action.reason
                return RunStatus.COMPLETED

            record = StepRecord(step, action, Outcome.REJECTED)
            result.steps.append(record)
            if not isinstance(action, NoAction):
                self.events.add(Event.ACTION_QUEUED, info, kind=action.kind)
            try:
                require_new_input(action, history)
            except PolicyError:
                self.events.add(Event.ACTION_REJECTED, info, "duplicate", kind=action.kind)
                raise
            try:
                require_requested_action(action, intent.text)
            except PolicyError:
                self.events.add(Event.ACTION_REJECTED, info, "intent_mismatch", kind=action.kind)
                raise
            record.outcome = Outcome.PLANNED
            if not self._live:
                # Nothing will change on screen, so asking the model again is pointless.
                return RunStatus.DRY_RUN

            if not isinstance(action, NoAction):
                if sensitive:
                    with trace.stage(step, Stage.CONFIRM):
                        allowed = await run_guarded(
                            self._ask(describe(action)),
                            self._latch,
                            CONFIRM_TIMEOUT_S,
                            "Confirmation",
                        )
                    if not allowed:
                        self.events.add(Event.ACTION_REJECTED, info, "declined")
                        return RunStatus.DECLINED

                with trace.stage(step, Stage.EXECUTE):
                    active = await run_guarded(
                        desktop.active_app(),
                        self._latch,
                        settings.action_timeout_s,
                        "Checking the active app",
                    )
                    # Input must go to the approved app that the model was shown.
                    require_approved(active, {frame.app_id})
                    try:
                        await run_guarded(
                            desktop.check_target(action, frame.region),
                            self._latch,
                            settings.action_timeout_s,
                            "Checking the target",
                        )
                    except PolicyError:
                        record.outcome = Outcome.REJECTED
                        self.events.add(Event.ACTION_REJECTED, info, "target_mismatch")
                        raise
                    self._latch.check()
                    try:
                        await run_guarded(
                            self._dispatch(record, frame, current, info),
                            self._latch,
                            settings.action_timeout_s,
                            "The action",
                            stop_if_stuck=True,
                        )
                    except BaseException:
                        if record.outcome is Outcome.UNKNOWN:
                            self.events.add(Event.ACTION_INTERRUPTED, info)
                        raise
                    self.events.add(Event.ACTION_FINISHED, info)
                    record.outcome = Outcome.EXECUTED
                history.append(action)

            with trace.stage(step, Stage.OBSERVE):
                await run_guarded(
                    asyncio.sleep(settings.settle_s), self._latch, settings.settle_s + 1, "Settling"
                )
                after = await self._capture()
                record.screen_changed = after.pixels != frame.pixels
            if completes(action, intent.text):
                result.message = "done"
                return RunStatus.COMPLETED

        result.message = f"Stopped after {settings.max_steps} steps without finishing"
        return RunStatus.MAX_STEPS

    async def _dispatch(
        self,
        record: StepRecord,
        frame: Frame,
        current: Callable[[], bool] | None,
        info: RequestInfo,
    ) -> None:
        self._latch.check()
        if current and not current():
            record.outcome = Outcome.REJECTED
            raise SupersededError("Voice instruction changed")
        record.outcome = Outcome.UNKNOWN
        self.events.add(Event.ACTION_STARTED, info)
        await self._providers.desktop.execute(record.action, frame.region)

    async def _capture(self) -> Frame:
        frame = await run_guarded(
            self._providers.screen.capture(),
            self._latch,
            self._settings.capture_timeout_s,
            "Screen capture",
        )
        # Checked here so that an unapproved screen is never sent to the model.
        require_approved(frame.app_id, self._settings.approved_apps)
        self.capture_times.append(perf_counter_ns())
        if self.preview_enabled:
            self.preview = frame
        return frame

    async def _complete_response(self, request: ModelRequest) -> str:
        document = ""
        async for chunk in self._providers.model.stream(request):
            document += chunk
            if len(document) > MAX_RESPONSE_CHARS:
                raise InvalidResponseError("The model response was too long")
        return document

    async def _ask(self, description: str) -> bool:
        return await self._confirm(description)

    async def _release(self) -> None:
        try:
            async with asyncio.timeout(2):
                await self._providers.desktop.release_all()
        except Exception:
            logger.exception("could not release input devices")
