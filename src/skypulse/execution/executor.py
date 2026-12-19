"""The only code in concurrent mode that acts on the desktop. One action at a time."""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from time import perf_counter_ns

from skypulse.config import Settings
from skypulse.errors import PolicyError, SkyPulseError, SupersededError
from skypulse.execution.guard import still_valid
from skypulse.execution.policy import require_approved
from skypulse.execution.queue import ActionQueue, QueuedAction, Verdict
from skypulse.inference.prompt import describe
from skypulse.perception.intent import IntentStore
from skypulse.providers.registry import Providers
from skypulse.state import StopLatch, run_guarded
from skypulse.trace import Event, EventLog

logger = logging.getLogger(__name__)

CONFIRM_TIMEOUT_S = 30


class ActionExecutor:
    def __init__(
        self,
        providers: Providers,
        settings: Settings,
        latch: StopLatch,
        store: IntentStore,
        queue: ActionQueue,
        events: EventLog,
        *,
        live: bool,
        confirm: Callable[[str], Awaitable[bool]],
    ) -> None:
        self._desktop = providers.desktop
        self._screen = providers.screen
        self._settings = settings
        self._latch = latch
        self._store = store
        self._queue = queue
        self._events = events
        self._live = live
        self._confirm = confirm
        # Newest (version, step) sent to the desktop. Both only ever increase, so anything
        # not newer is a duplicate.
        self._last = (0, 0)
        self.acted_ns = 0  # When the last action ended.

    async def run(self) -> None:
        """Handle actions forever. One failure never stops the next action."""
        while True:
            item = await self._queue.get()
            message = ""
            try:
                verdict = await self._perform(item)
            except SupersededError:
                verdict = Verdict.SUPERSEDED
            except asyncio.CancelledError:
                item.resolve(Verdict.SUPERSEDED)
                raise
            except SkyPulseError as error:
                verdict, message = Verdict.FAILED, str(error)
            except Exception:
                logger.exception("action handling failed")
                verdict, message = Verdict.FAILED, "Unexpected error; see the log"
            if verdict not in {Verdict.EXECUTED, Verdict.UNKNOWN}:
                self._events.add(Event.ACTION_REJECTED, item.envelope, detail=verdict)
            item.resolve(verdict, message or item.message)

    async def _perform(self, item: QueuedAction) -> Verdict:
        envelope, settings = item.envelope, self._settings
        version, action = envelope.intent_version, envelope.action
        expires_ns, approved = envelope.expires_at_ns, not item.sensitive
        while True:
            if (version, envelope.step) <= self._last:
                return Verdict.DUPLICATE
            if refusal := await self._until_claimed(version, expires_ns):
                return refusal
            if not self._live:
                return Verdict.PLANNED
            if not approved:
                asked_ns = perf_counter_ns()
                approved = await self._bounded(
                    version,
                    lambda: self._confirm(describe(action)),
                    CONFIRM_TIMEOUT_S,
                    "Confirmation",
                )
                if not approved:
                    return Verdict.DECLINED
                # A person's thinking time does not age the action. The screen is checked next.
                expires_ns += perf_counter_ns() - asked_ns

            now = await self._bounded(
                version, self._screen.capture, settings.capture_timeout_s, "Screen capture"
            )
            active = await self._bounded(
                version,
                self._desktop.active_app,
                settings.action_timeout_s,
                "Checking the active app",
            )
            require_approved(active, {item.frame.app_id})
            require_approved(now.app_id, settings.approved_apps)
            if not still_valid(action, item.frame, now):
                return Verdict.STALE
            try:
                await self._bounded(
                    version,
                    lambda: self._desktop.check_target(action, item.frame.region),
                    settings.action_timeout_s,
                    "Checking the target",
                )
            except PolicyError:
                return Verdict.TARGET_MISMATCH
            if perf_counter_ns() >= expires_ns:
                return Verdict.EXPIRED
            if verdict := await self._dispatch(item, expires_ns):
                return verdict
            # Someone began to speak during the checks. Wait, then check everything again.

    async def _until_claimed(self, version: int, expires_ns: int) -> Verdict | None:
        """Hold the action until its intent is committed and nobody is speaking."""
        while True:
            revision = self._store.revision
            if self._store.claim(version):
                return None
            if not self._store.is_active(version):
                return Verdict.SUPERSEDED
            remaining = (expires_ns - perf_counter_ns()) / 1e9
            if remaining <= 0:
                return Verdict.EXPIRED
            try:
                async with asyncio.timeout(remaining):
                    await self._store.wait_change(revision)
            except TimeoutError:
                return Verdict.EXPIRED

    async def _dispatch(self, item: QueuedAction, expires_ns: int) -> Verdict | None:
        """Send the action, or return None if it may not start right now."""
        envelope = item.envelope
        sent = False
        returned = False

        async def act() -> Verdict | None:
            nonlocal sent, returned
            # The commit point. There is no await between these checks and the call, so no
            # other task can change the intent in between.
            self._latch.check()
            if perf_counter_ns() >= expires_ns:
                return Verdict.EXPIRED
            if not self._store.claim(envelope.intent_version):
                return None
            sent = True
            self._last = (envelope.intent_version, envelope.step)
            self._events.add(Event.ACTION_STARTED, envelope)
            try:
                await self._desktop.execute(envelope.action, item.frame.region)
            finally:
                returned = True
            return Verdict.EXECUTED

        try:
            verdict = await self._bounded(
                envelope.intent_version, act, self._settings.action_timeout_s, "The action"
            )
        except BaseException as error:
            if not sent:
                raise
            if not returned:
                # The desktop ignored cancellation beyond the cleanup deadline.
                # Further dispatch would overlap input with an unknown outcome.
                self._latch.trigger("The previous action did not stop")
            self.acted_ns = perf_counter_ns()
            self._events.add(Event.ACTION_INTERRUPTED, envelope)
            await self.release()
            if not isinstance(error, SkyPulseError):
                if not isinstance(error, Exception):
                    item.resolve(Verdict.UNKNOWN)
                    raise
                logger.exception("the action failed unexpectedly")
            item.message = str(error) if isinstance(error, SkyPulseError) else "The action failed"
            return Verdict.UNKNOWN
        if verdict is not Verdict.EXECUTED:
            return verdict
        self.acted_ns = perf_counter_ns()
        self._events.add(Event.ACTION_FINISHED, envelope)
        return Verdict.EXECUTED

    async def _bounded[T](
        self, version: int, work: Callable[[], Awaitable[T]], timeout_s: float, what: str
    ) -> T:
        """Abandon ``work`` on emergency stop, on timeout, or when the intent is replaced."""

        async def while_current() -> T:
            task = asyncio.ensure_future(work())
            replaced = asyncio.create_task(self._store.wait_inactive(version))
            try:
                await asyncio.wait({task, replaced}, return_when=asyncio.FIRST_COMPLETED)
                if task.cancelled():
                    # A child can cancel itself. Propagating its CancelledError
                    # would terminate the only executor and strand the next action.
                    raise SkyPulseError(f"{what} was cancelled by the provider")
                if task.done():
                    return task.result()
                raise SupersededError("The instruction was replaced")
            finally:
                task.cancel()
                replaced.cancel()
                await asyncio.wait({task, replaced}, timeout=0.5)

        return await run_guarded(while_current(), self._latch, timeout_s, what)

    async def release(self) -> None:
        """Let go of keys and mouse buttons."""
        if not self._live:
            return
        try:
            async with asyncio.timeout(2):
                await self._desktop.release_all()
        except Exception:
            logger.exception("could not release input devices")
