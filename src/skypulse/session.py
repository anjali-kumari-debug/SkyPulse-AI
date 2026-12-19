"""One owner for a typed or spoken agent session, in either execution mode."""

import asyncio
from collections.abc import AsyncIterator, Mapping
from contextlib import AsyncExitStack, asynccontextmanager
from functools import partial

from skypulse.agents.concurrent import RESULTS_KEPT, ConcurrentAgent, IntentResult, open_session
from skypulse.agents.sequential import Confirm, RunResult, SequentialAgent, decline
from skypulse.config import Settings
from skypulse.errors import ProviderError
from skypulse.models import IntentStatus
from skypulse.perception.audio import AudioSource
from skypulse.perception.intent import IntentStore
from skypulse.perception.listener import QUIET_S, VoiceListener
from skypulse.perception.observer import ScreenObserver
from skypulse.providers.registry import Providers, create_audio, create_providers
from skypulse.state import StopLatch

# The baseline asks the model only after this, then checks for a correction again before
# acting. It already has more time than concurrent mode, so a longer wait would only slow it.
SEQUENTIAL_QUIET_S = 0.55

type Result = RunResult | IntentResult


class AgentSession:
    """Use through agent_session(). The selected mode stays fixed until exit."""

    def __init__(
        self,
        agent: SequentialAgent | ConcurrentAgent,
        providers: Providers,
        latch: StopLatch,
        listener: VoiceListener | None,
        observer: ScreenObserver | None = None,
    ) -> None:
        self.observer = observer
        self.agent = agent
        self.providers = providers
        self.listener = listener
        self._latch = latch
        self._serial = asyncio.Lock()
        self._completed: dict[int, RunResult] = {}
        self._monitor: asyncio.Task[str | None] | None = None
        self._closed = False

    @property
    def results(self) -> Mapping[int, Result]:
        if isinstance(self.agent, ConcurrentAgent):
            return self.agent.results
        return self._completed

    async def run(self, instruction: str) -> Result:
        if self._closed or self.listener:
            raise ProviderError("A typed command requires an active typed session")
        if isinstance(self.agent, ConcurrentAgent):
            return await self.agent.run(instruction)
        async with self._serial:
            if self._closed:
                raise ProviderError("Session closed")
            return await self.agent.run(instruction)

    def stop(self, reason: str = "Session stopped") -> None:
        self._latch.trigger(reason)

    async def wait(self) -> str | None:
        """Wait for a voice session to stop. A failed device returns its reason."""
        if self._monitor is None:
            raise ProviderError("Only voice sessions wait for audio")
        return await asyncio.shield(self._monitor)

    async def _sequential_voice(self, store: IntentStore, agent: SequentialAgent) -> None:
        # No speculation. Only one final transcript enters the baseline at a time.
        while not self._latch.is_set:
            revision, intent = store.revision, store.current
            if (
                intent is None
                or intent.status != IntentStatus.COMMITTED
                or not store.claim(intent.version)
            ):
                await store.wait_change(revision)
                continue
            version = intent.version
            result = await agent.run(
                intent.text, current=partial(store.claim, version), version=version
            )
            self._completed[version] = result
            if len(self._completed) > RESULTS_KEPT:
                del self._completed[next(iter(self._completed))]
            store.finish(version)

    async def _supervise(self, listener: VoiceListener) -> str | None:
        """Propagate device failure immediately, but drain a clean, finite recording."""
        audio = asyncio.create_task(listener.wait())
        stopped = asyncio.create_task(self._latch.wait())
        if isinstance(self.agent, ConcurrentAgent):
            engine = asyncio.create_task(self.agent.wait_ended())
        else:
            engine = asyncio.create_task(self._sequential_voice(listener.store, self.agent))
        tasks = {audio, stopped, engine}
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            if audio in done and not listener.error and not self._latch.is_set:
                intent = listener.store.current
                if (
                    intent
                    and not listener.store.speaking
                    and intent.status in {IntentStatus.COMMITTED, IntentStatus.EXECUTING}
                ):
                    drain = asyncio.create_task(listener.store.wait_inactive(intent.version))
                    tasks.add(drain)
                    await asyncio.wait(
                        {drain, stopped, engine}, return_when=asyncio.FIRST_COMPLETED
                    )
            if engine.done():
                engine.result()
            fault = self.agent.fault if isinstance(self.agent, ConcurrentAgent) else None
            return listener.error or fault
        finally:
            listener.store.reset_speech()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _close(self) -> None:
        self._closed = True
        if self._monitor:
            self._monitor.cancel()
            await asyncio.gather(self._monitor, return_exceptions=True)
        if self._serial.locked():
            self.stop()
            async with self._serial:
                pass  # Finish releasing input before closing the desktop.


@asynccontextmanager
async def agent_session(
    settings: Settings,
    *,
    live: bool = False,
    voice: bool = False,
    confirm: Confirm = decline,
    latch: StopLatch | None = None,
    providers: Providers | None = None,
    audio: AudioSource | None = None,
) -> AsyncIterator[AgentSession]:
    """Own all providers, including injected ones. Unwind even on partial startup."""
    # Browser Esc must reach the same latch even for injected providers.
    stop = latch or (providers.latch if providers else None) or StopLatch()
    stop.check()
    active = providers or create_providers(settings, latch=stop)

    async def start(resources: AsyncExitStack) -> AgentSession:
        await active.start()  # Providers.start rolls back a failed start itself.
        resources.push_async_callback(active.close)
        stop.check()
        agent: SequentialAgent | ConcurrentAgent
        observer = None
        if settings.mode == "concurrent":
            runtime = await resources.enter_async_context(
                open_session(active, settings, stop, live=live, confirm=confirm)
            )
            observer = runtime.observer
            agent = runtime.agent
            store = agent.store
        else:
            agent = SequentialAgent(active, settings, stop, live=live, confirm=confirm)
            store = IntentStore(settings.voice_intent_ttl_s)
        listener = None
        if voice:
            listener = await resources.enter_async_context(
                VoiceListener(
                    audio or create_audio(settings),
                    active.speech,
                    store,
                    stable_ms=settings.voice_stable_ms,
                    quiet_s=QUIET_S if settings.mode == "concurrent" else SEQUENTIAL_QUIET_S,
                    manage_recognizer=False,
                )
            )
        session = AgentSession(agent, active, stop, listener, observer)
        resources.push_async_callback(session._close)
        stop.check()
        if listener:
            session._monitor = asyncio.create_task(
                session._supervise(listener), name="skypulse-voice"
            )
        return session

    async with AsyncExitStack() as resources:
        # A blocked provider or audio device must not hide Ctrl+C or browser Esc.
        # Join the starter before unwinding the stack so it cannot register any
        # more resources after cleanup has begun.
        startup = asyncio.create_task(start(resources), name="skypulse-startup")
        stopped = asyncio.create_task(stop.wait(), name="skypulse-startup-stop")
        try:
            await asyncio.wait({startup, stopped}, return_when=asyncio.FIRST_COMPLETED)
            stop.check()
            session = startup.result()
        finally:
            stopped.cancel()
            startup.cancel()
            await asyncio.gather(startup, stopped, return_exceptions=True)
        stop.check()
        yield session
