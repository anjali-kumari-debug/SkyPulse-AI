"""Connects audio, speech recognition and the intent store for one listening session."""

import asyncio
import logging
from collections import deque
from collections.abc import AsyncIterator
from contextlib import aclosing
from dataclasses import dataclass
from enum import StrEnum
from time import perf_counter_ns
from typing import Self

from skypulse.config import Settings
from skypulse.errors import ProviderError
from skypulse.execution.policy import SENSITIVE
from skypulse.models import AudioChunk, IntentStatus, Transcript
from skypulse.perception.audio import AudioSource, AudioState, LevelMeter
from skypulse.perception.intent import IntentStore
from skypulse.perception.interpret import normalize
from skypulse.providers.base import SpeechRecognizer
from skypulse.providers.registry import create_voice

logger = logging.getLogger(__name__)

# No action may start until this long after the last loud sample, so that a correction can
# still arrive. A natural "click save, actually, click cancel" has a pause of about 0.61 s.
QUIET_S = 0.65
# Save and sensitive operations can change persistent state. Allow a longer correction.
COMMIT_QUIET_S = 1.10

# While sound continues, the text is likely to change again, and a model request based on it
# would be wasted. Only affects preparation; acting always waits for QUIET_S.
PAUSE_S = 0.08


class MicStatus(StrEnum):
    OFF = "off"
    STARTING = "starting"
    LISTENING = "listening"
    HEARING = "hearing speech"
    NO_SIGNAL = "no signal"
    RECONNECTING = "reconnecting"
    FAILED = "failed"


@dataclass(frozen=True)
class UtteranceTiming:
    """Times of one finished utterance. Holds no text."""

    utterance_id: int
    started_ns: int  # First sign of speech from the recognizer.
    first_text_ns: int | None
    speech_end_ns: int | None  # Last loud audio. An estimate, less reliable in noise.
    final_ns: int
    audio_lag_ms: float | None  # From capturing the newest audio to the final text.
    committed: bool

    @property
    def end_to_final_ms(self) -> float | None:
        """How long the user waited after they stopped speaking."""
        return (self.final_ns - self.speech_end_ns) / 1e6 if self.speech_end_ns else None


class VoiceListener:
    """Use once: ``async with VoiceListener(...) as listener``."""

    def __init__(
        self,
        audio: AudioSource,
        recognizer: SpeechRecognizer,
        store: IntentStore,
        *,
        stable_ms: int = 50,
        quiet_s: float = QUIET_S,
        manage_recognizer: bool = True,
    ) -> None:
        self.store = store
        self.meter = LevelMeter()
        self.timings: deque[UtteranceTiming] = deque(maxlen=200)
        self.heard = ""  # Latest text, for display only.
        self.error: str | None = None
        self._audio = audio
        self._recognizer = recognizer
        self._manage_recognizer = manage_recognizer
        self._stable_s = stable_ms / 1000
        self._quiet_s = quiet_s
        self._task: asyncio.Task[None] | None = None
        self._timer: asyncio.TimerHandle | None = None
        self._quiet: asyncio.TimerHandle | None = None
        self._started: dict[int, tuple[int, int | None]] = {}
        self._latest_id = 0
        self._starting = False

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        audio, recognizer = create_voice(settings)
        store = IntentStore(settings.voice_intent_ttl_s)
        return cls(audio, recognizer, store, stable_ms=settings.voice_stable_ms)

    @property
    def status(self) -> MicStatus:
        if self.error:
            return MicStatus.FAILED
        if self._starting:
            return MicStatus.STARTING
        if self._task is None or self._task.done():
            return MicStatus.OFF
        if self._audio.state is AudioState.RECONNECTING:
            return MicStatus.RECONNECTING
        if self._audio.state is AudioState.NO_SIGNAL:
            return MicStatus.NO_SIGNAL
        return MicStatus.HEARING if self.store.speaking else MicStatus.LISTENING

    async def __aenter__(self) -> Self:
        await self.start()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    async def start(self) -> None:
        if self._task or self._starting:
            raise RuntimeError("a VoiceListener can be started only once")
        self._starting = True
        try:
            # The model loads first, so no early words are lost while it does.
            if self._manage_recognizer:
                await self._recognizer.start()
            await self._audio.start()
        except BaseException as error:
            self.error = str(error) if isinstance(error, ProviderError) else "Could not start"
            await self._release()
            raise
        finally:
            self._starting = False
        self._task = asyncio.create_task(self._listen(), name="voice-listener")

    async def close(self) -> None:
        """Stop listening. Anything pending is cancelled rather than left to run later."""
        if self._task and not self._task.done():
            self._task.cancel()
            await asyncio.wait({self._task}, timeout=3)
        self._stop_timer()
        self.store.reset_speech()
        self._release_hold()
        await self._release()

    async def wait(self) -> None:
        """Wait until the audio ends or listening fails."""
        if self._task:
            await asyncio.wait({self._task})

    async def _listen(self) -> None:
        try:
            async with aclosing(self._recognizer.transcribe(self._metered())) as updates:  # type: ignore[type-var]
                async for update in updates:
                    self._handle(update)
        except asyncio.CancelledError:
            self.store.reset_speech()
            raise
        except ProviderError as error:
            self.error = str(error)
            logger.error("listening stopped", extra={"reason": self.error})
        except Exception:
            self.error = "Listening failed; see the log"
            logger.exception("listening failed")
        finally:
            self._stop_timer()
            if self.error:
                self.store.reset_speech()
            # An exhausted recording cannot contain a later correction.
            self._release_hold()

    async def _metered(self) -> AsyncIterator[AudioChunk]:
        async for chunk in self._audio.chunks():
            self.meter.add(chunk)
            if self.meter.last_voice_ns == chunk.captured_at_ns:
                self._hold_until(chunk.captured_at_ns, self._quiet_s)
            yield chunk

    def _hold_until(self, last_voice_ns: int, quiet_s: float) -> None:
        loop = asyncio.get_running_loop()
        age = (perf_counter_ns() - last_voice_ns) / 1e9
        deadline = loop.time() + max(0, quiet_s - age)
        if self._quiet:
            # A short burst of sound must not shorten a longer correction window.
            if self._quiet.when() >= deadline:
                return
            self._quiet.cancel()
        self.store.hold_for_audio(True)
        self._quiet = loop.call_at(deadline, self._release_hold)

    def _release_hold(self) -> None:
        if self._quiet:
            self._quiet.cancel()
            self._quiet = None
            self.store.hold_for_audio(False)

    def _handle(self, update: Transcript) -> None:
        if update.utterance_id < self._latest_id:
            return
        if update.utterance_id > self._latest_id:
            self._started.clear()
            self._latest_id = update.utterance_id
        elif not self._started:
            return  # Already finalized.
        before = self.store.current
        started, first_text = self._started.get(update.utterance_id, (update.emitted_at_ns, None))
        if update.text and first_text is None:
            first_text = update.emitted_at_ns
        self._started[update.utterance_id] = (started, first_text)

        last_voice = self.meter.last_voice_ns
        intent = self.store.apply(update, last_voice)
        self.heard = update.text

        if intent is not before:
            self._stop_timer()
            if intent and intent.status is IntentStatus.PARTIAL:
                loop = asyncio.get_running_loop()
                self._timer = loop.call_later(self._stable_s, self._mark_stable, intent.version)
        if update.is_final:
            del self._started[update.utterance_id]
            now = perf_counter_ns()
            committed = (
                intent is not None
                and intent.utterance_id == update.utterance_id
                and intent.status is IntentStatus.COMMITTED
            )
            if (
                committed
                and intent
                and last_voice is not None
                and ("save" in normalize(intent.text).split() or SENSITIVE.search(intent.text))
            ):
                # No await between committing and setting the hold. A slow final
                # can arrive after the original timer has already released.
                self._hold_until(last_voice, max(COMMIT_QUIET_S, self._quiet_s))
            self.timings.append(
                UtteranceTiming(
                    utterance_id=update.utterance_id,
                    started_ns=started,
                    first_text_ns=first_text,
                    speech_end_ns=last_voice,
                    final_ns=now,
                    audio_lag_ms=(now - update.audio_until_ns) / 1e6
                    if update.audio_until_ns
                    else None,
                    committed=committed,
                )
            )

    def _mark_stable(self, version: int) -> None:
        voice_ns = self.meter.last_voice_ns
        left = PAUSE_S - (perf_counter_ns() - voice_ns) / 1e9 if voice_ns else 0
        if left > 0:
            loop = asyncio.get_running_loop()
            self._timer = loop.call_later(left, self._mark_stable, version)
        else:
            self._timer = None
            self.store.mark_stable(version)

    def _stop_timer(self) -> None:
        if self._timer:
            self._timer.cancel()
            self._timer = None

    async def _release(self) -> None:
        resources = (self._audio, self._recognizer) if self._manage_recognizer else (self._audio,)
        for closing in resources:
            try:
                await closing.close()
            except Exception:
                logger.exception("could not release a voice provider")
