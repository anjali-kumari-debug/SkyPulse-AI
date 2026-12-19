"""The latest thing the user wants, with a version that changes when its meaning does."""

import asyncio
import threading
from time import perf_counter_ns

from skypulse.errors import SupersededError
from skypulse.models import Intent, IntentStatus, Transcript
from skypulse.perception.interpret import Meaning, interpret, normalize

_ACTIVE = {
    IntentStatus.PARTIAL,
    IntentStatus.STABLE,
    IntentStatus.COMMITTED,
    IntentStatus.EXECUTING,
}


class IntentStore:
    """Thread-safe. Three rules keep speech from causing unwanted actions:

    1. Only a finished utterance can be acted on. Partial text never can.
    2. While the user is speaking, nothing may start: they may be correcting themselves.
    3. ``claim`` is the single gate. It checks and takes the intent in one step, so a
       correction cannot slip in between.
    """

    def __init__(self, ttl_s: float = 10) -> None:
        self._ttl_ns = int(ttl_s * 1e9)
        self._lock = threading.Lock()
        self._intent: Intent | None = None
        self._key = ""
        self._version = 0
        self._expired_version: int | None = None
        self._speaking: int | None = None  # Utterance in progress.
        self._audio_hold = False
        self._finished = 0  # Newest finished utterance, to ignore late duplicates.
        self._revision = 0
        self._waiters: set[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = set()

    # Reading

    @property
    def current(self) -> Intent | None:
        with self._lock:
            return self._intent

    @property
    def speaking(self) -> bool:
        with self._lock:
            return self._speaking is not None

    @property
    def revision(self) -> int:
        with self._lock:
            return self._revision

    async def wait_change(self, after: int) -> int:
        """Wait until something changed since revision ``after``, and return the newest one."""
        while True:
            waiter = (asyncio.get_running_loop(), asyncio.Event())
            with self._lock:
                if self._revision > after:
                    return self._revision
                self._waiters.add(waiter)
            try:
                await waiter[1].wait()
            finally:
                with self._lock:
                    self._waiters.discard(waiter)

    def is_active(self, version: int) -> bool:
        """False once this version is done, cancelled or replaced. It never becomes true again."""
        with self._lock:
            intent = self._intent
            return bool(intent and intent.version == version and intent.status in _ACTIVE)

    def expired(self, version: int) -> bool:
        """Distinguish a missed dispatch deadline from a user correction."""
        with self._lock:
            return self._expired_version == version

    async def wait_inactive(self, version: int) -> None:
        while True:
            revision = self.revision
            if not self.is_active(version):
                return
            await self.wait_change(revision)

    async def wait_clear(self, version: int) -> None:
        """Wait until the user has finished speaking and this version is committed."""
        while True:
            revision = self.revision
            with self._lock:
                intent, quiet = self._intent, self._speaking is None and not self._audio_hold
            if intent is None or intent.version != version or intent.status not in _ACTIVE:
                raise SupersededError("The instruction was replaced")
            if quiet and intent.status in {IntentStatus.COMMITTED, IntentStatus.EXECUTING}:
                return
            await self.wait_change(revision)

    # Acting

    def submit(self, text: str) -> Intent:
        """Accept a typed instruction as it is. It is final, so it is committed at once."""
        with self._lock:
            self._version += 1
            self._key = normalize(text)
            intent = Intent(version=self._version, utterance_id=0, text=" ".join(text.split()))
            return self._commit(intent, intent.text, None)

    def hold_for_audio(self, active: bool) -> None:
        """Block dispatch during fresh audio, including gaps between recognizer lines."""
        with self._lock:
            if active != self._audio_hold:
                self._audio_hold = active
                self._changed()

    def claim(self, version: int) -> bool:
        """Ask to perform one action for this version, immediately before doing it.

        Call it again before every further action of the same instruction.
        """
        with self._lock:
            intent = self._intent
            if (
                intent is None
                or intent.version != version
                or self._speaking is not None
                or self._audio_hold
            ):
                return False
            if intent.status is IntentStatus.COMMITTED:
                committed = intent.committed_at_ns or 0
                if perf_counter_ns() - committed > self._ttl_ns:
                    self._expired_version = version
                    self._set(intent, IntentStatus.CANCELLED)
                    return False
                self._set(intent, IntentStatus.EXECUTING)
                return True
            return intent.status is IntentStatus.EXECUTING

    def finish(self, version: int) -> None:
        """The instruction is complete, whether it succeeded or not."""
        with self._lock:
            intent = self._intent
            if intent and intent.version == version and intent.status in _ACTIVE:
                self._set(intent, IntentStatus.DONE)

    def cancel(self, version: int | None = None) -> None:
        """A cancelled caller may withdraw only its own instruction."""
        with self._lock:
            if version is None or (self._intent and self._intent.version == version):
                self._cancel()

    # Listening

    def apply(self, update: Transcript, speech_end_ns: int | None = None) -> Intent | None:
        """Take in one transcript update and return the resulting intent."""
        with self._lock:
            if self._speaking is not None and update.utterance_id < self._speaking:
                # A late final cannot release the hold on a newer utterance.
                return self._intent
            if update.utterance_id <= self._finished:
                return self._intent  # Duplicate or late.
            if self._speaking != update.utterance_id:
                # A missing final must not keep a speculative draft alive. A repeat
                # of the same words now belongs to the newer utterance.
                if self._intent and self._intent.status in {
                    IntentStatus.PARTIAL,
                    IntentStatus.STABLE,
                }:
                    self._cancel()
                self._speaking = update.utterance_id
                self._changed()

            if update.aborted:
                self._cancel()  # The lost words might have been a correction.
            else:
                self._update(update, speech_end_ns)

            if update.is_final:
                self._finished = update.utterance_id
                self._speaking = None
                self._changed()
            return self._intent

    def mark_stable(self, version: int) -> None:
        """Called when the text has not changed for a moment."""
        with self._lock:
            intent = self._intent
            if intent and intent.version == version and intent.status is IntentStatus.PARTIAL:
                self._set(intent, IntentStatus.STABLE)

    def reset_speech(self) -> None:
        """Listening has ended, so nobody is speaking and nothing may remain pending."""
        with self._lock:
            self._speaking = None
            self._audio_hold = False
            self._cancel()

    # Internal; the lock is held.

    def _update(self, update: Transcript, speech_end_ns: int | None) -> None:
        heard = interpret(update.text)
        intent = self._intent
        active = intent is not None and intent.status in _ACTIVE
        own_draft = active and intent is not None and intent.utterance_id == update.utterance_id

        if heard.meaning is Meaning.CANCEL:
            self._cancel()
            return
        if heard.meaning is not Meaning.ACTION:
            # Chatter leaves an earlier instruction alone, but a new instruction replaces it
            # even if its target was not heard. A draft that did not survive to the end of
            # its own utterance was a wrong guess.
            if update.is_final and (own_draft or heard.meaning is Meaning.INCOMPLETE):
                self._cancel()
            return

        same = active and heard.key == self._key
        if same and intent is not None:
            if not own_draft and intent.status is IntentStatus.EXECUTING:
                # Said again after the first one started: a new request, once finished.
                if not update.is_final:
                    return
            elif not own_draft:
                # Repeated before anything happened: still one request, not two.
                return
            else:
                if update.is_final:
                    self._commit(intent, heard.instruction, speech_end_ns)
                return

        self._version += 1
        self._key = heard.key
        self._intent = Intent(
            version=self._version, utterance_id=update.utterance_id, text=heard.instruction
        )
        self._changed()
        if update.is_final:
            self._commit(self._intent, heard.instruction, speech_end_ns)

    def _commit(self, intent: Intent, text: str, speech_end_ns: int | None) -> Intent:
        committed = intent.model_copy(
            update={
                "status": IntentStatus.COMMITTED,
                "text": text,
                "speech_end_ns": speech_end_ns,
                "committed_at_ns": perf_counter_ns(),
            }
        )
        self._intent = committed
        self._changed()
        return committed

    def _cancel(self) -> None:
        if self._intent and self._intent.status in _ACTIVE:
            self._set(self._intent, IntentStatus.CANCELLED)

    def _set(self, intent: Intent, status: IntentStatus) -> None:
        self._intent = intent.model_copy(update={"status": status})
        self._changed()

    def _changed(self) -> None:
        self._revision += 1
        for loop, event in self._waiters:
            if not loop.is_closed():
                loop.call_soon_threadsafe(event.set)
        self._waiters.clear()
