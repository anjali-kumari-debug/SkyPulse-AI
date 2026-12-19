"""Moonshine streaming speech recognition, running entirely on this computer.

Its official documentation describes live, incremental input: audio chunks of any length
go in, text is revised while the user speaks, and voice detection completes each phrase.
https://moonshine-voice.readthedocs.io/en/latest/using/transcription/
"""

import asyncio
from collections.abc import AsyncIterator, Callable
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, override

import numpy as np

from skypulse.errors import ProviderError
from skypulse.models import AudioChunk, ProviderHealth, Transcript
from skypulse.providers.base import SpeechRecognizer

UPDATE_S = 0.1
OPERATION_TIMEOUT_S = 5.0
LOAD_TIMEOUT_S = 120.0  # First use may include a model download.
OPTIONS = {
    # Defaults are 0.5 s each. Shorter values give fresher text and quicker phrase ends, but
    # too short a window splits commands at natural pauses. See docs/LISTENER.md.
    "transcription_interval": str(UPDATE_S),
    "vad_window_duration": "0.2",
    "return_audio_data": "false",
}


class MoonshineSpeech(SpeechRecognizer):
    name = "moonshine"

    def __init__(self) -> None:
        # Recognition blocks for up to about 100 ms, so it gets a thread of its own. One
        # thread also means the library is never used from two threads at once.
        self._worker: ThreadPoolExecutor | None = None
        self._retiring: Future[None] | None = None
        self._transcriber: Any = None
        self._stream: Any = None
        self._updates: list[tuple[int, str, bool]] = []  # Line ID, text, complete
        self._utterance = 0
        self._line: int | None = None

    async def _run[T](self, work: Callable[[], T], *, loading: bool = False) -> T:
        worker = self._worker
        if worker is None:
            raise ProviderError("Speech recognition is not started")
        try:
            async with asyncio.timeout(LOAD_TIMEOUT_S if loading else OPERATION_TIMEOUT_S):
                return await asyncio.get_running_loop().run_in_executor(worker, work)
        except TimeoutError:
            # A native call cannot be killed. Serialize eventual cleanup behind it
            # and prevent any new input from queuing on the stalled worker.
            if self._worker is worker:
                self._retire(worker)
            raise ProviderError("Speech recognition timed out") from None
        except ProviderError:
            raise
        except Exception as error:
            raise ProviderError(f"Speech recognition failed: {error}") from None

    @override
    async def start(self) -> None:
        """Load the model. The first use downloads it; later runs work offline."""
        if self._worker is None:
            if self._retiring and not self._retiring.done():
                raise ProviderError("The previous speech worker is still stopping")
            self._worker = ThreadPoolExecutor(1, thread_name_prefix="speech")
            await self._run(self._load, loading=True)

    def _retire(self, worker: ThreadPoolExecutor) -> Future[None]:
        self._worker = None
        self._retiring = worker.submit(self._unload)
        worker.shutdown(wait=False)
        return self._retiring

    @override
    async def close(self) -> None:
        if worker := self._worker:
            cleanup = self._retire(worker)
            try:
                async with asyncio.timeout(OPERATION_TIMEOUT_S):
                    await asyncio.shield(asyncio.wrap_future(cleanup))
            except TimeoutError:
                raise ProviderError("Speech cleanup timed out") from None

    @override
    async def health(self) -> ProviderHealth:
        ready = self._worker is not None and self._transcriber is not None
        return ProviderHealth(name=self.name, healthy=ready, detail="" if ready else "not started")

    @override
    async def transcribe(self, audio: AsyncIterator[AudioChunk]) -> AsyncIterator[Transcript]:
        until: int | None = None
        await self._run(self._open)
        try:
            async for chunk in audio:
                if chunk.after_gap:
                    if self._line is not None:
                        yield Transcript(
                            utterance_id=self._utterance, text="", is_final=True, aborted=True
                        )
                    await self._run(self._open)
                until = chunk.captured_at_ns
                for update in await self._run(lambda chunk=chunk: self._feed(chunk)):  # type: ignore[misc]
                    yield self._transcript(update, until)
            for update in await self._run(self._finish):
                yield self._transcript(update, until)
        finally:
            if self._worker:
                await self._run(self._discard)

    def _transcript(self, update: tuple[int, str, bool], until: int | None) -> Transcript:
        line, text, complete = update
        if line != self._line:
            self._utterance += 1
        self._line = None if complete else line
        return Transcript(
            utterance_id=self._utterance,
            text=" ".join(text.split()),
            is_final=complete,
            audio_until_ns=until,
        )

    # Everything below runs on the worker thread.

    def _load(self) -> None:
        from moonshine_voice import Transcriber, get_model_for_language

        path, arch = get_model_for_language("en")
        self._transcriber = Transcriber(model_path=path, model_arch=arch, options=OPTIONS)

    def _unload(self) -> None:
        self._discard()
        if self._transcriber:
            self._transcriber.close()
            self._transcriber = None

    def _open(self) -> None:
        self._discard()
        if self._transcriber is None:
            raise ProviderError("Speech recognition is not started")
        self._stream = self._transcriber.create_stream(update_interval=UPDATE_S)
        self._stream.add_listener(self._on_event)
        self._stream.start()

    def _discard(self) -> None:
        if self._stream:
            self._stream.close()
            self._stream = None
        self._line = None
        self._updates = []

    def _on_event(self, event: Any) -> None:
        kind = type(event).__name__
        if kind in ("LineStarted", "LineTextChanged", "LineCompleted"):
            self._updates.append((event.line.line_id, event.line.text, kind == "LineCompleted"))

    def _feed(self, chunk: AudioChunk) -> list[tuple[int, str, bool]]:
        samples = np.frombuffer(chunk.samples, dtype="<i2").astype(np.float32) / 32768
        self._stream.add_audio(samples.tolist(), chunk.sample_rate)
        return self._take()

    def _finish(self) -> list[tuple[int, str, bool]]:
        self._stream.stop()
        return self._take()

    def _take(self) -> list[tuple[int, str, bool]]:
        updates, self._updates = self._updates, []
        return updates
