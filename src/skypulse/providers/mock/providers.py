"""Mock implementations of the four provider interfaces."""

import asyncio
import json
import re
from collections.abc import AsyncIterator, Mapping, Sequence
from time import perf_counter_ns as _now
from typing import assert_never, override

from skypulse.execution.policy import require_button_match, require_field_match
from skypulse.models import (
    Action,
    AudioChunk,
    Click,
    Frame,
    ModelRequest,
    NoAction,
    PressKey,
    ProviderHealth,
    Rect,
    Scroll,
    Stop,
    Transcript,
    TypeText,
)
from skypulse.providers.base import (
    DesktopExecutor,
    ModelClient,
    Provider,
    ScreenCapture,
    SpeechRecognizer,
)
from skypulse.providers.mock.desktop import MockDesktop


class _MockProvider(Provider):
    name = "mock"

    def __init__(self) -> None:
        self.running = False

    @override
    async def start(self) -> None:
        self.running = True

    @override
    async def close(self) -> None:
        self.running = False

    @override
    async def health(self) -> ProviderHealth:
        detail = "" if self.running else "not started"
        return ProviderHealth(name=self.name, healthy=self.running, detail=detail)


class MockScreen(_MockProvider, ScreenCapture):
    def __init__(self, desktop: MockDesktop) -> None:
        super().__init__()
        self._desktop = desktop
        self._frame_id = 0

    @override
    async def capture(self) -> Frame:
        self._frame_id += 1
        return Frame(
            frame_id=self._frame_id,
            region=self._desktop.region,
            window_id=self._desktop.window_id,
            app_id=self._desktop.app_id,
            width=self._desktop.region.width,
            height=self._desktop.region.height,
            pixels=self._desktop.render(),
        )


class MockSpeech(_MockProvider, SpeechRecognizer):
    """Emits scripted updates as audio arrives.

    ``script`` pairs a chunk number with an update. Without one, ``text`` is revealed one
    word per chunk and finalized when the audio ends.
    """

    def __init__(
        self,
        text: str = "click the search button",
        script: Sequence[tuple[int, Transcript]] | None = None,
    ) -> None:
        super().__init__()
        self.text = text
        self.script = script

    @override
    async def transcribe(self, audio: AsyncIterator[AudioChunk]) -> AsyncIterator[Transcript]:
        words, count, open_id = self.text.split(), 0, None
        async for chunk in audio:
            count += 1
            if self.script is None:
                if count <= len(words):
                    yield Transcript(text=" ".join(words[:count]))
                continue
            if chunk.after_gap and open_id is not None:
                yield Transcript(utterance_id=open_id, text="", is_final=True, aborted=True)
                open_id = None
            for at, update in self.script:
                if at == count:
                    open_id = None if update.is_final else update.utterance_id
                    stamp = {"audio_until_ns": chunk.captured_at_ns, "emitted_at_ns": _now()}
                    yield update.model_copy(update=stamp)
        if self.script is None:
            yield Transcript(text=self.text, is_final=True)


class MockModel(_MockProvider, ModelClient):
    """Returns one scripted action per step, then ``stop``. Unknown instructions also stop."""

    def __init__(
        self,
        responses: Mapping[str, Sequence[Action]] | None = None,
        *,
        chunk_size: int = 16,
        chunk_delay_s: float = 0.0,
    ) -> None:
        super().__init__()
        if chunk_size < 1:
            raise ValueError("chunk_size must be at least 1")
        self.responses = dict(responses or {})
        self.chunk_size = chunk_size
        self.chunk_delay_s = chunk_delay_s
        self.calls = 0

    @override
    async def stream(self, request: ModelRequest) -> AsyncIterator[str]:
        self.calls += 1
        text = request.intent.text
        # Speech adds capitals and punctuation that the scripts do not have.
        plain = " ".join(re.findall(r"[\w']+", text.casefold()))
        script = self.responses.get(text) or self.responses.get(plain, ())
        action = script[request.step - 1] if request.step <= len(script) else Stop(reason="done")
        document = json.dumps({"actions": [action.model_dump(mode="json")]})
        for i in range(0, len(document), self.chunk_size):
            await asyncio.sleep(self.chunk_delay_s)
            yield document[i : i + self.chunk_size]


class MockDesktopExecutor(_MockProvider, DesktopExecutor):
    def __init__(self, desktop: MockDesktop) -> None:
        super().__init__()
        self._desktop = desktop
        self.releases = 0

    @override
    async def check_target(self, action: Action, region: Rect) -> None:
        if isinstance(action, Click | TypeText):
            hit = self._desktop.hit_test(region.center_of(action.box))
            if isinstance(action, TypeText):
                require_field_match(action, hit.label if hit and hit.kind == "text_field" else None)
            elif hit and hit.kind == "button":
                require_button_match(action, hit.label)

    @override
    async def execute(self, action: Action, region: Rect) -> None:
        match action:
            case Click():
                self._desktop.click(region.center_of(action.box))
            case TypeText():
                self._desktop.click(region.center_of(action.box))
                self._desktop.type_text(action.text)
            case PressKey():
                self._desktop.press_key(action.key)
            case Scroll():
                self._desktop.scroll(action.direction, action.amount)
            case NoAction() | Stop():
                pass
            case _:
                assert_never(action)

    @override
    async def active_app(self) -> str:
        return self._desktop.app_id

    @override
    async def release_all(self) -> None:
        self.releases += 1
