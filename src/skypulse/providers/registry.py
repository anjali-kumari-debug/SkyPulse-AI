"""Chooses provider implementations from configuration.

To add one, implement its interface and add a factory to the matching table. Import
heavy libraries inside the factory so unused providers cost nothing.
"""

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING

from skypulse.config import Settings
from skypulse.models import Click, Key, PressKey, ProviderHealth, Scroll, TypeText
from skypulse.perception.audio import AudioSource, MockAudio
from skypulse.providers.base import (
    DesktopExecutor,
    ModelClient,
    Provider,
    ScreenCapture,
    SpeechRecognizer,
)
from skypulse.providers.mock import (
    MockDesktop,
    MockDesktopExecutor,
    MockModel,
    MockScreen,
    MockSpeech,
)
from skypulse.state import StopLatch

if TYPE_CHECKING:
    from skypulse.providers.browser import BrowserSession

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Context:
    """What factories may use. Screen and executor share one desktop or browser session."""

    settings: Settings
    mock_desktop: MockDesktop = field(default_factory=MockDesktop)
    latch: StopLatch = field(default_factory=StopLatch)

    @cached_property
    def browser(self) -> "BrowserSession":
        from skypulse.providers.browser import BrowserSession

        return BrowserSession(self.latch, headless=self.settings.browser_headless)


type Factory[P] = Callable[[Context], P]


def _mock_model(context: Context) -> MockModel:
    """Scripts for demos. The browser test page uses the same relative layout."""

    def click(label: str) -> Click:
        return Click(target_label=label, box=context.mock_desktop.box_for(label))

    def type_name(text: str) -> TypeText:
        return TypeText(target_label="Name", box=context.mock_desktop.box_for("Name"), text=text)

    return MockModel(
        {
            "click the search button": [click("Search")],
            "search for mira": [
                TypeText(
                    target_label="Query", box=context.mock_desktop.box_for("Query"), text="Mira"
                ),
                click("Search"),
            ],
            "click save": [click("Save")],
            "click cancel": [click("Cancel")],
            "type hello in the name field": [type_name("hello")],
            "enter asha as the name and save": [type_name("Asha"), click("Save")],
            "click save no cancel": [click("Cancel")],
            "scroll down": [Scroll(direction="down")],
            "press tab": [PressKey(key=Key.TAB)],
            "delete the record": [click("Delete")],
        }
    )


def _gemini(context: Context) -> ModelClient:
    from skypulse.providers.gemini import GeminiModel

    return GeminiModel(context.settings.gemini_api_key, context.settings.gemini_model)


def _groq(context: Context) -> ModelClient:
    from skypulse.providers.groq import GroqModel

    return GroqModel(context.settings.groq_api_key, context.settings.groq_model)


def _moonshine(_: Context) -> SpeechRecognizer:
    from skypulse.providers.moonshine import MoonshineSpeech

    return MoonshineSpeech()


def _microphone(_: Context) -> AudioSource:
    from skypulse.perception.microphone import Microphone

    return Microphone()


def _browser_screen(context: Context) -> ScreenCapture:
    from skypulse.providers.browser import BrowserScreen

    return BrowserScreen(context.browser)


def _browser_desktop(context: Context) -> DesktopExecutor:
    from skypulse.providers.browser import BrowserExecutor

    return BrowserExecutor(context.browser)


SCREENS: dict[str, Factory[ScreenCapture]] = {
    "mock": lambda c: MockScreen(c.mock_desktop),
    "browser": _browser_screen,
}
SPEECH: dict[str, Factory[SpeechRecognizer]] = {
    "mock": lambda c: MockSpeech(),
    "moonshine": _moonshine,
}
AUDIO: dict[str, Factory[AudioSource]] = {
    "mock": lambda c: MockAudio(realtime=True),
    "microphone": _microphone,
}
MODELS: dict[str, Factory[ModelClient]] = {
    "mock": _mock_model,
    "gemini": _gemini,
    "groq": _groq,
}
DESKTOPS: dict[str, Factory[DesktopExecutor]] = {
    "mock": lambda c: MockDesktopExecutor(c.mock_desktop),
    "browser": _browser_desktop,
}


class UnknownProviderError(ValueError):
    pass


def _create[P](role: str, name: str, table: Mapping[str, Factory[P]], context: Context) -> P:
    if name not in table:
        raise UnknownProviderError(
            f"Unknown {role} provider {name!r}. Available: {', '.join(sorted(table))}"
        )
    return table[name](context)


@dataclass(frozen=True)
class Providers:
    screen: ScreenCapture
    speech: SpeechRecognizer
    model: ModelClient
    desktop: DesktopExecutor
    latch: StopLatch | None = None

    def items(self) -> list[tuple[str, Provider]]:
        return [
            ("screen", self.screen),
            ("speech", self.speech),
            ("model", self.model),
            ("desktop", self.desktop),
        ]

    async def start(self) -> None:
        """Start every provider. If one fails, close them all and re-raise."""
        try:
            for _, provider in self.items():
                await provider.start()
        except BaseException:
            await self.close()
            raise

    async def close(self) -> None:
        """Close in reverse order. One failure must not stop the others from closing."""
        for role, provider in reversed(self.items()):
            try:
                await provider.close()
            except Exception:
                logger.exception("provider failed to close", extra={"role": role})

    async def health(self) -> dict[str, ProviderHealth]:
        report: dict[str, ProviderHealth] = {}
        for role, provider in self.items():
            try:
                report[role] = await provider.health()
            except Exception:
                logger.exception("health check failed", extra={"role": role})
                report[role] = ProviderHealth(
                    name=provider.name, healthy=False, detail="health check failed"
                )
        return report


def create_providers(
    settings: Settings,
    mock_desktop: MockDesktop | None = None,
    latch: StopLatch | None = None,
) -> Providers:
    context = Context(settings, mock_desktop or MockDesktop(), latch or StopLatch())
    return Providers(
        screen=_create("screen", settings.screen_provider, SCREENS, context),
        speech=_create("speech", settings.speech_provider, SPEECH, context),
        model=_create("model", settings.model_provider, MODELS, context),
        desktop=_create("desktop", settings.desktop_provider, DESKTOPS, context),
        latch=context.latch,
    )


def create_audio(settings: Settings) -> AudioSource:
    return _create("audio", settings.audio_provider, AUDIO, Context(settings))


def create_voice(settings: Settings) -> tuple[AudioSource, SpeechRecognizer]:
    """Audio input and speech recognition, for listening without an agent."""
    speech = _create("speech", settings.speech_provider, SPEECH, Context(settings))
    return create_audio(settings), speech
