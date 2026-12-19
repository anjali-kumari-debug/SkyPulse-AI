"""Interfaces the rest of the application depends on.

Implementations that make blocking calls must run them in a worker thread.
"""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from skypulse.models import (
    Action,
    ActionAdapter,
    AudioChunk,
    Frame,
    ModelRequest,
    ProviderHealth,
    Rect,
    Transcript,
)


class Provider(ABC):
    """Lifecycle shared by all providers."""

    name: str

    async def start(self) -> None:  # noqa: B027 - optional hook
        """Acquire resources. Called once before use."""

    async def close(self) -> None:  # noqa: B027 - optional hook
        """Release resources. Must be safe to call more than once, or after a failed start."""

    @abstractmethod
    async def health(self) -> ProviderHealth:
        """Report readiness without side effects, cost or paid API calls."""


class ScreenCapture(Provider):
    @abstractmethod
    async def capture(self) -> Frame:
        """Capture the allowed window. Frame IDs must always increase."""


class SpeechRecognizer(Provider):
    @abstractmethod
    def transcribe(self, audio: AsyncIterator[AudioChunk]) -> AsyncIterator[Transcript]:
        """Yield updates for each utterance until the audio ends. See ``Transcript``.

        If a chunk has ``after_gap``, abort the current utterance: missing words could
        reverse its meaning.
        """


class ModelClient(Provider):
    @abstractmethod
    def stream(self, request: ModelRequest) -> AsyncIterator[str]:
        """Yield chunks of one JSON document: ``{"actions": [...]}``.

        Closing the iterator must cancel the request. Raise ``ModelError`` on failure.
        """

    def decode_action(self, raw: object) -> Action:
        """Validate one item of ``actions``. Override if the model uses another format."""
        return ActionAdapter.validate_python(raw)


class DesktopExecutor(Provider):
    async def check_target(self, action: Action, region: Rect) -> None:
        """Check the actual control before dispatch when the provider supports hit testing."""

    @abstractmethod
    async def execute(self, action: Action, region: Rect) -> None:
        """Perform one action. ``region`` is the area its box is relative to.

        Callers are responsible for version, staleness and policy checks.
        """

    @abstractmethod
    async def active_app(self) -> str:
        """Identify the app that would receive input right now."""

    @abstractmethod
    async def release_all(self) -> None:
        """Release held keys and mouse buttons. Used by the emergency stop."""
