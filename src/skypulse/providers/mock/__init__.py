"""Safe, deterministic providers. They never touch the real screen, microphone or network."""

from skypulse.providers.mock.desktop import MockDesktop, Widget
from skypulse.providers.mock.providers import (
    MockDesktopExecutor,
    MockModel,
    MockScreen,
    MockSpeech,
)

__all__ = [
    "MockDesktop",
    "MockDesktopExecutor",
    "MockModel",
    "MockScreen",
    "MockSpeech",
    "Widget",
]
