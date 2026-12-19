"""Where raw images come from. Sources block, so only the observer's thread may call them."""

import asyncio
import ctypes
import sys
import threading
from abc import ABC, abstractmethod
from concurrent.futures import CancelledError, Future
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, override

from skypulse.errors import ProviderError
from skypulse.models import Frame, Rect
from skypulse.providers.base import ScreenCapture

if TYPE_CHECKING:
    import mss  # Loaded only when the real screen is opened.


@dataclass(frozen=True, slots=True)
class RawImage:
    region: Rect  # Screen points
    width: int  # Pixels. May differ from the region on Retina displays.
    height: int
    data: bytes
    layout: Literal["BGRX", "RGB"] = "BGRX"
    app_id: str | None = None  # Unknown for a raw screen region.
    window_id: int = 0


class FrameSource(ABC):
    """``open``, ``grab`` and ``close`` are all called from one thread."""

    @abstractmethod
    def open(self) -> None: ...

    @abstractmethod
    def grab(self) -> RawImage: ...

    def interrupt(self) -> None:  # noqa: B027 - optional cancellation hook
        """Signal a pending grab from the owning event loop, if supported."""

    @abstractmethod
    def close(self) -> None:
        """Release resources. Must be safe after a failed ``open``."""


def has_screen_permission() -> bool:
    """Ask macOS directly. Without permission, capture still works but hides other windows."""
    if sys.platform != "darwin":
        return True
    path = "/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics"
    check = ctypes.CDLL(path).CGPreflightScreenCaptureAccess
    check.restype = ctypes.c_bool
    return bool(check())


class MssSource(FrameSource):
    """Captures one monitor, or a region inside it.

    On macOS, MSS asks for nominal resolution, so images are in points even on Retina
    displays. Nothing relies on that: the real image size is reported with each image.
    """

    def __init__(self, monitor: int = 1, region: Rect | None = None) -> None:
        self._monitor = monitor
        self._requested = region
        self._mss: mss.MSS | None = None
        self._region: Rect | None = None

    @override
    def open(self) -> None:
        if not has_screen_permission():
            raise ProviderError(
                "Screen recording is not allowed. Enable it in System Settings > "
                "Privacy & Security > Screen & System Audio Recording, then restart the app "
                "that runs SkyPulse"
            )
        import mss
        from mss.exception import ScreenShotError

        try:
            self._mss = mss.MSS()
            monitors = self._mss.monitors[1:]  # Entry 0 combines all monitors.
        except ScreenShotError as error:
            raise ProviderError(f"Could not access the screen: {error}") from None
        if not monitors:
            raise ProviderError("No display is available; it may be asleep or disconnected")
        if self._monitor > len(monitors):
            raise ProviderError(f"Monitor {self._monitor} not found; {len(monitors)} available")
        found = monitors[self._monitor - 1]
        screen = Rect(x=found["left"], y=found["top"], width=found["width"], height=found["height"])
        region = self._requested or screen
        # MSS accepts areas beyond the screen and fills them, which would hide a mistake.
        corner = (region.x + region.width - 1, region.y + region.height - 1)
        if not (screen.contains((region.x, region.y)) and screen.contains(corner)):
            raise ProviderError("The capture region must fit inside the selected monitor")
        self._region = region

    @override
    def grab(self) -> RawImage:
        if self._mss is None or self._region is None:
            raise ProviderError("Screen capture is not open")
        from mss.exception import ScreenShotError

        r = self._region
        try:
            shot = self._mss.grab({"left": r.x, "top": r.y, "width": r.width, "height": r.height})
        except ScreenShotError as error:
            raise ProviderError(f"Screen capture failed: {error}") from None
        return RawImage(r, shot.width, shot.height, shot.bgra)

    @override
    def close(self) -> None:
        if self._mss is not None:
            self._mss.close()
            self._mss = None


class ProviderSource(FrameSource):
    """Lets the observer watch the approved app through its screen provider.

    Providers belong to the event loop, so each grab runs there and only this thread waits.
    """

    def __init__(
        self, screen: ScreenCapture, loop: asyncio.AbstractEventLoop, timeout_s: float = 5
    ) -> None:
        self._screen = screen
        self._loop = loop
        self._timeout_s = timeout_s
        self._lock = threading.Lock()
        self._pending: Future[Frame] | None = None
        self._stopped = False

    @override
    def interrupt(self) -> None:
        with self._lock:
            self._stopped = True
            if self._pending:
                self._pending.cancel()

    @override
    def open(self) -> None: ...

    @override
    def grab(self) -> RawImage:
        with self._lock:
            if self._stopped:
                raise ProviderError("Screen capture stopped")
            capture = asyncio.run_coroutine_threadsafe(self._screen.capture(), self._loop)
            self._pending = capture
        try:
            frame = capture.result(self._timeout_s)
        except CancelledError:
            raise ProviderError("Screen capture cancelled") from None
        except TimeoutError:
            capture.cancel()
            raise ProviderError("Screen capture took too long") from None
        finally:
            with self._lock:
                self._pending = None
        return RawImage(
            region=frame.region,
            width=frame.width,
            height=frame.height,
            data=frame.pixels,
            layout="RGB",
            app_id=frame.app_id,
            window_id=frame.window_id,
        )

    @override
    def close(self) -> None: ...
