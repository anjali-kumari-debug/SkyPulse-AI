"""Screen and desktop providers for the local test page.

Chrome runs with a temporary profile, separate from the user's own. Every network request is
blocked, and input goes to this page only, so no macOS permissions are needed.
"""

import asyncio
from base64 import b64decode
from importlib.resources import files
from io import BytesIO
from time import perf_counter_ns
from typing import Any, assert_never, override

from PIL import Image
from playwright.async_api import (
    Browser,
    CDPSession,
    Error,
    Page,
    Playwright,
    Route,
    async_playwright,
)

from skypulse.errors import PolicyError, ProviderError
from skypulse.execution.policy import require_button_match, require_field_match
from skypulse.models import (
    Action,
    Click,
    Frame,
    Key,
    NoAction,
    Point,
    PressKey,
    ProviderHealth,
    Rect,
    Scroll,
    Stop,
    TypeText,
)
from skypulse.providers.base import DesktopExecutor, ScreenCapture
from skypulse.state import StopLatch

URL = "http://testapp.skypulse.invalid/"  # Never resolved: the page is served from memory.
APP_ID = "skypulse.testapp"
REGION = Rect(x=0, y=0, width=1000, height=650)
PIXELS_PER_SCROLL = 100
DEVTOOLS_TIMEOUT_S = 0.15  # Normally takes 17 to 35 ms.
KEYS = {
    Key.ENTER: "Enter",
    Key.TAB: "Tab",
    Key.SPACE: "Space",
    Key.BACKSPACE: "Backspace",
    Key.UP: "ArrowUp",
    Key.DOWN: "ArrowDown",
    Key.LEFT: "ArrowLeft",
    Key.RIGHT: "ArrowRight",
}


class BrowserSession:
    def __init__(self, latch: StopLatch, *, headless: bool) -> None:
        self._latch = latch
        self._headless = headless
        self._playwright: Playwright | None = None
        self._browser: Browser | None = None
        self._page: Page | None = None
        self._devtools: CDPSession | None = None

    @property
    def page(self) -> Page:
        if self._page is None or self._page.is_closed():
            raise ProviderError("The test app window is not open")
        return self._page

    @property
    def is_open(self) -> bool:
        return self._page is not None and not self._page.is_closed()

    async def start(self) -> None:
        if self._playwright:
            return
        html = files("skypulse.providers.browser").joinpath("testapp.html").read_text("utf-8")

        async def serve(route: Route) -> None:
            if route.request.url == URL:
                await route.fulfill(body=html, content_type="text/html; charset=utf-8")
            else:
                await route.abort()

        def escape_pressed() -> None:
            self._latch.trigger("Esc pressed in the test app")

        self._playwright = await async_playwright().start()
        try:
            # Ctrl+C is the agent's emergency stop, so it must not kill the browser first.
            self._browser = await self._playwright.chromium.launch(
                channel="chrome", headless=self._headless, handle_sigint=False
            )
            context = await self._browser.new_context(
                viewport={"width": REGION.width, "height": REGION.height},
                device_scale_factor=1,
                service_workers="block",
                accept_downloads=False,
            )
            await context.route("**/*", serve)
            page = await context.new_page()
            await page.expose_function("skypulseEmergencyStop", escape_pressed)
            await page.goto(URL)
            self._devtools = await context.new_cdp_session(page)
            self._page = page
        except Error as error:
            await self.close()
            reason = str(error).splitlines()[0]
            raise ProviderError(f"Could not open the test app in Google Chrome: {reason}") from None

    async def close(self) -> None:
        browser, playwright = self._browser, self._playwright
        self._page = self._browser = self._playwright = self._devtools = None
        try:
            if browser:
                await browser.close()
        finally:
            if playwright:
                await playwright.stop()

    async def screenshot(self) -> bytes:
        """A PNG. Asking Chrome directly takes one display frame; Playwright's own takes two."""
        if self._devtools is None or not self.is_open:
            raise ProviderError("The test app window is not open")
        try:
            async with asyncio.timeout(DEVTOOLS_TIMEOUT_S):
                shot = await self._devtools.send(
                    "Page.captureScreenshot", {"format": "png", "optimizeForSpeed": True}
                )
            return b64decode(shot["data"])
        except TimeoutError:
            # Chrome never answers if the page reloads at the wrong moment.
            return await self.page.screenshot(type="png")

    def app_id(self) -> str:
        return APP_ID if self.page.url == URL else "unknown"

    def health(self, name: str) -> ProviderHealth:
        detail = "" if self.is_open else "test app is not open"
        return ProviderHealth(name=name, healthy=self.is_open, detail=detail)

    async def events(self) -> list[dict[str, Any]]:
        """What the page actually received. The agent never reads this; tests and demos do."""
        result: list[dict[str, Any]] = await self.page.evaluate("window.testapp.events")
        return result


def _decode_png(png: bytes) -> tuple[int, int, bytes]:
    with Image.open(BytesIO(png)) as image:
        return image.width, image.height, image.convert("RGB").tobytes()


class BrowserScreen(ScreenCapture):
    name = "browser"

    def __init__(self, session: BrowserSession) -> None:
        self._session = session
        self._frame_id = 0

    @override
    async def start(self) -> None:
        await self._session.start()

    @override
    async def close(self) -> None:
        await self._session.close()

    @override
    async def health(self) -> ProviderHealth:
        return self._session.health(self.name)

    @override
    async def capture(self) -> Frame:
        captured_at_ns = perf_counter_ns()
        try:
            png = await self._session.screenshot()
        except Error:
            raise ProviderError("Could not capture the test app") from None
        width, height, pixels = await asyncio.to_thread(_decode_png, png)
        self._frame_id += 1
        return Frame(
            frame_id=self._frame_id,
            captured_at_ns=captured_at_ns,
            region=REGION,
            window_id=1,
            app_id=self._session.app_id(),
            width=width,
            height=height,
            pixels=pixels,
        )


class BrowserExecutor(DesktopExecutor):
    name = "browser"

    def __init__(self, session: BrowserSession) -> None:
        self._session = session

    @property
    def session(self) -> BrowserSession:
        return self._session

    @override
    async def start(self) -> None:
        await self._session.start()

    @override
    async def close(self) -> None:
        await self._session.close()

    @override
    async def health(self) -> ProviderHealth:
        return self._session.health(self.name)

    @override
    async def active_app(self) -> str:
        return self._session.app_id()

    @override
    async def check_target(self, action: Action, region: Rect) -> None:
        # Trusted control IDs from the isolated local page, never OCR or model labels.
        page = self._session.page
        if isinstance(action, TypeText):
            field = await page.evaluate(
                "([x, y]) => document.elementFromPoint(x, y)?.closest('input:enabled')?.id",
                region.center_of(action.box),
            )
            require_field_match(action, field)
        elif isinstance(action, Click):
            button = await page.evaluate(
                "([x, y]) => document.elementFromPoint(x, y)?.closest('button')?.id",
                region.center_of(action.box),
            )
            if button:
                require_button_match(action, button)
        elif isinstance(action, PressKey) and action.key in (Key.ENTER, Key.SPACE):
            if await page.evaluate("document.activeElement?.id === 'delete'"):
                raise PolicyError("Keyboard activation of Delete is blocked")

    @override
    async def execute(self, action: Action, region: Rect) -> None:
        try:
            match action:
                case Click():
                    await self._click(region.center_of(action.box))
                case TypeText():
                    await self._click(region.center_of(action.box))
                    # One character at a time, so an emergency stop can interrupt it.
                    for character in action.text:
                        await self._session.page.keyboard.type(character)
                case PressKey():
                    await self._session.page.keyboard.press(KEYS[action.key])
                case Scroll():
                    sign = 1 if action.direction == "down" else -1
                    await self._session.page.mouse.wheel(
                        0, sign * action.amount * PIXELS_PER_SCROLL
                    )
                case NoAction() | Stop():
                    pass
                case _:
                    assert_never(action)
        except Error:
            raise ProviderError("The test app did not accept the action") from None

    async def _click(self, point: Point) -> None:
        await self._session.page.mouse.click(*point)

    @override
    async def release_all(self) -> None:
        if self._session.is_open:
            await self._session.page.mouse.up()
