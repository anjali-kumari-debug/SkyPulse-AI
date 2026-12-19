"""Opt-in macOS smoke test. No global input, other windows or network services."""

import argparse
import asyncio
import base64
import sys
from io import BytesIO
from pathlib import Path
from time import perf_counter_ns
from typing import Literal, override

from PIL import Image

from skypulse.agents.sequential import RunStatus
from skypulse.config import Settings
from skypulse.errors import PolicyError, ProviderError
from skypulse.models import Action, Box, Click, Frame, ProviderHealth, Rect
from skypulse.providers.base import DesktopExecutor, ScreenCapture
from skypulse.providers.mock import MockModel, MockSpeech
from skypulse.providers.registry import Providers
from skypulse.session import agent_session

APP_ID = "skypulse.native.demo"
REGION = Rect(x=0, y=0, width=640, height=360)
SEARCH = Click(target_label="Search", box=Box(x_min=75, y_min=650, x_max=325, y_max=750))
COMMAND = "click the search button"


def _decode(encoded: str) -> tuple[int, int, bytes]:
    with Image.open(BytesIO(base64.b64decode(encoded, validate=True))) as image:
        return image.width, image.height, image.convert("RGB").tobytes()


class NativePanel(ScreenCapture, DesktopExecutor):
    """One AppKit child handles a fixed window-local protocol on its main thread."""

    name = APP_ID

    def __init__(self) -> None:
        self._child: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()
        self._frame_id = 0

    @override
    async def start(self) -> None:
        if self._child is not None:
            return  # The two provider slots share this panel.
        if sys.platform != "darwin":
            raise ProviderError("The AppKit demo requires macOS and Swift")
        self._child = await asyncio.create_subprocess_exec(
            "/usr/bin/swift",
            str(Path(__file__).with_name("NativeDemo.swift")),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            limit=4 * 1024 * 1024,
        )
        async with asyncio.timeout(90):  # Swift may need to build its module cache.
            await self.count()

    async def _request(self, line: str) -> str:
        async with self._lock:
            child = self._child
            if child is None or child.returncode is not None or not child.stdin or not child.stdout:
                raise ProviderError("Native panel unavailable")
            try:
                child.stdin.write((line + "\n").encode())
                await child.stdin.drain()
                response = (await child.stdout.readline()).decode().strip()
            except BaseException:
                # An unread response must never be consumed by a later request.
                child.stdin.close()
                raise
            if response in ("", "closed", "error"):
                raise ProviderError("Native panel closed or could not render")
            return response

    @override
    async def close(self) -> None:
        child, self._child = self._child, None
        if child:
            if child.stdin:
                child.stdin.close()
            try:
                await asyncio.wait_for(child.wait(), 3)
            except TimeoutError:
                child.kill()
                await child.wait()

    @override
    async def health(self) -> ProviderHealth:
        ready = self._child is not None and self._child.returncode is None
        return ProviderHealth(name=self.name, healthy=ready, detail="" if ready else "closed")

    async def count(self) -> int:
        return int(await self._request("count"))

    @override
    async def capture(self) -> Frame:
        started = perf_counter_ns()
        data = await self._request("snapshot")
        width, height, pixels = await asyncio.to_thread(_decode, data)
        self._frame_id += 1
        return Frame(
            frame_id=self._frame_id,
            region=REGION,
            app_id=APP_ID,
            window_id=1,
            captured_at_ns=started,
            width=width,
            height=height,
            pixels=pixels,
        )

    @override
    async def active_app(self) -> str:
        await self.count()
        return APP_ID

    async def _button(self, verb: str, action: Action, region: Rect) -> None:
        if region != REGION or not isinstance(action, Click) or action.target_label != "Search":
            raise PolicyError("Only Search in the native demo is allowed")
        x, y = REGION.center_of(action.box)
        if await self._request(f"{verb} {x} {y}") != "ok":
            raise PolicyError("Native Search button missed")

    @override
    async def check_target(self, action: Action, region: Rect) -> None:
        await self._button("check", action, region)

    @override
    async def execute(self, action: Action, region: Rect) -> None:
        await self._button("click", action, region)

    @override
    async def release_all(self) -> None:
        pass  # performClick never holds a global mouse button or key.


async def run(mode: Literal["sequential", "concurrent"], live: bool) -> None:
    panel = NativePanel()
    settings = Settings(mode=mode, approved_apps=(APP_ID,))
    providers = Providers(panel, MockSpeech(), MockModel({COMMAND: [SEARCH]}), panel)
    async with agent_session(settings, providers=providers, live=live) as session:
        before = await panel.capture()
        outcome = await session.run(COMMAND)
        count = await panel.count()
        after = await panel.capture()
        expected = RunStatus.COMPLETED if live else RunStatus.DRY_RUN
        if (
            outcome.status != expected
            or count != int(live)
            or (before.pixels != after.pixels) != live
        ):
            raise ProviderError(f"Unexpected result: {outcome.status}, {count} native clicks")
        print(f"{mode} {outcome.status}, {count} native clicks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["sequential", "concurrent"], default="concurrent")
    parser.add_argument("--live", action="store_true")
    options = parser.parse_args()
    asyncio.run(run(options.mode, options.live))
