"""Record the README's demo video: spoken commands, a moving button and a correction.

    uv run playwright install ffmpeg
    uv run --with av python -m benchmarks.record_demo

The voice comes from the benchmark recordings, made with the macOS "say" command. It passes
through the real speech recognizer, scheduler, safety checks and Chrome input in real time.
The model's answers are scripted, with response times recorded from Groq, so it makes no paid
calls. The captions say so.
"""

import argparse
import asyncio
import contextlib
import socket
import tempfile
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from time import perf_counter_ns
from typing import Literal

import av
import numpy as np
import uvicorn
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from playwright.async_api import Page, async_playwright, expect

from benchmarks.compare import BenchModel, LiveAudio, recorded_ms
from benchmarks.replay import ReplayModel
from benchmarks.scenarios import SCENARIOS, recording
from skypulse.config import Settings
from skypulse.dashboard import Dashboard
from skypulse.perception.audio import SAMPLE_RATE
from skypulse.providers.browser import BrowserExecutor
from skypulse.providers.registry import AUDIO, Providers, create_providers
from skypulse.telemetry import ROOT

SIZE = (1440, 1140)
SOUND_RATE = 48_000  # PyAV 19.1 hangs when encoding AAC at 16 kHz
CHUNK = 1024  # Samples per sound frame, the size AAC uses
FPS = 25  # Fixed by Playwright's recorder
BAR = 80  # Height of the caption bar, in pixels
SETUP = "Computer voice, real speech recognition, scripted model answers at recorded Groq speeds"

CAPTION = """([text, setup, height]) => {
  let bar = document.getElementById("demo-caption");
  if (!bar) {
    bar = document.createElement("div");
    bar.id = "demo-caption";
    bar.style = `position:fixed; left:0; right:0; bottom:0; height:${height}px; z-index:99;
      background:#0b1220; color:#fff; display:flex; flex-direction:column; gap:4px;
      align-items:center; justify-content:center; font:600 23px system-ui`;
    bar.append(document.createElement("div"), document.createElement("div"));
    bar.lastChild.style = "font:400 15px system-ui; color:#b6c2d6";
    document.body.append(bar);
  }
  bar.firstChild.textContent = text;
  bar.lastChild.textContent = setup;
}"""

type Track = list[tuple[int, np.ndarray]]


class VoiceDemo(Dashboard):
    """The normal dashboard, hearing recordings and using the replayed model."""

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.audio = LiveAudio()
        self.model: BenchModel | None = None

    def _providers(self, settings: Settings) -> Providers:
        self.audio = LiveAudio()
        providers = create_providers(settings, latch=self._stop)
        assert isinstance(providers.desktop, BrowserExecutor)
        inner = ReplayModel(recorded_ms(), lambda: bool(self.model and self.model.moved), "demo")
        self.model = BenchModel(inner, providers.desktop.session, cap=100)
        return replace(providers, model=self.model)

    async def say(self, name: str, track: Track) -> list[str | None]:
        """Play a recording and wait for the agent. Returns what its clicks really hit."""
        assert self.model
        page = self.model.browser.page
        clicks = "testapp.events.filter(e => e.kind === 'click').map(e => e.detail)"
        before = len(await page.evaluate(clicks))
        self.model.begin(SCENARIOS[name])
        samples = recording(name).samples
        started, ended = self.audio.play(samples, 0, len(samples) - 1)
        track.append((await started, samples))
        await ended
        async with asyncio.timeout(15):
            await asyncio.sleep(0.7)  # The last words may still be becoming an instruction.
            while True:
                intent = self.live.get("intent")
                if isinstance(intent, dict) and intent["status"] in {"done", "cancelled"}:
                    hit: list[str | None] = (await page.evaluate(clicks))[before:]
                    return hit
                await asyncio.sleep(0.05)


def expect_clicks(hit: list[str | None], wanted: list[str | None]) -> None:
    """Stop rather than record a film whose captions are untrue. None is empty space."""
    if hit != wanted:
        raise SystemExit(f"Expected clicks on {wanted}, but they hit {hit}. Record again.")


async def perform(page: Page, demo: VoiceDemo, track: Track) -> int:
    """Returns the moment the caption bar first appeared, to line up sound and picture."""

    async def caption(text: str) -> None:
        await page.evaluate(CAPTION, [text, SETUP, BAR])

    async def click(name: str) -> None:
        await page.get_by_role("button", name=name, exact=True).click()

    async def start(mode: Literal["Sequential", "Concurrent"]) -> None:
        await click(mode)
        await click("Start")
        await expect(page.locator(".heading .badge")).to_have_text("Running", timeout=15000)
        if mode == "Concurrent":  # Sequential takes its first screenshot after a command.
            await expect(page.locator(".screen img")).to_be_visible(timeout=15000)
        await asyncio.sleep(0.8)

    async def stop() -> None:
        await click("Emergency stop")
        await expect(page.locator(".heading .badge")).to_have_text("Stopped", timeout=10000)

    await expect(page.get_by_text("Connected", exact=True)).to_be_visible()
    shown = perf_counter_ns()
    await caption("SkyPulse AI: a voice-controlled agent on its test page")
    await asyncio.sleep(1.5)
    await start("Concurrent")

    await caption("1. Voice to action: “Type hello in the name field and click save”")
    await asyncio.sleep(1)
    expect_clicks(await demo.say("click_type", track), ["name", "save"])
    await expect(page.locator(".actions")).to_contain_text("Executed")
    await asyncio.sleep(2)

    await caption("2. “Click the search button”. The button jumps while the model is answering")
    await asyncio.sleep(1.2)
    expect_clicks(await demo.say("moving", track), ["search"])
    await caption("The outdated click was rejected. The agent looked again and hit the button")
    await expect(page.locator(".actions")).to_contain_text("Rejected")
    await asyncio.sleep(3.2)

    await caption("3. Correction: “Click save… Actually click cancel”. Save must not be clicked")
    await asyncio.sleep(1.2)
    expect_clicks(await demo.say("correction", track), ["cancel"])
    await caption(
        "Only Cancel was clicked. After a longer pause (0.9 s), Save often gets clicked too"
    )
    await page.screenshot(
        path=ROOT / "docs/images/dashboard.png",
        clip={"x": 0, "y": 0, "width": SIZE[0], "height": SIZE[1] - BAR},
    )
    await asyncio.sleep(2.5)

    await caption("4. Emergency stop")
    await asyncio.sleep(0.6)
    await stop()
    await asyncio.sleep(1.2)

    await caption("5. Same moving button, sequential agent: it clicks where the button used to be")
    await start("Sequential")
    expect_clicks(await demo.say("moving", track), [None])
    await caption("The sequential agent clicked empty space. Search was never clicked")
    await asyncio.sleep(3)
    await stop()

    await caption("Measured results: 160 simulated trials, including the failures")
    await click("Benchmarks")
    await expect(page.locator(".chart")).to_have_count(3)
    await asyncio.sleep(5)
    return shown


def combine(silent: Path, shown: int, track: Track, out: Path) -> float:
    """Start the film when the caption bar appears, and add the voice at the right moments."""
    # "faststart" lets a browser play the file before it has loaded completely.
    with (
        av.open(str(silent)) as source,
        av.open(str(out), "w", options={"movflags": "+faststart"}) as target,
    ):
        video = target.add_stream("libx264", rate=FPS)
        video.width, video.height = SIZE
        video.pix_fmt = "yuv420p"
        video.codec_context.options = {"crf": "23", "preset": "slow"}
        sound = target.add_stream("aac", rate=SOUND_RATE, layout="mono")
        count = 0
        for frame in source.decode(video=0):
            # The bar is dark. The page behind it is light.
            if not count and frame.to_ndarray(format="gray")[-BAR // 8 :].mean() > 60:
                continue
            frame = frame.reformat(format="yuv420p")
            frame.pts, frame.time_base = count, Fraction(1, FPS)
            count += 1
            target.mux(video.encode(frame))
        target.mux(video.encode())

        voice = np.zeros(count * SOUND_RATE // FPS, dtype="<f4")
        for at, samples in track:
            begin = (at - shown) * SOUND_RATE // 1_000_000_000
            length = len(samples) * SOUND_RATE // SAMPLE_RATE
            wide = np.interp(np.linspace(0, len(samples) - 1, length), range(len(samples)), samples)
            voice[begin : begin + length] = wide[: len(voice) - begin] / 32768
        for start in range(0, len(voice), CHUNK):
            part = voice[None, start : start + CHUNK]
            heard = av.AudioFrame.from_ndarray(part, format="fltp", layout="mono")
            heard.sample_rate, heard.pts = SOUND_RATE, start
            heard.time_base = Fraction(1, SOUND_RATE)
            target.mux(sound.encode(heard))
        target.mux(sound.encode())
    return count / FPS


async def main(out: Path) -> None:
    settings = Settings(
        _env_file=None,
        model_provider="mock",  # Replaced in VoiceDemo. No key is read.
        speech_provider="moonshine",
        audio_provider="recordings",
        dashboard_target="browser",
        max_steps=7,
    )
    demo = VoiceDemo(settings)
    AUDIO["recordings"] = lambda _: demo.audio
    app = FastAPI()
    app.add_api_websocket_route("/ws", demo.connect)
    app.mount("/", StaticFiles(directory=ROOT / "dashboard/dist", html=True))
    track: Track = []
    with socket.socket() as sock, tempfile.TemporaryDirectory() as folder:
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(
            uvicorn.Config(app, log_level="error", ws="websockets-sansio", lifespan="off")
        )
        serving = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            while not server.started:  # noqa: ASYNC110
                await asyncio.sleep(0.03)
            async with async_playwright() as play:
                browser = await play.chromium.launch(channel="chrome")
                size: dict[str, int] = dict(width=SIZE[0], height=SIZE[1])
                context = await browser.new_context(
                    viewport=size,  # type: ignore[arg-type]
                    record_video_dir=folder,
                    record_video_size=size,  # type: ignore[arg-type]
                )
                page = await context.new_page()
                await page.goto(f"http://127.0.0.1:{sock.getsockname()[1]}")
                shown = await perform(page, demo, track)
                await context.close()
                assert page.video
                silent = Path(await page.video.path())
                await browser.close()
        finally:
            await demo.close()
            server.should_exit = True
            with contextlib.suppress(asyncio.CancelledError):
                await serving
        print(f"{combine(silent, shown, track, out):.1f} s saved to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "docs/images/demo.mp4")
    asyncio.run(main(parser.parse_args().out))
