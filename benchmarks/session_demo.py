"""Play the local directory scenarios and check actual Chrome events.

Run with --live to allow input to the isolated page. Gemini is opt-in.
"""

import argparse
import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import aclosing
from dataclasses import replace
from pathlib import Path
from typing import Literal, override

from dotenv import dotenv_values
from pydantic import SecretStr

from benchmarks.listen import TimedAudio, speak
from skypulse.agents.concurrent import ConcurrentAgent
from skypulse.agents.sequential import RunResult, RunStatus
from skypulse.config import Settings
from skypulse.errors import ProviderError
from skypulse.models import Action, AudioChunk, Click, ModelRequest, ProviderHealth, Transcript
from skypulse.perception.audio import CHUNK_SAMPLES, MockAudio
from skypulse.providers.base import ModelClient
from skypulse.providers.browser import BrowserExecutor, BrowserSession
from skypulse.providers.mock import MockDesktop, MockModel, MockSpeech
from skypulse.providers.registry import create_providers
from skypulse.session import agent_session
from skypulse.state import StopLatch
from skypulse.trace import Event

type Mode = Literal["sequential", "concurrent"]
CASES: dict[str, tuple[Mode, str, list[str]]] = {
    "baseline": ("sequential", "click the search button", ["search"]),
    "normal": ("concurrent", "enter asha as the name and save", ["name", "save"]),
    "search": ("concurrent", "search for mira", ["query", "search"]),
    "moving": ("concurrent", "click the search button", ["search"]),
    "correction": ("concurrent", "click save", ["cancel"]),
    "sequential-speech": ("sequential", "Click the search button", ["search"]),
    "speech": ("concurrent", "Click the search button", ["search"]),
}


class CorrectionAudio(MockAudio):
    """Release a scripted correction only after speculative inference begins."""

    def __init__(self, ready: asyncio.Event) -> None:
        super().__init__()
        self.ready = ready

    @override
    async def chunks(self) -> AsyncIterator[AudioChunk]:
        silence = bytes(CHUNK_SAMPLES * 2)
        yield AudioChunk(samples=silence)
        try:
            async with asyncio.timeout(45):
                await self.ready.wait()
        except TimeoutError:
            raise ProviderError("No initial model response for correction") from None
        yield AudioChunk(samples=silence)


class ScenarioModel(ModelClient):
    """Trigger the scenario after capture, without modifying streamed provider output."""

    def __init__(self, model: ModelClient, browser: BrowserSession, case: str) -> None:
        self.inner, self.browser, self.case = model, browser, case
        self.name = model.name
        self.first_chunk = asyncio.Event()
        self.calls = 0

    @override
    async def start(self) -> None:
        await self.inner.start()

    @override
    async def close(self) -> None:
        await self.inner.close()

    @override
    async def health(self) -> ProviderHealth:
        return await self.inner.health()

    @override
    def decode_action(self, raw: object) -> Action:
        return self.inner.decode_action(raw)

    @override
    async def stream(self, request: ModelRequest) -> AsyncIterator[str]:
        self.calls += 1
        async with aclosing(self.inner.stream(request)) as chunks:  # type: ignore[type-var]
            async for chunk in chunks:
                if not self.first_chunk.is_set():
                    if self.case == "moving":
                        await self.browser.page.evaluate("testapp.moveSearch()")
                        if isinstance(self.inner, MockModel):
                            # The scripted mock has no vision. Supply its second layout.
                            layout = MockDesktop()
                            layout.move_widget("Search", 330, 200)
                            self.inner.responses[request.intent.text] = [
                                Click(target_label="Search", box=layout.box_for("Search"))
                            ]
                    self.first_chunk.set()
                yield chunk


async def play(
    case: str,
    *,
    model: str = "mock",
    headless: bool = True,
    key: SecretStr | None = None,
    pause: float = 0,
    trace: Path | None = None,
) -> dict[str, object]:
    mode, instruction, expected = CASES[case]
    synthetic = case in {"sequential-speech", "speech"}
    options = {f"{model.upper()}_API_KEY": key} if key else {}
    settings = Settings(
        mode=mode,
        model_provider=model,
        screen_provider="browser",
        desktop_provider="browser",
        speech_provider="moonshine" if synthetic else "mock",
        browser_headless=headless,
        model_retries=1,
        max_steps=4,
        speculate=True,
        **options,  # type: ignore[arg-type]
    )
    latch = StopLatch()
    providers = create_providers(settings, latch=latch)
    assert isinstance(providers.desktop, BrowserExecutor)
    browser = providers.desktop.session
    scenario = ScenarioModel(providers.model, browser, case)
    providers = replace(providers, model=scenario)
    audio: MockAudio | None = None
    if synthetic:
        audio = TimedAudio(await asyncio.to_thread(speak, instruction))
    elif case == "correction":
        audio = CorrectionAudio(scenario.first_chunk)
        speech = MockSpeech(
            script=[
                (1, Transcript(text=instruction)),
                (2, Transcript(text="Click save, actually click cancel", is_final=True)),
            ]
        )
        providers = replace(providers, speech=speech)

    async with agent_session(
        settings,
        providers=providers,
        latch=latch,
        live=True,
        voice=audio is not None,
        audio=audio,
    ) as session:
        if audio is not None:
            fault = await session.wait()
            version = 2 if case == "correction" else max(session.results, default=0)
            result = session.results.get(version)
        else:
            result = await session.run(instruction)
            fault = None
        events = await browser.events()
        clicks = [e["detail"] for e in events if e["kind"] == "click"]
        status = await browser.page.locator("#status").inner_text()
        rejected = 0
        trace_id = None
        if isinstance(session.agent, ConcurrentAgent):
            log = session.agent.events
            trace_id = log.session_id
            rejected = sum(
                r.event == Event.ACTION_REJECTED and r.detail == "stale" for r in log.records
            )
            if trace:
                log.append_to(trace, case=case, mode=mode, model=model)
        elif isinstance(result, RunResult):
            trace_id = result.trace.run_id
            if trace:
                result.trace.append_to(trace, case=case, mode=mode, model=model)

        expected_state = status == "Search clicked"
        if case == "normal":
            contacts = await browser.page.locator("#people li").all_text_contents()
            expected_state = status.casefold() == "save clicked: asha" and any(
                name.casefold() == "asha" for name in contacts
            )
        elif case == "search":
            query = await browser.page.input_value("#query")
            people = await browser.page.locator("#people li").all_text_contents()
            expected_state = (
                expected_state and query.casefold() == "mira" and people == ["Mira Shah"]
            )
        elif case == "moving":
            expected_state = expected_state and rejected > 0
        elif case == "correction":
            original = session.results.get(1)
            expected_state = (
                status == "Cancel clicked"
                and scenario.first_chunk.is_set()
                and original is not None
                and original.status == RunStatus.SUPERSEDED
            )
        success = (
            fault is None
            and result is not None
            and result.status == RunStatus.COMPLETED
            and clicks == expected
            and expected_state
            and not any(e["kind"] in {"key", "scroll"} for e in events)
        )
        report: dict[str, object] = {
            "case": case,
            "trace_id": trace_id,
            "mode": mode,
            "model": getattr(settings, f"{model}_model", model),
            "input": "synthetic voice"
            if synthetic
            else "scripted transcripts"
            if audio
            else "typed",
            "state_matches": expected_state,
            "success": success,
            "calls": scenario.calls,
            "clicks": clicks,
            "stale_rejections": rejected,
            "page_status": status,
            "status": result.status if result else "failed",
            "error": fault
            or (result.message if result and result.status != RunStatus.COMPLETED else ""),
        }
        if pause:
            await asyncio.sleep(pause)
        return report


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["mock", "gemini", "groq"], default="mock")
    parser.add_argument("--live", action="store_true", required=True)
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--pause", type=float, default=1.5)
    parser.add_argument("--env-file", type=Path, help="Read the model's API key from here")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()
    key = None
    if args.env_file and args.model != "mock":
        name = f"{args.model.upper()}_API_KEY"
        raw = dotenv_values(args.env_file, interpolate=False).get(name)
        if not raw:
            parser.error(f"Missing {name} in the supplied file")
        key = SecretStr(raw)
    passed = True
    for case in args.case or CASES:
        print(f"Running {case} with {args.model}", flush=True)
        report = await play(
            case,
            model=args.model,
            headless=args.headless,
            key=key,
            pause=args.pause,
            trace=args.trace,
        )
        line = json.dumps(report)
        print(line, flush=True)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        passed &= bool(report["success"])
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
