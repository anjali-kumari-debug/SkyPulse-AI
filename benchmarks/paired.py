"""Same spoken commands, same model, both modes: time from the true end of speech to the action.

    uv run python -m benchmarks.paired --model mock
    uv run python -m benchmarks.paired --model replay --rounds 6   # free; see replay.py
    uv run python -m benchmarks.paired --model groq --env-file FILE --max-calls 50 --max-usd 0.12

Speech is synthetic, recognition and Chrome are real. Pairs run in a seeded random order.
Finished trials in the output file are skipped, so a stopped run can be resumed. Summarize an
existing file, without any model calls, with ``--report``.
"""

import argparse
import asyncio
import json
import random
from collections.abc import AsyncIterator
from contextlib import aclosing
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter_ns
from typing import Literal, override

import numpy as np
from dotenv import dotenv_values

from benchmarks import stages
from benchmarks.listen import TimedAudio, speak
from benchmarks.replay import ReplayModel, delay_for
from benchmarks.session_demo import ScenarioModel
from skypulse.agents.sequential import RunStatus
from skypulse.config import Settings
from skypulse.errors import ModelError, SkyPulseError
from skypulse.log import configure_logging
from skypulse.models import Click, ModelRequest
from skypulse.providers.base import ModelClient
from skypulse.providers.browser import BrowserExecutor, BrowserSession
from skypulse.providers.groq import GroqModel
from skypulse.providers.mock import MockDesktop, MockModel
from skypulse.providers.registry import create_providers
from skypulse.session import agent_session
from skypulse.state import StopLatch
from skypulse.trace import Event

type Mode = Literal["sequential", "concurrent"]
MODES: tuple[Mode, Mode] = ("sequential", "concurrent")
RECORDED = Path("benchmarks/results/paired_groq.jsonl")
USD_IN, USD_OUT = 0.8e-6, 4e-6  # Groq list price per token


@dataclass(frozen=True)
class Case:
    speech: str
    clicks: list[str]  # Exactly what the page must receive, in exactly one action
    check: str  # JavaScript


CASES = {
    "click": Case("Click the search button", ["search"], "status === 'Search clicked'"),
    "type": Case("Type hello in the name field", ["name"], "name === 'hello'"),
    "scroll": Case("Scroll down", [], "scrollY > 0"),
    "correction": Case(
        "Click save, actually, click cancel", ["cancel"], "status === 'Cancel clicked'"
    ),
    "moving": Case("Click the search button", ["search"], "status === 'Search clicked'"),
}


class CappedModel(ScenarioModel):
    """Refuses calls beyond the remaining budget, whatever the agent does.

    For the moving case, it changes the layout while the model answers the complete command,
    not during an earlier guess from half a sentence, which would be a different test.
    """

    def __init__(self, model: ModelClient, browser: BrowserSession, case: str, cap: int) -> None:
        super().__init__(model, browser, case)
        self.cap = cap
        self.timings: list[list[int]] = []

    @override
    async def stream(self, request: ModelRequest) -> AsyncIterator[str]:
        if self.calls >= self.cap:
            raise ModelError("The benchmark's call budget is used up")
        self.calls += 1
        timing = [perf_counter_ns()]
        self.timings.append(timing)
        complete = "search button" in request.intent.text.casefold()
        async with aclosing(self.inner.stream(request)) as chunks:  # type: ignore[type-var]
            async for chunk in chunks:
                if len(timing) == 1:
                    timing.append(perf_counter_ns())
                if self.case == "moving" and complete and not self.first_chunk.is_set():
                    self.first_chunk.set()
                    await self.browser.page.evaluate("testapp.moveSearch()")
                    if isinstance(self.inner, MockModel):
                        # The mock cannot see, so give it the new position.
                        layout = MockDesktop()
                        layout.move_widget("Search", 330, 200)
                        self.inner.responses["click the search button"] = [
                            Click(target_label="Search", box=layout.box_for("Search"))
                        ]
                yield chunk


async def trial(
    name: str, mode: Mode, args: argparse.Namespace, key: str | None, cap: int, number: int = 1
) -> dict[str, object]:
    case = CASES[name]
    options: dict[str, object] = dict(args.set)
    if key:
        options[f"{args.model.upper()}_API_KEY"] = key
    settings = Settings(
        mode=mode,
        model_provider="mock" if args.model == "replay" else args.model,
        screen_provider="browser",
        desktop_provider="browser",
        speech_provider="moonshine",
        browser_headless=True,
        max_steps=3,
        **options,  # type: ignore[arg-type]
    )
    latch = StopLatch()
    providers = create_providers(settings, latch=latch)
    assert isinstance(providers.desktop, BrowserExecutor)
    inner, browser = providers.model, providers.desktop.session
    if isinstance(inner, MockModel):
        inner.chunk_delay_s = args.chunk_delay
    if args.model == "replay":
        recorded = [float(m) for r in load(RECORDED) for m in r["model_ms"]]  # type: ignore[attr-defined]
        delay = delay_for(recorded, list(CASES).index(name), number, args.rounds)
        inner = ReplayModel([delay], lambda: name == "moving" and model.first_chunk.is_set())
    model = CappedModel(inner, browser, name, cap)
    # Keep "listening" after the command, as a real microphone would.
    speech = await asyncio.to_thread(speak, case.speech)
    audio = TimedAudio(np.concatenate([speech, np.zeros(64_000, dtype="<i2")]))
    async with agent_session(
        settings,
        providers=replace(providers, model=model),
        latch=latch,
        live=True,
        voice=True,
        audio=audio,
    ) as session:
        assert session.listener
        probe = stages.Probe(session.listener.store, browser, model.timings)
        watching = await probe.open()
        fault = await session.wait()
        watching.cancel()
        page = await browser.page.evaluate(
            "() => { const status = document.getElementById('status').textContent;"
            f" const name = document.getElementById('name').value; return {case.check}; }}"
        )
        events = await browser.events()
        records = list(session.agent.events.records)
        statuses = [str(r.status) for r in session.results.values()]
        messages = [r.message for r in session.results.values()]
        speech_end = audio.times[audio.marks[1]]
        timing = await probe.result(session, session.listener, speech_end)
        if isinstance(inner, ReplayModel) and timing:
            # From the agent asking until the provider has its request ready to send.
            timing["provider_prepare"] = float(
                np.median(
                    [
                        (next(a for a in inner.arrivals if a > c[0]) - c[0]) / 1e6
                        for c in model.timings
                        if any(a > c[0] for a in inner.arrivals)
                    ]
                )
            )
    clicks = [e["detail"] for e in events if e["kind"] == "click"]
    actions = [r.at_ns for r in records if r.event is Event.ACTION_FINISHED]
    commands = {r.request_id: r.at_ns for r in records if r.event is Event.FIRST_COMMAND}
    return {
        "case": name,
        "mode": mode,
        # The page received exactly the right input, and the agent knew it was finished.
        "acted_correctly": bool(page) and clicks == case.clicks and len(actions) == 1,
        "actions": len(actions),
        "completed": bool(statuses) and statuses[-1] == RunStatus.COMPLETED and not fault,
        "clicks": clicks,
        "speech_to_action_ms": (actions[0] - speech_end) / 1e6 if actions else None,
        "model_ms": [
            (commands[r.request_id] - r.at_ns) / 1e6
            for r in records
            if r.event is Event.REQUEST_STARTED and r.request_id in commands
        ],
        "calls": model.calls,
        "stages": timing,
        "stale_rejections": sum(
            r.event is Event.ACTION_REJECTED and r.detail == "stale" for r in records
        ),
        "usd": inner.tokens_in * USD_IN + inner.tokens_out * USD_OUT
        if isinstance(inner, GroqModel)
        else 0.0,
        "failed_requests": sum(
            r.event is Event.REQUEST_FAILED and r.detail != "SupersededError" for r in records
        ),
        "statuses": statuses,
        "messages": [*messages, *([fault] if fault else [])],
    }


def load(path: Path) -> list[dict[str, object]]:
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def _ms(row: dict[str, object]) -> float:
    return float(str(row["speech_to_action_ms"]))


def report(rows: list[dict[str, object]]) -> None:
    """Times cover trials whose input was right. Passing also needs the agent to finish."""
    print(f"\n{'Case':<12}{'Mode':<12}{'Passed':>8}{'Median ms':>11}  Range")
    for name in [*CASES, "all"]:
        for mode in MODES:
            group = [r for r in rows if r["mode"] == mode and name in {r["case"], "all"}]
            if not group:
                continue
            passed = sum(bool(r["acted_correctly"] and r["completed"]) for r in group)
            times = [_ms(r) for r in group if r["acted_correctly"]]
            speed = f"{np.median(times):>11.0f}  {min(times):.0f}-{max(times):.0f}" if times else ""
            print(f"{name:<12}{mode:<12}{f'{passed}/{len(group)}':>8}{speed}")
    # Only pairs where both modes were right: otherwise one median includes harder cases.
    right = {(r["round"], r["case"], r["mode"]): _ms(r) for r in rows if r["acted_correctly"]}
    pairs = [
        (ms, right[number, case, "concurrent"])
        for (number, case, mode), ms in right.items()
        if mode == "sequential" and (number, case, "concurrent") in right
    ]
    if pairs:
        before, after = np.array(pairs).T
        print(
            f"\nMatched pairs: {len(pairs)}. Median {np.median(before):.0f} ms sequential, "
            f"{np.median(after):.0f} ms concurrent. Concurrent was faster in "
            f"{int((after < before).sum())}, by a median of {np.median(before - after):.0f} ms. "
            f"Under 1 s: {int((before < 1000).sum())} and {int((after < 1000).sum())}"
        )
    calls = [float(m) for r in rows for m in r["model_ms"]]  # type: ignore[attr-defined]
    if calls:
        print(f"\nModel: median {np.median(calls):.0f} ms, p95 {np.percentile(calls, 95):.0f} ms")
    print(
        f"Calls: {sum(int(str(r['calls'])) for r in rows)}, "
        f"cost at list price: ${sum(float(str(r['usd'])) for r in rows):.3f}"
    )


async def main(args: argparse.Namespace) -> None:
    configure_logging("ERROR", "text")
    key = None
    if args.env_file and args.model in {"gemini", "groq"}:
        key = dotenv_values(args.env_file, interpolate=False).get(f"{args.model.upper()}_API_KEY")
    rows = load(args.out)
    rng = random.Random(args.seed)
    for number in range(1, args.rounds + 1):
        names = args.case or list(CASES)
        rng.shuffle(names)
        for name in names:
            for mode in rng.sample(MODES, 2):
                if args.mode and mode != args.mode:
                    continue
                if any((r["round"], r["case"], r["mode"]) == (number, name, mode) for r in rows):
                    continue
                left = args.max_calls - sum(int(str(r["calls"])) for r in rows)
                spent = sum(float(str(r["usd"])) for r in rows)
                if left < 4 or spent > args.max_usd - 0.01:
                    print(f"Budget reached: {left} calls left, ${spent:.3f} spent")
                    return
                try:
                    row = await trial(name, mode, args, key, left, number)
                except SkyPulseError as error:
                    print(f"{name} {mode}: could not run ({error})")
                    return
                row = {"round": number, "model": args.model, **row}
                rows.append(row)
                args.out.parent.mkdir(parents=True, exist_ok=True)
                with args.out.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(row) + "\n")
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["mock", "replay", "gemini", "groq"], default="mock")
    parser.add_argument("--env-file", type=Path, help="read the model's API key from here")
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        type=lambda text: text.split("=", 1),
        metavar="SETTING=VALUE",
        help="for example voice_stable_ms=100",
    )
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--max-calls", type=int, default=50)
    parser.add_argument("--max-usd", type=float, default=0.10)
    parser.add_argument("--chunk-delay", type=float, default=0.05, help="mock model only")
    parser.add_argument("--report", action="store_true", help="only summarize the output file")
    parser.add_argument("--out", type=Path)
    options = parser.parse_args()
    options.out = options.out or Path(f"benchmarks/results/paired_{options.model}.jsonl")
    if not options.report:
        asyncio.run(main(options))
    report(load(options.out))
