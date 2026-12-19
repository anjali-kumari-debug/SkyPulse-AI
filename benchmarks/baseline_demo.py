"""Run either mode on the local test app and check the page itself.

    uv run python benchmarks/baseline_demo.py --mode concurrent --model gemini --pause 20

``--chunk-delay`` slows the mock model, which answers in about 10 chunks, to imitate a real one.

This is a small demonstration, not the final benchmark. It performs live actions, but only
inside the locked-down test window. Gemini calls use your quota.
"""

import argparse
import asyncio
import json
import signal
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns

from skypulse.agents.concurrent import open_session
from skypulse.agents.sequential import SequentialAgent, StepRecord
from skypulse.config import Settings
from skypulse.log import configure_logging
from skypulse.providers.browser import BrowserExecutor
from skypulse.providers.mock import MockModel
from skypulse.providers.registry import Providers, create_providers
from skypulse.state import StopLatch
from skypulse.trace import Event, EventLog

STATUS = "document.getElementById('status').textContent"
CLICKS = "testapp.events.filter(e => e.kind === 'click').map(e => e.detail).join()"
MOVE_SEARCH = "setTimeout(() => { const b = document.getElementById('search');"
MOVE_SEARCH += " b.style.left = '400px'; b.style.top = '400px'; }, 600)"


@dataclass(frozen=True)
class Task:
    name: str
    instruction: str
    check: str  # JavaScript that is true when the page is in the requested state.
    setup: str = ""


TASKS = [
    Task("click", "click the search button", f"{STATUS} === 'Search clicked'"),
    Task(
        "type", "type hello in the name field", "document.getElementById('name').value === 'hello'"
    ),
    Task("two steps", "enter asha as the name and save", f"/^Save clicked: asha$/i.test({STATUS})"),
    Task("correction", "click save no cancel", f"{CLICKS} === 'cancel'"),
    Task("scroll", "scroll down", "scrollY > 0"),
    Task(
        "key",
        "press tab",
        "testapp.events.filter(e => e.kind === 'key').map(e => e.detail).join() === 'Tab'",
    ),
    Task("button moves", "click the search button", f"{STATUS} === 'Search clicked'", MOVE_SEARCH),
]


@dataclass
class Outcome:
    status: str
    message: str
    steps: list[StepRecord]
    first_action_ms: float | None
    total_ms: float
    model_ms: list[float | None]  # Missing for requests without a valid command


def command_times(events: EventLog, version: int) -> list[float | None]:
    """Use the same request-to-validated-command boundary in both modes."""
    commands = {r.request_id: r.at_ns for r in events.of(version, Event.FIRST_COMMAND)}
    return [
        (commands[r.request_id] - r.at_ns) / 1e6 if r.request_id in commands else None
        for r in events.of(version, Event.REQUEST_STARTED)
    ]


async def perform(
    mode: str, providers: Providers, settings: Settings, latch: StopLatch, instruction: str
) -> Outcome:
    if mode == "sequential":
        agent = SequentialAgent(providers, settings, latch, live=True)
        result = await agent.run(instruction)
        trace = result.trace
        model_ms = command_times(agent.events, 1)
        return Outcome(
            result.status,
            result.message,
            result.steps,
            trace.first_action_ms,
            trace.total_ms,
            model_ms,
        )
    async with open_session(providers, settings, latch, live=True) as session:
        start_ns = perf_counter_ns()
        done = await session.agent.run(instruction)
        total_ms = (perf_counter_ns() - start_ns) / 1e6
        events = session.agent.events
        return Outcome(
            done.status,
            done.message,
            done.steps,
            events.timeline(done.version, start_ns).get(Event.ACTION_FINISHED),
            total_ms,
            command_times(events, done.version),
        )


async def main(args: argparse.Namespace) -> None:
    settings = Settings(
        screen_provider="browser",
        desktop_provider="browser",
        model_provider=args.model,
        browser_headless=args.headless,
    )
    configure_logging("WARNING", "text")
    latch = StopLatch()
    asyncio.get_running_loop().add_signal_handler(signal.SIGINT, latch.trigger, "Ctrl+C")
    providers = create_providers(settings, latch=latch)
    if isinstance(providers.model, MockModel):
        providers.model.chunk_delay_s = args.chunk_delay
    await providers.start()
    assert isinstance(providers.desktop, BrowserExecutor)
    page = providers.desktop.session.page
    try:
        for round_number in range(1, args.rounds + 1):
            for task in TASKS:
                if latch.is_set:
                    return
                await page.reload()
                if task.setup:
                    await page.evaluate(task.setup)
                result = await perform(args.mode, providers, settings, latch, task.instruction)
                success = bool(await page.evaluate(task.check))
                clicks = [
                    e["detail"]
                    for e in await page.evaluate("testapp.events")
                    if e["kind"] == "click"
                ]
                model_ms, first = result.model_ms, result.first_action_ms
                entry = {
                    "type": "demo",
                    "task": task.name,
                    "round": round_number,
                    "mode": args.mode,
                    "model": getattr(settings, f"{args.model}_model", args.model),
                    "chunk_delay_s": args.chunk_delay,
                    "status": result.status,
                    "success": success,
                    "first_action_ms": first,
                    "total_ms": result.total_ms,
                    "model_ms": model_ms,
                    "steps": [[s.action.kind, s.outcome] for s in result.steps],
                    "page_clicks": clicks,
                    "message": result.message,
                }
                args.out.parent.mkdir(parents=True, exist_ok=True)
                with args.out.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(entry) + "\n")
                print(
                    f"{task.name:<13} success={success!s:<5} status={result.status:<9} "
                    f"first={first or 0:>6.0f} total={result.total_ms:>6.0f} ms "
                    f"model={[round(m) if m is not None else None for m in model_ms]} "
                    f"actions={[s.action.kind for s in result.steps]} clicks={json.dumps(clicks)} "
                    f"{result.message[:90]}",
                    flush=True,
                )
                await asyncio.sleep(args.pause)
    finally:
        await providers.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["sequential", "concurrent"], default="sequential")
    parser.add_argument("--chunk-delay", type=float, default=0, help="mock model only, seconds")
    parser.add_argument("--model", choices=["mock", "gemini", "groq"], default="mock")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--pause", type=float, default=0, help="seconds between tasks")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("benchmarks/results/mode_demo.jsonl"))
    asyncio.run(main(parser.parse_args()))
