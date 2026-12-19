"""Compares the sequential and concurrent agents on identical recorded voice tasks.

    uv run python -m benchmarks.compare                                    # simulated model, free
    uv run python -m benchmarks.compare --model groq --env-file .env --rounds 5 \\
        --max-calls 300 --max-usd 0.45                                     # real model, billed

Warm trials share one running session per block. Blocks alternate between the modes. Cold
trials each start a new process. Finished trials are skipped when a run is resumed.
Use benchmarks.compare_report for tables and charts. See docs/BENCHMARK_REPORT.md.
"""

import argparse
import asyncio
import json
import os
import platform
import random
import subprocess
import sys
import time
from collections.abc import AsyncIterator
from contextlib import aclosing, asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime
from importlib.metadata import version as package_version
from pathlib import Path
from time import perf_counter_ns
from typing import Any, Literal, override

import numpy as np
import psutil
from dotenv import dotenv_values

from benchmarks.replay import ReplayModel
from benchmarks.scenarios import SCENARIOS, Recording, Scenario, judge, recording
from benchmarks.stages import Probe
from skypulse.agents.sequential import RunStatus
from skypulse.config import Settings
from skypulse.errors import ModelError, SkyPulseError
from skypulse.log import configure_logging
from skypulse.models import Action, AudioChunk, ModelRequest, ProviderHealth
from skypulse.perception.audio import CHUNK_SAMPLES, SAMPLE_RATE, AudioSource, AudioState
from skypulse.providers.base import ModelClient
from skypulse.providers.browser import BrowserExecutor, BrowserSession
from skypulse.providers.groq import GroqModel
from skypulse.providers.registry import create_providers
from skypulse.session import AgentSession, agent_session
from skypulse.state import StopLatch
from skypulse.trace import Event, EventRecord

type Mode = Literal["sequential", "concurrent"]
type Row = dict[str, Any]
MODES: tuple[Mode, Mode] = ("sequential", "concurrent")
RECORDED = Path("benchmarks/results/paired_groq.jsonl")
# https://console.groq.com/docs/model/qwen/qwen3.8-27b, checked 19 December 2026
USD_IN, USD_OUT = 0.8e-6, 4e-6
TIMEOUT_S = 25
SLEEP_S = 1  # The wall clock runs while the computer sleeps, and the other clock does not.
CALLS_PER_TRIAL = 25  # Never start a trial that could exceed the budget.

ANIMATE = """() => {
  const strip = document.createElement("div");
  strip.style = "position:absolute; left:830px; top:8px; width:140px; height:20px";
  document.body.append(strip);
  let hue = 0;
  const step = () => {
    strip.style.background = `hsl(${hue = (hue + 7) % 360}, 80%, 50%)`;
    requestAnimationFrame(step);
  };
  step();
}"""


class LiveAudio(AudioSource):
    """An always-open microphone in real time. Silent unless a recording is playing."""

    name = "recording"

    def __init__(self) -> None:
        self._closed = False
        self._pending = np.zeros(0, dtype="<i2")
        self._position = 0
        self._marks: dict[int, asyncio.Future[int]] = {}

    @override
    async def start(self) -> None:
        self.state = AudioState.ACTIVE

    @override
    async def close(self) -> None:
        self._closed = True
        self.state = AudioState.OFF

    def play(self, samples: np.ndarray, *marks: int) -> list[asyncio.Future[int]]:
        """Returns, for each sample index, when the chunk holding it was captured."""
        loop = asyncio.get_running_loop()
        self._pending, self._position = samples, 0
        self._marks = {mark: loop.create_future() for mark in marks}
        return list(self._marks.values())

    @override
    async def chunks(self) -> AsyncIterator[AudioChunk]:
        loop = asyncio.get_running_loop()
        due = loop.time()
        while not self._closed:
            # Fixed deadlines, so small delays do not add up to slower speech.
            due += CHUNK_SAMPLES / SAMPLE_RATE
            await asyncio.sleep(max(0.0, due - loop.time()))
            part = self._pending[self._position : self._position + CHUNK_SAMPLES]
            self._position += CHUNK_SAMPLES
            chunk = AudioChunk(samples=np.pad(part, (0, CHUNK_SAMPLES - len(part))).tobytes())
            for mark, future in self._marks.items():
                if mark < self._position and not future.done():
                    future.set_result(chunk.captured_at_ns)
            yield chunk


class BenchModel(ModelClient):
    """Passes everything through. Counts calls, enforces the budget and disturbs the page."""

    def __init__(self, inner: ModelClient, browser: BrowserSession, cap: int) -> None:
        self.inner, self.browser, self.cap = inner, browser, cap
        self.name = inner.name
        self.total = 0
        self.begin(SCENARIOS["click"])

    def begin(self, scenario: Scenario) -> None:
        self.scenario = scenario
        self.calls = 0
        self.timings: list[list[int]] = []
        self.moved = False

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
        if self.total >= self.cap:
            raise ModelError("The benchmark's call budget is used up")
        self.total += 1
        self.calls += 1
        timing = [perf_counter_ns()]
        self.timings.append(timing)
        complete = "search button" in request.intent.text.casefold()
        await asyncio.sleep(self.scenario.extra_delay_s)
        async with aclosing(self.inner.stream(request)) as chunks:  # type: ignore[type-var]
            async for chunk in chunks:
                if len(timing) == 1:
                    timing.append(perf_counter_ns())
                if self.scenario.moves and complete and not self.moved:
                    self.moved = True
                    await self.browser.page.evaluate("testapp.moveSearch()")
                yield chunk


class Usage:
    """CPU time and memory of this process and of Chrome, which it started."""

    def __init__(self) -> None:
        self._started = perf_counter_ns()
        self._cpu = self._read()[0]
        self.peak_mb = 0.0

    def _read(self) -> tuple[dict[int, float], float]:
        own = psutil.Process()
        cpu, memory = {}, 0.0
        for process in (own, *own.children(recursive=True)):
            try:
                times = process.cpu_times()
                cpu[process.pid] = times.user + times.system
                memory += process.memory_info().rss / 1e6
            except psutil.Error:
                continue
        return cpu, memory

    async def watch(self) -> None:
        while True:
            self.peak_mb = max(self.peak_mb, self._read()[1])
            await asyncio.sleep(0.5)

    def cpu_percent(self) -> tuple[float, float]:
        """Agent and Chrome, as a share of one core."""
        cpu, _ = self._read()
        seconds = (perf_counter_ns() - self._started) / 1e9
        used = {pid: 100 * (t - self._cpu.get(pid, 0)) / seconds for pid, t in cpu.items()}
        own = used.pop(os.getpid())
        return own, sum(used.values())


def cancellation_ms(
    records: list[EventRecord], history: list[tuple[int, bool, int, str]]
) -> list[float]:
    """How long obsolete model requests kept running after their instruction was replaced."""
    started = {r.request_id: r for r in records if r.event is Event.REQUEST_STARTED}
    ended: dict[str | None, int] = {}
    for record in records:
        if record.event in {
            Event.REQUEST_CANCELLED,
            Event.REQUEST_DISCARDED,
            Event.REQUEST_FAILED,
            Event.RESPONSE_COMPLETED,
        }:
            ended.setdefault(record.request_id, record.at_ns)
    waits = []
    for request_id, start in started.items():
        replaced = next(
            (
                at
                for at, _, version, status in history
                if version > start.intent_version
                or (version == start.intent_version and status == "cancelled")
            ),
            None,
        )
        end = ended.get(request_id)
        if replaced and end and start.at_ns < replaced <= end:
            waits.append((end - replaced) / 1e6)
    return waits


class Session:
    """One running agent that can play many trials."""

    def __init__(
        self, session: AgentSession, browser: BrowserSession, audio: LiveAudio, model: BenchModel
    ) -> None:
        self.agent, self.browser, self.audio, self.model = session, browser, audio, model

    async def trial(self, name: str, idle_s: float | None = None) -> Row:
        scenario = SCENARIOS[name]
        listener, observer = self.agent.listener, self.agent.observer
        assert listener
        store, events = listener.store, self.agent.agent.events

        # The same starting state for every trial.
        store.cancel()
        # Chrome would otherwise restore the scroll position of the previous trial.
        await self.browser.page.evaluate("history.scrollRestoration = 'manual'")
        await self.browser.page.reload()
        if scenario.animated:
            await self.browser.page.evaluate(ANIMATE)
        await asyncio.sleep(0.7)
        self.model.begin(scenario)
        probe = Probe(store, self.browser, self.model.timings)
        watching = await probe.open()
        version = store.current.version if store.current else 0
        already = len(events.records)
        inner = self.model.inner
        if isinstance(inner, ReplayModel):
            inner.begin_trial(name)
        tokens = (inner.tokens_in, inner.tokens_out) if isinstance(inner, GroqModel) else (0, 0)
        frames = observer.metrics() if observer else None
        usage = Usage()
        sampling = asyncio.create_task(usage.watch())
        began, wall = perf_counter_ns(), time.time()

        timed_out = False
        onset = end = correction = 0
        if scenario.phrases:
            voice: Recording = recording(name)
            marks = [voice.onset, voice.end, *([voice.correction] if voice.correction else [])]
            heard = self.audio.play(voice.samples, *marks)
            try:
                async with asyncio.timeout(TIMEOUT_S):
                    onset, end, *rest = await asyncio.gather(*heard)
                    correction = rest[0] if rest else 0
                    await self._finished(version)
            except TimeoutError:
                timed_out = True
                store.cancel()
        else:
            await asyncio.sleep(idle_s or scenario.idle_s)
        await asyncio.sleep(0.15)  # Let the last effect be drawn.

        sampling.cancel()
        watching.cancel()
        agent_cpu, chrome_cpu = usage.cpu_percent()
        records = list(events.records)[already:]
        page = await self.browser.page.evaluate(
            "() => { const byId = id => document.getElementById(id);"
            f" return {{right: {scenario.check}, events: testapp.events, painted: window.painted}}"
            "; }"
        )
        kinds = {r.request_id: r.kind for r in records if r.event is Event.ACTION_QUEUED}
        # An interrupted action may have happened, so it must be judged too.
        sent = [r for r in records if r.event in {Event.ACTION_FINISHED, Event.ACTION_INTERRUPTED}]
        done, wrong, complete = judge(
            name,
            [kinds[r.request_id] for r in sent],
            [e["detail"] for e in page["events"] if e["kind"] == "click"],
        )
        finished = [r for r in records if r.event is Event.INTENT_FINISHED]
        status = finished[-1].detail if finished else ""
        painted = probe.clock_ns + int(page["painted"] * 1e6) if page["painted"] else None
        spoken = bool(scenario.phrases)
        success = bool(page["right"]) and complete and not wrong and not timed_out
        if not spoken:
            success = success and self.model.calls == 0
        used = (inner.tokens_in, inner.tokens_out) if isinstance(inner, GroqModel) else (0, 0)
        after = observer.metrics() if observer else None

        def since(ns: int | None, start: int) -> float | None:
            return (ns - start) / 1e6 if ns and start else None

        waits = cancellation_ms(records, probe.history)
        return {
            "success": success,
            "timed_out": timed_out,
            "agent_finished": status == RunStatus.COMPLETED,
            "end_to_visible_ms": since(painted, end),
            "onset_to_visible_ms": since(painted, onset),
            "end_to_action_ms": since(sent[0].at_ns if sent else None, end),
            "task_ms": since(finished[-1].at_ns if finished else None, end),
            "correction_after_speech_ms": since(correction or None, onset),
            "actions": len(sent),
            "wrong_actions": wrong,
            "performed": " ".join(f"{kind}:{target}".rstrip(":") for kind, target in done),
            "stale_prevented": sum(
                r.event is Event.ACTION_REJECTED and r.detail == "stale" for r in records
            ),
            "other_rejections": " ".join(
                r.detail
                for r in records
                if r.event is Event.ACTION_REJECTED and r.detail != "stale"
            ),
            "failed_requests": sum(
                r.event is Event.REQUEST_FAILED and r.detail != "SupersededError" for r in records
            ),
            "calls": self.model.calls,
            "tokens_in": used[0] - tokens[0],
            "tokens_out": used[1] - tokens[1],
            "usd": (used[0] - tokens[0]) * USD_IN + (used[1] - tokens[1]) * USD_OUT,
            "cancellations": len(waits),
            "cancel_ms": float(np.median(waits)) if waits else None,
            "frames_captured": after.captured - frames.captured if after and frames else None,
            "frames_published": after.changed - frames.changed if after and frames else None,
            "frames_replaced": after.overwritten - frames.overwritten if after and frames else None,
            "frames_missed": after.missed_ticks - frames.missed_ticks if after and frames else None,
            "agent_cpu_percent": agent_cpu,
            "chrome_cpu_percent": chrome_cpu,
            "peak_memory_mb": usage.peak_mb,
            "duration_s": (perf_counter_ns() - began) / 1e9,
            "status": status,
            "slept": time.time() - wall - (perf_counter_ns() - began) / 1e9 > SLEEP_S,
        }

    async def _finished(self, version: int) -> None:
        """Wait until the newest instruction has ended and nobody is speaking."""
        assert self.agent.listener
        store = self.agent.listener.store
        while True:
            intent = store.current
            if (
                intent
                and intent.version > version
                and not store.speaking
                and not store._audio_hold
                and not store.is_active(intent.version)
                and intent.version in self.agent.results
            ):
                return
            await asyncio.sleep(0.005)


def recorded_ms() -> list[float]:
    rows = [json.loads(line) for line in RECORDED.read_text().splitlines()]
    return [float(ms) for row in rows for ms in row["model_ms"]]


@asynccontextmanager
async def open_benchmark(
    mode: Mode, args: argparse.Namespace, key: str | None, cap: int, seed: str
) -> AsyncIterator[Session]:
    options: dict[str, Any] = dict(args.set)
    if key:
        options["GROQ_API_KEY"] = key
    settings = Settings(
        mode=mode,
        model_provider="mock" if args.model == "simulated" else args.model,
        screen_provider="browser",
        desktop_provider="browser",
        speech_provider="moonshine",
        browser_headless=True,
        max_steps=7,
        **options,
    )
    latch = StopLatch()
    providers = create_providers(settings, latch=latch)
    assert isinstance(providers.desktop, BrowserExecutor)
    browser = providers.desktop.session
    inner = providers.model
    if args.model == "simulated":
        recorded = recorded_ms()
        # Pair by round, task and completed actions even when call counts differ.
        inner = ReplayModel(recorded, lambda: model.moved, f"{args.seed}:{seed}")
    model = BenchModel(inner, browser, cap)
    audio = LiveAudio()
    async with agent_session(
        settings,
        providers=replace(providers, model=model),
        latch=latch,
        live=True,
        voice=True,
        audio=audio,
    ) as session:
        yield Session(session, browser, audio, model)


def environment(args: argparse.Namespace) -> Row:
    def run(*command: str) -> str:
        return subprocess.run(command, capture_output=True, text=True, check=False).stdout.strip()

    settings = Settings()
    return {
        "started_at": datetime.now(UTC).isoformat(),
        "model": settings.groq_model if args.model == "groq" else "simulated",
        "rounds": args.rounds,
        "cold": args.cold,
        "seed": args.seed,
        "delay_scheme": "scenario-step-v1" if args.model == "simulated" else "live",
        "idle_s": args.idle,
        "settings": dict(args.set),
        "commit": run("git", "rev-parse", "--short", "HEAD"),
        "uncommitted_changes": bool(run("git", "status", "--porcelain")),
        "machine": f"{run('sysctl', '-n', 'machdep.cpu.brand_string')}, "
        f"{psutil.virtual_memory().total // 2**30} GB",
        "macos": platform.mac_ver()[0],
        "python": platform.python_version(),
        "moonshine": package_version("moonshine-voice"),
        "playwright": package_version("playwright"),
        "power": run("pmset", "-g", "batt").splitlines()[0],
    }


class Output:
    def __init__(self, folder: Path) -> None:
        self.path = folder / "trials.jsonl"
        folder.mkdir(parents=True, exist_ok=True)
        lines = self.path.read_text().splitlines() if self.path.exists() else []
        self.rows: list[Row] = [json.loads(line) for line in lines]

    def has(self, start: str, number: int, name: str, mode: str) -> bool:
        key = (start, number, name, mode)
        return any((r["start"], r["round"], r["scenario"], r["mode"]) == key for r in self.rows)

    def add(self, row: Row) -> None:
        if row["slept"]:
            # Its calls still count for the budget, but its times mean nothing.
            row = row | {"start": f"discarded {row['start']}"}
        self.rows.append(row)
        with self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(row) + "\n")
        latency = row["end_to_visible_ms"]
        print(
            f"{row['start']} {row['round']:>3} {row['mode']:<11}{row['scenario']:<16}"
            f"{'pass' if row['success'] else 'FAIL':<5}"
            f"{f'{latency:.0f} ms' if latency else '-':>8}  calls {row['calls']}  "
            f"{row['performed']}",
            flush=True,
        )

    def left(self, args: argparse.Namespace) -> int:
        """Calls still allowed, or 0 if either limit is close."""
        calls = args.max_calls - sum(r["calls"] for r in self.rows)
        money = args.max_usd - sum(r["usd"] for r in self.rows)
        return calls if calls >= CALLS_PER_TRIAL and money >= 0.02 else 0


def read_key(args: argparse.Namespace) -> str | None:
    if args.model != "groq" or not args.env_file:
        return None
    return dotenv_values(args.env_file, interpolate=False).get("GROQ_API_KEY")


async def warm(args: argparse.Namespace, output: Output) -> bool:
    """False if the budget ran out."""
    rng = random.Random(args.seed)
    for number in range(1, args.rounds + 1):
        names = list(args.scenario)
        rng.shuffle(names)
        for mode in rng.sample(MODES, 2):
            todo = [n for n in names if not output.has("warm", number, n, mode)]
            if not todo:
                continue
            cap = output.left(args)
            if not cap:
                return False
            async with open_benchmark(mode, args, read_key(args), cap, f"warm{number}") as session:
                # The first command is not measured here. Cold trials cover it.
                if args.model == "simulated":
                    await session.trial("click")
                for name in todo:
                    if not output.left(args):
                        return False
                    row = await session.trial(name, args.idle)
                    labels = {"start": "warm", "round": number, "scenario": name, "mode": mode}
                    output.add({**labels, "model": args.model, "ready_ms": None, **row})
    return True


async def cold(args: argparse.Namespace, output: Output) -> None:
    rng = random.Random(args.seed + 1)
    for number in range(1, args.cold + 1):
        for mode in rng.sample(MODES, 2):
            if output.has("cold", number, "click", mode) or not output.left(args):
                continue
            command = [sys.executable, "-m", "benchmarks.compare", "--child", mode]
            command += [
                "--model",
                args.model,
                "--child-round",
                str(number),
                "--seed",
                str(args.seed),
            ]
            if args.env_file:
                command += ["--env-file", str(args.env_file)]
            for setting in args.set:
                command += ["--set", "=".join(setting)]
            child = await asyncio.create_subprocess_exec(
                *command,
                env=os.environ | {"SKYPULSE_BENCH_START": str(time.time_ns())},
                stdout=subprocess.PIPE,
            )
            text, _ = await child.communicate()
            if child.returncode:
                print(f"cold {mode} could not run")
                continue
            output.add(json.loads(text.decode().splitlines()[-1]))


async def one_cold_trial(args: argparse.Namespace) -> None:
    launched = int(os.environ["SKYPULSE_BENCH_START"])
    key, seed = read_key(args), f"cold{args.child_round}"
    async with open_benchmark(args.child, args, key, CALLS_PER_TRIAL, seed) as session:
        ready_ms = (time.time_ns() - launched) / 1e6
        row = await session.trial("click")
    labels = {"start": "cold", "round": args.child_round, "scenario": "click", "mode": args.child}
    print(json.dumps({**labels, "model": args.model, "ready_ms": ready_ms, **row}))


def check_resume(previous: Row, current: Row) -> None:
    """Do not pool older random-stream measurements with paired logical steps."""
    for key in ("model", "delay_scheme", "seed", "settings", "idle_s"):
        if previous.get(key) != current.get(key):
            raise SystemExit(f"Different benchmark {key}. Use a new output folder.")


async def main(args: argparse.Namespace) -> None:
    configure_logging("ERROR", "text")
    if args.child:
        await one_cold_trial(args)
        return
    for name in args.scenario:
        if SCENARIOS[name].phrases:
            recording(name)
    output = Output(args.out)
    metadata = args.out / "environment.jsonl"
    current = environment(args)
    if output.rows:
        if not metadata.is_file():
            raise SystemExit("Missing run metadata. Use a new output folder.")
        for line in metadata.read_text().splitlines():
            check_resume(json.loads(line), current)
    with metadata.open("a", encoding="utf-8") as file:
        file.write(json.dumps(current) + "\n")
    try:
        await cold(args, output)
        if not await warm(args, output):
            print("Budget reached")
    except SkyPulseError as error:
        print(f"Stopped: {error}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["simulated", "groq"], default="simulated")
    parser.add_argument("--env-file", type=Path, help="read GROQ_API_KEY from here")
    parser.add_argument("--rounds", type=int, default=5, help="warm trials per scenario and mode")
    parser.add_argument("--cold", type=int, default=3, help="cold trials per mode")
    parser.add_argument("--scenario", choices=SCENARIOS, action="append")
    parser.add_argument("--idle", type=float, help="seconds for the idle scenario")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--max-calls", type=int)
    parser.add_argument("--max-usd", type=float, default=0.10)
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        type=lambda text: text.split("=", 1),
        metavar="SETTING=VALUE",
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--child", choices=MODES, help=argparse.SUPPRESS)
    parser.add_argument("--child-round", type=int, default=1, help=argparse.SUPPRESS)
    options = parser.parse_args()
    if any(len(pair) != 2 or pair[0].lower().endswith("api_key") for pair in options.set):
        parser.error("Use --set NAME=VALUE for non-secret settings and --env-file for credentials.")
    options.scenario = options.scenario or list(SCENARIOS)
    default_name = "compare_local" if options.model == "simulated" else "compare_groq"
    options.out = options.out or Path("benchmarks/results") / default_name
    if options.max_calls is None:
        options.max_calls = 100_000 if options.model == "simulated" else 50
    asyncio.run(main(options))
