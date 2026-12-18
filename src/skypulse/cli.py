"""Terminal commands: run one instruction, take voice instructions, or show listening."""

import asyncio
import shutil
import signal
import sys
import threading
from argparse import Namespace
from pathlib import Path
from time import perf_counter_ns

from skypulse.agents.concurrent import ConcurrentAgent, IntentResult, open_session
from skypulse.agents.sequential import RunResult, RunStatus, SequentialAgent, StepRecord
from skypulse.config import Settings
from skypulse.errors import SkyPulseError
from skypulse.inference.prompt import describe
from skypulse.perception.listener import MicStatus, VoiceListener
from skypulse.providers.registry import Providers, create_providers
from skypulse.state import StopLatch


async def confirm_in_terminal(description: str) -> bool:
    """Ask a person. Without an interactive terminal, the answer is always no."""
    if not sys.stdin.isatty():
        print(f"Declined (no interactive terminal to confirm in): {description}")
        return False
    loop = asyncio.get_running_loop()
    answer: asyncio.Future[str] = loop.create_future()

    def deliver(text: str) -> None:
        if not answer.done():
            answer.set_result(text)

    def ask() -> None:
        try:
            text = input(f"Sensitive action: {description}. Type 'yes' to allow: ")
        except EOFError:
            text = ""
        if not loop.is_closed():
            loop.call_soon_threadsafe(deliver, text)

    # A daemon thread, so a pending prompt cannot keep the program alive after a stop.
    threading.Thread(target=ask, daemon=True).start()
    return (await answer).strip().lower() == "yes"


def settings_for(args: Namespace) -> Settings:
    """Command-line choices override the configuration for this run."""
    choices: dict[str, object] = {}
    if args.mode:
        choices["mode"] = args.mode
    if args.app:
        name = "browser" if args.app == "testapp" else "mock"
        choices |= {"screen_provider": name, "desktop_provider": name}
    if args.model:
        choices["model_provider"] = args.model
    if args.headless:
        choices["browser_headless"] = True
    return Settings(**choices)  # type: ignore[arg-type]


def print_steps(status: RunStatus, message: str, steps: list[StepRecord]) -> None:
    print(f"\nStatus: {status}" + (f" ({message})" if message else ""))
    for step in steps:
        changed = {True: "screen changed", False: "screen unchanged", None: "not observed"}
        detail = changed[step.screen_changed]
        print(f"  {step.step}. {describe(step.action)} [{step.outcome}, {detail}]")


def print_result(result: RunResult) -> None:
    print_steps(result.status, result.message, result.steps)
    print("\nStep  Stage       Time (ms)")
    for record in result.trace.stages:
        failed = "" if record.ok else "  interrupted"
        print(f"{record.step:>4}  {record.stage:<9} {record.duration_ms:>11.1f}{failed}")
    first = result.trace.first_action_ms
    if first is not None:
        print(f"\nInstruction to first action: {first:.0f} ms")
    print(f"Total: {result.trace.total_ms:.0f} ms")


def print_timeline(agent: ConcurrentAgent, result: IntentResult, start_ns: int) -> None:
    print_steps(result.status, result.message, result.steps)
    print("\nFirst time of each event, after the instruction was final (ms)")
    for event, at_ms in agent.events.timeline(result.version, start_ns).items():
        print(f"  {event:<20} {at_ms:>8.1f}")


async def run_instruction(args: Namespace) -> int:
    settings = settings_for(args)
    latch = StopLatch()
    asyncio.get_running_loop().add_signal_handler(signal.SIGINT, latch.trigger, "Ctrl+C")
    providers = create_providers(settings, latch=latch)
    try:
        await providers.start()
    except SkyPulseError as error:
        print(error, file=sys.stderr)
        return 1
    try:
        print("LIVE: actions will be performed" if args.live else "DRY RUN: nothing is performed")
        if settings.mode == "concurrent":
            return await _run_concurrent(args, settings, providers, latch)
        agent = SequentialAgent(
            providers, settings, latch, live=args.live, confirm=confirm_in_terminal
        )
        result = await agent.run(args.instruction)
        print_result(result)
        if args.trace:
            result.trace.append_to(
                Path(args.trace),
                mode="sequential",
                status=result.status,
                live=args.live,
                model=providers.model.name,
                desktop=providers.desktop.name,
            )
    finally:
        await providers.close()
    return 0 if result.status in {RunStatus.COMPLETED, RunStatus.DRY_RUN} else 1


async def _run_concurrent(
    args: Namespace, settings: Settings, providers: Providers, latch: StopLatch
) -> int:
    async with open_session(
        providers, settings, latch, live=args.live, confirm=confirm_in_terminal
    ) as session:
        start_ns = perf_counter_ns()
        result = await session.agent.run(args.instruction)
        print_timeline(session.agent, result, start_ns)
    if args.trace:
        _save_events(args, session.agent, providers)
    return 0 if result.status in {RunStatus.COMPLETED, RunStatus.DRY_RUN} else 1


def _save_events(args: Namespace, agent: ConcurrentAgent, providers: Providers) -> None:
    agent.events.append_to(
        Path(args.trace), mode="concurrent", live=args.live, model=providers.model.name
    )


async def voice(args: Namespace) -> int:
    """Take spoken instructions until Ctrl+C, always in concurrent mode."""
    settings = settings_for(args).model_copy(
        update={
            "mode": "concurrent",
            "audio_provider": "microphone",
            "speech_provider": "moonshine",
        }
    )
    latch = StopLatch()
    asyncio.get_running_loop().add_signal_handler(signal.SIGINT, latch.trigger, "Ctrl+C")
    providers = create_providers(settings, latch=latch)
    print("Loading speech recognition...")
    try:
        await providers.start()
        async with open_session(
            providers, settings, latch, live=args.live, confirm=confirm_in_terminal, voice=True
        ) as session:
            print("LIVE: actions will be performed" if args.live else "DRY RUN: nothing happens")
            print("● MIC ON. Speak an instruction, or press Ctrl+C to stop.")
            ending = asyncio.create_task(session.wait())
            shown = 0
            while not ending.done():
                await asyncio.wait({ending}, timeout=0.1)
                for version in [v for v in session.agent.results if v > shown]:
                    shown = version
                    result = session.agent.results[version]
                    print_steps(result.status, result.message, result.steps)
            fault = await ending
        print("○ MIC OFF")
        if args.trace:
            _save_events(args, session.agent, providers)
        if fault:
            print(fault, file=sys.stderr)
        return 1 if fault else 0
    except SkyPulseError as error:
        print(error, file=sys.stderr)
        return 1
    finally:
        await providers.close()


def microphone_line(listener: VoiceListener) -> str:
    """One line showing that the microphone is on, how loud it is, and what was understood."""
    status = listener.status
    live = status in {MicStatus.LISTENING, MicStatus.HEARING, MicStatus.NO_SIGNAL}
    bars = round(min(1.0, max(0.0, (listener.meter.level_db + 60) / 50)) * 10) if live else 0
    line = f"{'● MIC ON ' if live else '○ MIC OFF'} {status:<14} [{'|' * bars:<10}]"
    if intent := listener.store.current:
        line += f" v{intent.version} {intent.status}: {intent.text}"
    return line


async def listen(args: Namespace) -> int:
    """Show live transcription and intents. It never performs actions."""
    settings = Settings()
    if not args.mock:
        settings = settings.model_copy(
            update={"audio_provider": "microphone", "speech_provider": "moonshine"}
        )
    latch = StopLatch()
    asyncio.get_running_loop().add_signal_handler(signal.SIGINT, latch.trigger, "Ctrl+C")
    listener = VoiceListener.from_settings(settings)
    print("Loading speech recognition...")
    try:
        await listener.start()
    except SkyPulseError as error:
        print(error, file=sys.stderr)
        return 1
    print("Listening only: nothing is performed. Press Ctrl+C to stop.")
    interactive, shown = sys.stdout.isatty(), ""
    end = asyncio.get_running_loop().time() + args.seconds if args.seconds else None
    try:
        while not latch.is_set and listener.status not in {MicStatus.OFF, MicStatus.FAILED}:
            if end and asyncio.get_running_loop().time() >= end:
                break
            line = microphone_line(listener)
            if interactive:
                width = shutil.get_terminal_size().columns - 1
                print(f"\r{line[:width]:<{width}}", end="", flush=True)
            elif (words := line.split("] ")[-1]) != shown:
                shown = words
                print(line, flush=True)
            await asyncio.sleep(0.05)
    finally:
        await listener.close()
    print(f"\n{microphone_line(listener)}")
    delays = [t.end_to_final_ms for t in listener.timings if t.end_to_final_ms and t.committed]
    if delays:
        typical = sorted(delays)[len(delays) // 2]
        print(f"{len(delays)} instructions; typically understood {typical:.0f} ms after speech")
    if listener.error:
        print(listener.error, file=sys.stderr)
        return 1
    return 0
