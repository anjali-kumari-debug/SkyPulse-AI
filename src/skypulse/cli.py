"""Terminal commands: run one instruction, take voice instructions, or show listening."""

import asyncio
import shutil
import signal
import sys
import threading
from argparse import Namespace
from pathlib import Path
from time import perf_counter_ns

from skypulse.agents.concurrent import ConcurrentAgent, IntentResult
from skypulse.agents.sequential import RunResult, RunStatus, StepRecord
from skypulse.config import Settings
from skypulse.errors import SkyPulseError
from skypulse.inference.prompt import describe
from skypulse.perception.listener import MicStatus, VoiceListener
from skypulse.session import agent_session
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
    settings = Settings(**choices)  # type: ignore[arg-type]
    if args.command == "voice":
        if "mode" not in settings.model_fields_set:
            settings = settings.model_copy(update={"mode": "concurrent"})
        settings = settings.model_copy(
            update={"audio_provider": "microphone", "speech_provider": "moonshine"}
        )
    return settings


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
    """Use the same session lifecycle for typed and voice commands."""
    settings, latch = settings_for(args), StopLatch()
    loop = asyncio.get_running_loop()
    loop.add_signal_handler(signal.SIGINT, latch.trigger, "Ctrl+C")
    spoken = args.command == "voice"
    try:
        async with agent_session(
            settings, live=args.live, voice=spoken, confirm=confirm_in_terminal, latch=latch
        ) as session:
            print(
                "LIVE: actions will be performed" if args.live else "DRY RUN: nothing is performed"
            )
            labels = dict(
                mode=settings.mode,
                live=args.live,
                model=session.providers.model.name,
                desktop=session.providers.desktop.name,
            )
            if spoken:
                print(f"● MIC ON ({settings.mode}). Speak an instruction, or press Ctrl+C to stop.")
                ending = asyncio.create_task(session.wait())
                shown = 0
                try:
                    while not ending.done():
                        await asyncio.wait({ending}, timeout=0.1)
                        for version, item in list(session.results.items()):
                            if version <= shown:
                                continue
                            shown = version
                            print_steps(item.status, item.message, item.steps)
                            if args.trace and isinstance(item, RunResult):
                                item.trace.append_to(Path(args.trace), status=item.status, **labels)
                    fault = await ending
                finally:
                    ending.cancel()
                    await asyncio.gather(ending, return_exceptions=True)
                if fault:
                    print(fault, file=sys.stderr)
                code = 1 if fault else 0
            else:
                start_ns = perf_counter_ns()
                result = await session.run(args.instruction)
                if isinstance(result, RunResult):
                    print_result(result)
                    if args.trace:
                        result.trace.append_to(Path(args.trace), status=result.status, **labels)
                else:
                    assert isinstance(session.agent, ConcurrentAgent)
                    print_timeline(session.agent, result, start_ns)
                code = 0 if result.status in {RunStatus.COMPLETED, RunStatus.DRY_RUN} else 1
        if spoken:
            print("○ MIC OFF")
        if args.trace and isinstance(session.agent, ConcurrentAgent):
            session.agent.events.append_to(Path(args.trace), **labels)
        return code
    except SkyPulseError as error:
        print(error, file=sys.stderr)
        return 1
    finally:
        loop.remove_signal_handler(signal.SIGINT)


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
    if not listener.timings:
        if listener.meter.last_voice_ns is None:
            print("No sound above the detection threshold. Check the input device and volume.")
        else:
            print("Sound detected without a final transcript. Speak clearly and pause afterwards.")
    return 0
