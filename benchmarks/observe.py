"""Stress the screen observer with a fast producer and a slow consumer.

    uv run python -m benchmarks.observe --source synthetic --seconds 60
    uv run python -m benchmarks.observe --source screen --seconds 60

The consumer stands in for a model that handles 2 frames per second. Images stay in memory;
only numbers are printed.
"""

import argparse
import asyncio
import gc
import json
from dataclasses import asdict, dataclass
from time import perf_counter, perf_counter_ns

from skypulse.config import Settings
from skypulse.models import Frame, Rect
from skypulse.perception.observer import ObserverMetrics, ScreenObserver, Timing
from tests.frames import SyntheticSource


@dataclass
class StressResult:
    metrics: ObserverMetrics
    seconds: float
    consumed: int
    stale_reads: int  # Reads that returned something older than the newest published frame.
    read_age: Timing  # Age of each frame at the moment the consumer received it.
    memory_start_mb: float
    memory_end_mb: float
    memory_peak_mb: float
    live_frames_peak: int
    loop_delay: Timing  # How late the event loop woke up: near zero if nothing blocks it.


async def stress(observer: ScreenObserver, seconds: float, consumer_fps: float) -> StressResult:
    """Run a started observer against a slow consumer."""
    ages: list[float] = []
    delays: list[float] = []
    memory: list[float] = []
    frames: list[int] = []
    stale = 0
    start = perf_counter()
    deadline = start + seconds

    async def consume() -> None:
        nonlocal stale
        last = 0
        while perf_counter() < deadline:
            before = observer.metrics().changed
            frame = await observer.wait_newer(last)
            ages.append((perf_counter_ns() - frame.captured_at_ns) / 1e6)
            stale += frame.frame_id < before or frame.frame_id <= last
            last = frame.frame_id
            await asyncio.sleep(1 / consumer_fps)

    async def probe_loop() -> None:
        while perf_counter() < deadline:
            expected = perf_counter() + 0.01
            await asyncio.sleep(0.01)
            delays.append((perf_counter() - expected) * 1000)

    async def probe_memory() -> None:
        while perf_counter() < deadline:
            memory.append(observer.metrics().memory_mb)
            frames.append(sum(isinstance(o, Frame) for o in gc.get_objects()))
            await asyncio.sleep(0.5)

    # A still screen publishes nothing, so do not wait past the deadline for a new frame.
    consumer = asyncio.create_task(consume())
    await asyncio.gather(probe_loop(), probe_memory())
    metrics = observer.metrics()
    await asyncio.wait({consumer}, timeout=1 / consumer_fps)
    consumer.cancel()
    results = await asyncio.gather(consumer, return_exceptions=True)
    if isinstance(results[0], Exception):
        raise results[0]

    settled = memory[len(memory) // 5 :]  # Skip warm-up.
    return StressResult(
        metrics=metrics,
        seconds=seconds,
        consumed=len(ages),
        stale_reads=stale,
        read_age=Timing.of(ages),
        memory_start_mb=settled[0],
        memory_end_mb=settled[-1],
        memory_peak_mb=max(settled),
        live_frames_peak=max(frames),
        loop_delay=Timing.of(delays),
    )


async def main(args: argparse.Namespace) -> None:
    if args.source == "synthetic":
        source = SyntheticSource(Rect(x=0, y=0, width=1470, height=956))
        observer = ScreenObserver(source, fps=args.fps, max_edge=args.max_edge)
    else:
        settings = Settings(observe_fps=args.fps, observe_max_edge=args.max_edge)
        observer = ScreenObserver.from_settings(settings)
    async with observer:
        result = await stress(observer, args.seconds, args.consumer_fps)
    print(json.dumps(asdict(result), indent=2, default=lambda v: round(v, 2)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["synthetic", "screen"], default="synthetic")
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--fps", type=float, default=30)
    parser.add_argument("--consumer-fps", type=float, default=2)
    parser.add_argument("--max-edge", type=int)
    asyncio.run(main(parser.parse_args()))
