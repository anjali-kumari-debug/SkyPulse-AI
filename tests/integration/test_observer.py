import asyncio
import gc
import threading
import time
from dataclasses import replace
from typing import override

import pytest

from benchmarks.observe import stress
from skypulse.config import Settings
from skypulse.errors import ProviderError
from skypulse.models import Rect
from skypulse.perception import source as source_module
from skypulse.perception.observer import APP_ID, ScreenObserver
from skypulse.perception.source import MssSource, RawImage, has_screen_permission
from tests.frames import SyntheticSource


def _observer_threads() -> int:
    return sum(t.name == "screen-observer" for t in threading.enumerate())


async def test_stress_30_fps_producer_2_fps_consumer() -> None:
    gc.collect()  # Frames left over from other tests would be counted as ours.
    source = SyntheticSource(Rect(x=0, y=0, width=1470, height=956))
    async with ScreenObserver(source, fps=30) as observer:
        result = await stress(observer, seconds=6, consumer_fps=2)
    metrics = result.metrics
    assert metrics.actual_fps > 25
    assert 10 <= result.consumed <= 13
    # The newest frame every time, and fresh: not the next one in some queue.
    assert result.stale_reads == 0
    assert result.read_age.max_ms < 150
    assert metrics.overwritten > 100
    assert metrics.overwritten + result.consumed >= metrics.changed - 2
    # Bounded: buffer, frame being built, and the consumer's current and previous frames.
    assert result.live_frames_peak <= 4
    assert result.memory_end_mb - result.memory_start_mb < 40
    assert result.loop_delay.p95_ms < 20


async def test_still_screen_publishes_once() -> None:
    async with ScreenObserver(SyntheticSource(moving=False), fps=30) as observer:
        await asyncio.sleep(0.5)
        metrics, frame = observer.metrics(), observer.latest()
    assert frame is not None and frame.frame_id == 1
    assert metrics.changed == 1
    assert metrics.unchanged >= 8
    # The frame is old, but it was confirmed to match the screen moments ago.
    assert metrics.frame_age_ms is not None and metrics.frame_age_ms > 400
    assert metrics.checked_age_ms is not None and metrics.checked_age_ms < 200


async def test_identical_pixels_in_a_different_window_are_a_change() -> None:
    class Windows(SyntheticSource):
        window = 1

        @override
        def grab(self) -> RawImage:
            return replace(super().grab(), window_id=self.window)

    source = Windows(moving=False)
    async with ScreenObserver(source, fps=30) as observer:
        first = await observer.wait_newer()
        source.window = 2
        second = await asyncio.wait_for(observer.wait_newer(first.frame_id), 1)
        assert first.pixels == second.pixels
        assert (first.window_id, second.window_id) == (1, 2)


async def test_frames_have_ids_times_fingerprints_and_screen_coordinates() -> None:
    region = Rect(x=50, y=60, width=400, height=300)
    source = SyntheticSource(region, scale=2)
    async with ScreenObserver(source, fps=30, max_edge=400) as observer:
        first = await observer.wait_newer()
        second = await observer.wait_newer(first.frame_id)
    assert second.frame_id > first.frame_id
    assert second.captured_at_ns > first.captured_at_ns
    assert second.fingerprint != first.fingerprint
    assert (first.width, first.height, first.region) == (400, 300, region)
    assert first.to_screen((0, 0)) == (50, 60)
    assert first.app_id == APP_ID
    assert APP_ID not in Settings().approved_apps


async def test_rate_is_respected() -> None:
    source = SyntheticSource()
    async with ScreenObserver(source, fps=10) as observer:
        await asyncio.sleep(1)
        assert 8 <= observer.metrics().captured <= 12


@pytest.mark.parametrize("fps", [0, -1, 31])
def test_invalid_rates(fps: float) -> None:
    with pytest.raises(ValueError, match="fps"):
        ScreenObserver(SyntheticSource(), fps=fps)


async def test_slow_capture_skips_slots_and_never_blocks_the_loop() -> None:
    class Slow(SyntheticSource):
        @override
        def grab(self) -> RawImage:
            time.sleep(0.12)
            return super().grab()

    async with ScreenObserver(Slow(), fps=30) as observer:
        worst = 0.0
        for _ in range(50):
            start = time.perf_counter()
            await asyncio.sleep(0.01)
            worst = max(worst, time.perf_counter() - start)
        metrics = observer.metrics()
    assert worst < 0.1
    assert metrics.missed_ticks >= 6
    assert metrics.captured <= 7


async def test_slightly_late_captures_do_not_halve_the_rate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 35 ms capture must run back-to-back without skipping to the next slot."""
    from skypulse.perception import observer as module

    # Model capture and scheduler waits on one clock. OS sleep can overshoot
    # the intended capture duration, especially on shared runners.
    now_ns = 1_000_000_000
    waits: list[float] = []

    class NearLimit(SyntheticSource):
        @override
        def grab(self) -> RawImage:
            nonlocal now_ns
            now_ns += 35_000_000
            return super().grab()

    source = NearLimit()
    observer = ScreenObserver(source, fps=30)

    def wait(delay: float) -> bool:
        nonlocal now_ns
        waits.append(delay)
        now_ns += round(delay * 1e9)
        if source.grabs >= 45:
            observer._stop.set()
        return observer._stop.is_set()

    monkeypatch.setattr(module, "perf_counter", lambda: now_ns / 1e9)
    monkeypatch.setattr(module, "perf_counter_ns", lambda: now_ns)
    monkeypatch.setattr(observer._stop, "wait", wait)
    observer._run()
    metrics = observer.metrics()
    assert metrics.captured == 45
    assert metrics.actual_fps == pytest.approx(1000 / 35)
    assert waits == [0.0] * 45


async def test_shutdown_releases_everything_on_the_capture_thread() -> None:
    source = SyntheticSource()
    observer = ScreenObserver(source, fps=30)
    await observer.start()
    waiting = asyncio.create_task(observer.wait_newer(10**9))
    await asyncio.sleep(0.05)
    await observer.close()
    await observer.close()
    with pytest.raises(ProviderError, match="stopped"):
        await waiting
    grabs = source.grabs
    await asyncio.sleep(0.1)
    assert source.grabs == grabs
    assert source.closed
    assert len(source.threads) == 1 and threading.get_ident() not in source.threads
    assert observer.latest() is None
    assert _observer_threads() == 0
    with pytest.raises(RuntimeError, match="only once"):
        await observer.start()


class Flaky(SyntheticSource):
    """Fails for the given grab numbers."""

    def __init__(self, failing: range) -> None:
        super().__init__()
        self.failing = failing
        self.attempts = 0

    @override
    def grab(self) -> RawImage:
        self.attempts += 1
        if self.attempts in self.failing:
            raise ProviderError("display asleep")
        return super().grab()


async def test_brief_failures_are_survived() -> None:
    async with ScreenObserver(Flaky(range(3, 6)), fps=30) as observer:
        await asyncio.sleep(0.4)
        metrics = observer.metrics()
    assert metrics.errors == 3
    assert metrics.captured > 3


async def test_lasting_failure_reaches_the_reader_and_drops_the_frame() -> None:
    observer = ScreenObserver(Flaky(range(3, 1000)), fps=30)
    await observer.start()
    with pytest.raises(ProviderError, match="display asleep"):
        async with asyncio.timeout(2):
            await observer.wait_newer(10**9)
    assert observer.latest() is None  # An unverifiable frame must not look current.
    await observer.close()
    assert _observer_threads() == 0


async def test_failed_start_is_reported_and_cleaned_up() -> None:
    class Broken(SyntheticSource):
        @override
        def open(self) -> None:
            raise ProviderError("no screen")

    source = Broken()
    with pytest.raises(ProviderError, match="no screen"):
        await ScreenObserver(source).start()
    assert source.closed
    assert _observer_threads() == 0


async def test_missing_permission_is_explained(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(source_module, "has_screen_permission", lambda: False)
    with pytest.raises(ProviderError, match="Screen recording is not allowed"):
        await ScreenObserver(MssSource()).start()


@pytest.mark.screen
@pytest.mark.skipif(not has_screen_permission(), reason="screen recording is not allowed")
async def test_real_screen() -> None:
    region = Rect(x=101, y=77, width=333, height=211)
    settings = Settings(observe_region=region, observe_fps=30)
    async with ScreenObserver.from_settings(settings) as observer:
        frame = observer.latest()
        await asyncio.sleep(0.5)
        metrics = observer.metrics()
    assert frame is not None
    assert (frame.region, frame.width, frame.height) == (region, 333, 211)
    assert metrics.captured >= 8
    assert metrics.errors == 0


@pytest.mark.screen
@pytest.mark.skipif(not has_screen_permission(), reason="screen recording is not allowed")
@pytest.mark.parametrize(
    "source",
    [MssSource(monitor=99), MssSource(region=Rect(x=0, y=0, width=99_999, height=10))],
)
async def test_invalid_selection_is_rejected(source: MssSource) -> None:
    with pytest.raises(ProviderError, match=r"not found|must fit"):
        await ScreenObserver(source).start()
