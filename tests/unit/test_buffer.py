import asyncio
import threading
import time

import pytest

from skypulse.errors import ProviderError
from skypulse.models import Frame, Rect
from skypulse.perception.buffer import LatestFrameBuffer


def _frame(frame_id: int) -> Frame:
    region = Rect(x=0, y=0, width=1, height=1)
    # The pixels repeat the ID, so a torn read would be visible.
    pixels = frame_id.to_bytes(3, "big")
    return Frame(
        frame_id=frame_id, region=region, window_id=0, app_id="t", width=1, height=1, pixels=pixels
    )


async def test_only_the_newest_frame_is_kept() -> None:
    buffer = LatestFrameBuffer()
    assert buffer.latest() is None
    for i in range(1, 6):
        buffer.publish(_frame(i))
    assert (await buffer.wait_newer()).frame_id == 5
    assert buffer.counts() == (5, 4)
    buffer.publish(_frame(6))  # Frame 5 was read, so replacing it is not a drop.
    assert buffer.counts() == (6, 4)


def test_frame_ids_must_increase() -> None:
    buffer = LatestFrameBuffer()
    buffer.publish(_frame(2))
    with pytest.raises(ValueError, match="increase"):
        buffer.publish(_frame(2))


async def test_waits_for_a_newer_frame() -> None:
    buffer = LatestFrameBuffer()
    buffer.publish(_frame(1))
    waiting = asyncio.create_task(buffer.wait_newer(after_id=1))
    await asyncio.sleep(0.02)
    assert not waiting.done()
    threading.Thread(target=buffer.publish, args=[_frame(2)]).start()
    assert (await asyncio.wait_for(waiting, 1)).frame_id == 2


async def test_close_wakes_every_waiter() -> None:
    buffer = LatestFrameBuffer()
    waiting = [asyncio.create_task(buffer.wait_newer()) for _ in range(3)]
    await asyncio.sleep(0)
    buffer.close("gone")
    results = await asyncio.gather(*waiting, return_exceptions=True)
    assert all(isinstance(r, ProviderError) and str(r) == "gone" for r in results)
    buffer.publish(_frame(1))
    assert buffer.latest() is None


async def test_close_only_waiter_survives_cancelled_peer_and_cross_thread_close() -> None:
    buffer = LatestFrameBuffer()
    waiting = asyncio.create_task(buffer.wait_closed())
    cancelled = asyncio.create_task(buffer.wait_closed())
    await asyncio.sleep(0)
    cancelled.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancelled
    buffer.publish(_frame(1))
    buffer.publish(_frame(2))
    await asyncio.to_thread(buffer.close, "capture lost")
    assert await asyncio.wait_for(waiting, 1) == "capture lost"
    assert await buffer.wait_closed() == "capture lost"
    assert buffer.counts() == (2, 1)


async def test_a_busy_event_loop_accumulates_no_wakeups() -> None:
    buffer = LatestFrameBuffer()
    loop = asyncio.get_running_loop()
    calls = 0
    original = loop.call_soon_threadsafe

    def counting(*args: object, **kwargs: object) -> asyncio.Handle:
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)  # type: ignore[arg-type]

    loop.call_soon_threadsafe = counting  # type: ignore[method-assign]
    waiting = asyncio.create_task(buffer.wait_newer())
    await asyncio.sleep(0)
    for i in range(1, 1001):
        buffer.publish(_frame(i))
    assert (await waiting).frame_id == 1000
    assert calls == 1


async def test_concurrent_reads_and_writes() -> None:
    """One writer, three reader threads and an async reader. Reads are whole and never go back."""
    buffer, total = LatestFrameBuffer(), 20_000
    problems: list[str] = []
    done = threading.Event()

    def check(frame: Frame, last: int) -> int:
        if int.from_bytes(frame.pixels, "big") != frame.frame_id:
            problems.append("torn")
        if frame.frame_id < last:
            problems.append("went back")
        return frame.frame_id

    def write() -> None:
        for i in range(1, total + 1):
            buffer.publish(_frame(i))
            if i % 500 == 0:
                time.sleep(0.001)
        done.set()

    def read() -> None:
        last = 0
        while not done.is_set():
            if frame := buffer.latest():
                last = check(frame, last)

    threads = [threading.Thread(target=t) for t in (write, read, read, read)]
    for thread in threads:
        thread.start()
    last = 0
    while last < total:
        last = check(await asyncio.wait_for(buffer.wait_newer(last), 10), last)
    for thread in threads:
        await asyncio.to_thread(thread.join)
    assert problems == []
    assert last == total
