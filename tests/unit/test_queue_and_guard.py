import asyncio
from uuid import uuid4

import pytest

from skypulse.execution.guard import still_valid
from skypulse.execution.queue import ActionQueue, QueuedAction, Verdict
from skypulse.models import ActionEnvelope, Click, Frame, Scroll
from skypulse.providers.mock import MockDesktop, MockScreen


async def frame_of(desktop: MockDesktop) -> Frame:
    return await MockScreen(desktop).capture()


async def item(version: int, step: int = 1) -> QueuedAction:
    envelope = ActionEnvelope(
        action=Scroll(direction="down"),
        request_id=uuid4(),
        intent_version=version,
        frame_id=1,
        step=step,
        expires_at_ns=1,
    )
    return QueuedAction(envelope, await frame_of(MockDesktop()), sensitive=False)


async def test_full_queue_makes_the_producer_wait() -> None:
    queue = ActionQueue(2)
    items = [await item(1, step) for step in (1, 2, 3)]
    await queue.put(items[0])
    await queue.put(items[1])
    third = asyncio.create_task(queue.put(items[2]))
    await asyncio.sleep(0.01)
    assert not third.done()
    assert len(queue) == 2
    assert [await queue.get() for _ in items] == items  # In order, with nothing lost
    await third


async def test_discard_removes_only_superseded_actions_and_frees_space() -> None:
    queue = ActionQueue(2)
    old, new, waiting = await item(1), await item(3), await item(3, 2)
    await queue.put(old)
    await queue.put(new)
    put = asyncio.create_task(queue.put(waiting))
    await asyncio.sleep(0)
    assert queue.discard(up_to_version=2) == 1
    assert await old.result is Verdict.SUPERSEDED
    await asyncio.wait_for(put, 1)
    assert [await queue.get(), await queue.get()] == [new, waiting]


async def test_result_is_set_once() -> None:
    one = await item(1)
    one.resolve(Verdict.EXECUTED)
    one.resolve(Verdict.STALE)
    assert await one.result is Verdict.EXECUTED


async def test_blocked_producers_cannot_refill_a_discarded_queue() -> None:
    queue = ActionQueue(1)
    items = [await item(1, step) for step in range(1, 5)]
    await queue.put(items[0])
    pending = [asyncio.create_task(queue.put(i)) for i in items[1:]]
    await asyncio.sleep(0)
    assert not any(p.done() for p in pending)
    assert queue.discard(1) == 1
    await asyncio.wait_for(asyncio.gather(*pending), 1)
    assert len(queue) == 0
    assert all(i.result.result() is Verdict.SUPERSEDED for i in items)
    current = await item(2)
    await queue.put(current)
    assert await queue.get() is current


@pytest.mark.parametrize(
    ("label", "x", "valid"),
    [("Search", 327, False), ("Search", 20, False), ("Save", 20, True)],
)
async def test_only_changes_at_the_target_matter(label: str, x: int, valid: bool) -> None:
    desktop = MockDesktop()
    click = Click(target_label="Search", box=desktop.box_for("Search"))
    seen = await frame_of(desktop)
    assert still_valid(click, seen, await frame_of(desktop))
    desktop.move_widget(label, x, desktop.widget(label).rect.y)
    now = await frame_of(desktop)
    assert still_valid(click, seen, now) is valid
    assert still_valid(Scroll(direction="down"), seen, now)


async def test_a_moved_or_different_window_is_never_valid() -> None:
    desktop = MockDesktop()
    seen = await frame_of(desktop)
    desktop.region = desktop.region.model_copy(update={"x": 0})
    assert not still_valid(Scroll(direction="down"), seen, await frame_of(desktop))
    desktop = MockDesktop(window_id=2)
    assert not still_valid(Scroll(direction="down"), seen, await frame_of(desktop))
