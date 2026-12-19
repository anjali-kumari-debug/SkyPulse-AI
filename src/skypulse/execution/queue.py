"""Bounded hand-over from inference to the single executor."""

import asyncio
from dataclasses import dataclass, field
from enum import StrEnum

from skypulse.models import ActionEnvelope, Frame


class Verdict(StrEnum):
    EXECUTED = "executed"
    PLANNED = "planned"  # Dry run
    DECLINED = "declined"
    STALE = "stale"  # The target changed. Safe to ask the model again.
    EXPIRED = "expired"  # Too old. Safe to ask the model again.
    SUPERSEDED = "superseded"
    DUPLICATE = "duplicate"
    TARGET_MISMATCH = "target_mismatch"
    FAILED = "failed"  # Never sent
    UNKNOWN = "unknown"  # Sent but not confirmed, so it must never be repeated.


@dataclass(eq=False)
class QueuedAction:
    envelope: ActionEnvelope
    frame: Frame  # What the model saw
    sensitive: bool
    result: asyncio.Future[Verdict] = field(
        default_factory=lambda: asyncio.get_running_loop().create_future()
    )
    message: str = ""

    def resolve(self, verdict: Verdict, message: str = "") -> None:
        if not self.result.done():  # The requester may have been cancelled meanwhile.
            self.message = message
            self.result.set_result(verdict)


class ActionQueue:
    """When full, ``put`` waits. Nothing is silently dropped except superseded actions."""

    def __init__(self, size: int) -> None:
        if size < 1:
            raise ValueError("The action queue must have a positive capacity")
        self._queue: asyncio.Queue[QueuedAction] = asyncio.Queue(size)
        self._discarded = 0

    def __len__(self) -> int:
        return self._queue.qsize()

    async def put(self, item: QueuedAction) -> None:
        if item.envelope.intent_version <= self._discarded:
            item.resolve(Verdict.SUPERSEDED)
            return
        await self._queue.put(item)
        # discard() may have freed the slot while this producer was blocked.
        # Remove it before yielding to a consumer, even during shutdown.
        if item.envelope.intent_version <= self._discarded:
            self.discard(self._discarded)

    async def get(self) -> QueuedAction:
        return await self._queue.get()

    def discard(self, up_to_version: int) -> int:
        """Remove actions of this and older versions. Has no await, so it is atomic."""
        self._discarded = max(self._discarded, up_to_version)
        items = [self._queue.get_nowait() for _ in range(self._queue.qsize())]
        kept = [i for i in items if i.envelope.intent_version > up_to_version]
        for item in items:
            if item in kept:
                self._queue.put_nowait(item)
            else:
                item.resolve(Verdict.SUPERSEDED)
        return len(items) - len(kept)
