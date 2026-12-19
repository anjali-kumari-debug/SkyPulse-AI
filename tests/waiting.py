import asyncio
from collections.abc import Callable


async def until(condition: Callable[[], bool], timeout_s: float = 3) -> None:
    """Wait for something that offers no event of its own."""
    async with asyncio.timeout(timeout_s):
        while not condition():  # noqa: ASYNC110
            await asyncio.sleep(0.002)
