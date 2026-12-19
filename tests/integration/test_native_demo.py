"""Real, local AppKit window. Only the demo button can receive an action."""

import sys
from pathlib import Path

import pytest

from benchmarks.native_demo import REGION, SEARCH, NativePanel, run
from skypulse.errors import PolicyError
from skypulse.models import Box

pytestmark = [
    pytest.mark.native,
    pytest.mark.skipif(
        sys.platform != "darwin" or not Path("/usr/bin/swift").exists(),
        reason="AppKit and Swift are required",
    ),
]


async def test_native_rejects_vertically_mirrored_target() -> None:
    panel = NativePanel()
    try:
        await panel.start()
        mirrored = Box(x_min=75, y_min=250, x_max=325, y_max=350)
        action = SEARCH.model_copy(update={"box": mirrored})
        with pytest.raises(PolicyError):
            await panel.execute(action, REGION)
        assert await panel.count() == 0
        await panel.check_target(SEARCH, REGION)
    finally:
        await panel.close()
    assert not (await panel.health()).healthy


async def test_native_both_modes_and_dry_run() -> None:
    await run("concurrent", live=False)
    await run("concurrent", live=True)
    await run("sequential", live=True)
