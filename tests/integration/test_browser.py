"""The sequential agent on the real test page in headless Chrome, with the mock model."""

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from playwright.async_api import Error

from skypulse.agents.concurrent import open_session
from skypulse.agents.sequential import Outcome, RunStatus, SequentialAgent
from skypulse.config import Settings
from skypulse.models import TypeText
from skypulse.providers.browser import BrowserExecutor, BrowserSession
from skypulse.providers.browser.session import REGION
from skypulse.providers.mock import MockDesktop, MockModel
from skypulse.providers.registry import Providers, create_providers
from skypulse.state import StopLatch

pytestmark = [
    pytest.mark.browser,
    pytest.mark.skipif(
        not Path("/Applications/Google Chrome.app").exists(), reason="Google Chrome is missing"
    ),
]


@pytest.fixture
def latch() -> StopLatch:
    return StopLatch()


@pytest.fixture
def config() -> Settings:
    return Settings(
        screen_provider="browser", desktop_provider="browser", browser_headless=True, settle_s=0.05
    )


@pytest.fixture
async def providers(config: Settings, latch: StopLatch) -> AsyncIterator[Providers]:
    active = create_providers(config, latch=latch)
    await active.start()
    yield active
    await active.close()


def _session(providers: Providers) -> BrowserSession:
    assert isinstance(providers.desktop, BrowserExecutor)
    return providers.desktop.session


async def test_types_and_saves(providers: Providers, config: Settings, latch: StopLatch) -> None:
    agent = SequentialAgent(providers, config, latch, live=True)
    result = await agent.run("enter asha as the name and save")
    assert result.status is RunStatus.COMPLETED
    assert [s.screen_changed for s in result.steps] == [True, True]
    page = _session(providers).page
    assert await page.locator("#status").inner_text() == "Save clicked: Asha"


async def test_concurrent_types_and_saves_once(
    providers: Providers, config: Settings, latch: StopLatch
) -> None:
    async with open_session(providers, config, latch, live=True) as session:
        result = await session.agent.run("enter asha as the name and save")
    assert result.status is RunStatus.COMPLETED
    browser = _session(providers)
    assert await browser.page.locator("#status").inner_text() == "Save clicked: Asha"
    clicks = [e["detail"] for e in await browser.events() if e["kind"] == "click"]
    assert clicks == ["name", "save"]


async def test_scroll_key_and_dry_run(
    providers: Providers, config: Settings, latch: StopLatch
) -> None:
    session = _session(providers)
    await SequentialAgent(providers, config, latch).run("scroll down")
    assert await session.events() == []
    agent = SequentialAgent(providers, config, latch, live=True)
    await agent.run("press tab")
    assert (await session.events())[-1] == {"kind": "key", "detail": "Tab"}
    await agent.run("scroll down")
    assert (await session.events())[-1]["kind"] == "scroll"
    assert await session.page.evaluate("scrollY") == 300


async def test_escape_stops_typing_part_way(
    providers: Providers, config: Settings, latch: StopLatch
) -> None:
    session, text = _session(providers), "x" * 500
    assert isinstance(providers.model, MockModel)
    box = MockDesktop().box_for("Name")
    providers.model.responses["long"] = [TypeText(target_label="Name", box=box, text=text)]
    agent = SequentialAgent(providers, config, latch, live=True)
    run = asyncio.create_task(agent.run("long"))
    await session.page.wait_for_function("document.getElementById('name').value.length >= 5")
    await session.page.keyboard.press("Escape")
    result = await run
    assert result.status is RunStatus.STOPPED
    assert result.steps[0].outcome is Outcome.UNKNOWN
    typed = await session.page.input_value("#name")
    assert 5 <= len(typed) < len(text)
    await asyncio.sleep(0.1)
    assert await session.page.input_value("#name") == typed


async def test_page_cannot_reach_the_network_or_leave(
    providers: Providers, config: Settings, latch: StopLatch
) -> None:
    page = _session(providers).page
    blocked = "fetch('https://example.com/').then(() => 'reached', () => 'blocked')"
    assert await page.evaluate(blocked) == "blocked"
    with pytest.raises(Error):
        await page.goto("https://example.com/")
    result = await SequentialAgent(providers, config, latch, live=True).run("scroll down")
    assert result.status is RunStatus.FAILED


async def test_closed_window_is_reported(
    providers: Providers, config: Settings, latch: StopLatch
) -> None:
    await _session(providers).page.close()
    result = await SequentialAgent(providers, config, latch, live=True).run("scroll down")
    assert result.status is RunStatus.FAILED
    assert "not open" in result.message
    assert not (await providers.health())["screen"].healthy


async def test_layout_matches_the_mock_desktop(providers: Providers) -> None:
    desktop, page = MockDesktop(), _session(providers).page
    for widget in desktop.widgets:
        x, y = REGION.center_of(desktop.box_for(widget.label))
        hit = await page.evaluate("([x, y]) => document.elementFromPoint(x, y).id", [x, y])
        assert hit == widget.label.lower()
