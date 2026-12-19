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


@pytest.mark.parametrize("case", ["baseline", "normal", "search", "moving", "correction"])
async def test_session_demo_in_chrome(case: str) -> None:
    from benchmarks.session_demo import play

    report = await play(case)
    assert report["success"], report


async def test_directory_filter_and_scrolling(providers: Providers) -> None:
    page = _session(providers).page
    people = page.locator("#people")
    assert await people.evaluate("el => el.scrollHeight > el.clientHeight")
    await people.hover()
    await page.mouse.wheel(0, 160)
    await page.wait_for_function("document.querySelector('#people').scrollTop > 0")
    await page.fill("#filter", "Mira")
    assert await people.inner_text() == "Mira Shah"
    await page.fill("#filter", "Nobody")
    assert await page.inner_text("#count") == "0"


async def test_injected_browser_esc_stops_orchestrated_session(config: Settings) -> None:
    from skypulse.session import agent_session

    settings = config.model_copy(update={"mode": "concurrent"})
    providers = create_providers(settings)
    async with agent_session(settings, providers=providers, live=True) as session:
        browser = _session(providers)
        await browser.page.keyboard.press("Escape")
        assert providers.latch
        await asyncio.wait_for(providers.latch.wait(), 1)
        result = await session.run("click save")
        assert result.status == RunStatus.STOPPED
        assert await browser.events() == []


@pytest.mark.speech
@pytest.mark.parametrize("case", ["sequential-speech", "speech"])
async def test_synthetic_speech_through_moonshine_and_chrome(case: str) -> None:
    from benchmarks.session_demo import play
    from tests.integration.test_listener import _cached

    if not _cached():
        pytest.skip("needs macOS and the cached Moonshine model")
    report = await play(case)
    assert report["success"], report


async def test_a_screenshot_always_shows_the_newest_page(providers: Providers) -> None:
    """The stale-target check depends on this, even while the observer is also capturing."""
    session, screen = _session(providers), providers.screen
    await session.page.evaluate(
        "() => { const mark = document.createElement('div'); mark.id = 'mark';"
        " mark.style = 'position:fixed; left:0; top:0; width:40px; height:40px; z-index:9';"
        " document.body.append(mark); }"
    )
    for level in range(0, 250, 10):
        await session.page.evaluate(
            f"document.getElementById('mark').style.background = 'rgb({level}, 0, 0)'"
        )
        frame, _ = await asyncio.gather(screen.capture(), screen.capture())
        assert frame.pixels[(20 * frame.width + 20) * 3] == level


async def test_a_reload_cannot_block_screenshots(providers: Providers) -> None:
    """Chrome sometimes never answers a request that overlaps a reload."""
    page = _session(providers).page
    for delay_ms in range(40):
        capture = asyncio.create_task(providers.screen.capture())
        await asyncio.sleep(delay_ms / 2000)
        await page.reload()
        async with asyncio.timeout(1):
            await asyncio.gather(capture, return_exceptions=True)
            await providers.screen.capture()
