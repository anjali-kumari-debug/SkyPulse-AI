"""WebSocket protocol checks plus the production React client against a real Uvicorn server."""

import asyncio
import json
import socket
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
import uvicorn
from fastapi import WebSocketDisconnect
from fastapi.testclient import TestClient
from playwright.async_api import async_playwright, expect
from starlette.testclient import WebSocketTestSession

from skypulse.app import create_app
from skypulse.config import Settings
from skypulse.dashboard import Command, Dashboard
from skypulse.telemetry import ROOT, Telemetry, benchmarks
from skypulse.trace import Event, EventRecord

HEADERS = {"host": "127.0.0.1:8765", "origin": "http://127.0.0.1:8765"}


def wait_state(ws: WebSocketTestSession, status: str) -> dict[str, Any]:
    for _ in range(30):
        packet: dict[str, Any] = ws.receive_json()
        if packet.get("status") == status:
            return packet
    pytest.fail(f"Did not reach {status}")


def test_local_origin_and_validation() -> None:
    with TestClient(create_app(Settings(dashboard_target="mock"))) as client:
        for headers in (
            {"host": "127.0.0.1"},
            {**HEADERS, "origin": "https://other.example"},
            {"host": "other.example", "origin": "http://other.example"},
        ):
            with (
                pytest.raises(WebSocketDisconnect),
                client.websocket_connect("/ws", headers=headers),
            ):
                pytest.fail("invalid origin accepted")
        with client.websocket_connect("/ws", headers=HEADERS) as ws:
            report = ws.receive_json()
            assert report["type"] == "benchmarks"
            assert all("message" not in row and "steps" not in row for row in report["rows"])
            assert wait_state(ws, "idle")["preview"] is None
            ws.send_json({"command": "start", "mode": "unknown", "private": "secret"})
            error = ws.receive_json()
            assert error["type"] == "error" and "secret" not in str(error)
            wait_state(ws, "idle")
            ws.send_text("invalid")
            assert ws.receive_json()["type"] == "error"


@pytest.mark.parametrize("mode", ["concurrent", "sequential"])
def test_reconnect_restores_snapshot_without_restarting(mode: str) -> None:
    with TestClient(create_app(Settings(dashboard_target="mock"))) as client:
        with client.websocket_connect("/ws", headers=HEADERS) as ws:
            ws.send_json({"command": "start", "mode": mode})
            for _ in range(25):
                active = wait_state(ws, "running")
                if active["actions"] and active["actions"][0]["status"] == "executed":
                    break
            assert active["intent"]["version"] == 1
            assert active["transcript"] == "Search for Mira"
            assert active["requests"] >= 1
            assert sum(active["stages"].values()) == active["actions"][0]["latency"]
        with client.websocket_connect("/ws", headers=HEADERS) as ws:
            restored = wait_state(ws, "running")
            assert restored["preview"].startswith("data:image/jpeg")
            assert restored["mode"] == mode
            assert active["actions"][0]["id"] in [row["id"] for row in restored["actions"]]
            ws.send_json({"command": "pause"})
            paused = wait_state(ws, "paused")
            assert not paused.get("preview")
            assert "transcript" not in paused and "intent" not in paused
            assert "Mira" not in json.dumps(paused)
            ws.send_json({"command": "resume"})
            assert wait_state(ws, "running")["requests"] >= active["requests"]
            ws.send_json({"command": "stop"})
            stopped = wait_state(ws, "stopped")
            assert "transcript" not in stopped and not stopped.get("preview")
            assert all(a["status"] != "pending" for a in stopped["actions"])


def test_stops_after_last_tab_disconnects(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("skypulse.dashboard.DISCONNECT_GRACE_S", 0.05)
    with TestClient(create_app(Settings(dashboard_target="mock"))) as client:
        with client.websocket_connect("/ws", headers=HEADERS) as first:
            first.send_json({"command": "start", "mode": "concurrent"})
            wait_state(first, "running")
            with client.websocket_connect("/ws", headers=HEADERS) as second:
                wait_state(second, "running")
            assert wait_state(first, "running")["status"] == "running"
        assert client.portal is not None
        client.portal.call(asyncio.sleep, 0.2)
        with client.websocket_connect("/ws", headers=HEADERS) as third:
            stopped = wait_state(third, "stopped")
            assert not stopped.get("preview") and not stopped.get("transcript")


async def test_stop_during_startup_and_provider_failure() -> None:
    dashboard = Dashboard(Settings(dashboard_target="mock", audio_provider="microphone"))
    dashboard.command(Command(command="start"))
    assert dashboard.task
    await dashboard.task
    assert dashboard.status == "error" and dashboard.error
    assert not dashboard.live and not dashboard.preview
    dashboard = Dashboard(Settings(dashboard_target="mock"))
    dashboard.command(Command(command="start"))
    await dashboard.close()
    assert dashboard.task is None and dashboard.status == "stopped"


def test_record_projection_tracks_each_request_and_interruption() -> None:
    t = Telemetry()
    for number, event in enumerate(
        [
            Event.REQUEST_STARTED,
            Event.FIRST_COMMAND,
            Event.ACTION_QUEUED,
            Event.ACTION_STARTED,
            Event.ACTION_INTERRUPTED,
        ]
    ):
        t.consume(
            EventRecord(t.started + number * 1000000, event, 1, request_id="one", kind="click")
        )
        if event is Event.ACTION_QUEUED:
            assert t.actions[0].status == "pending"
    assert t.actions[0].status == "unknown" and t.actions[0].latency is None
    t.consume(
        EventRecord(t.started + 5000000, Event.ACTION_REJECTED, 2, request_id="two", detail="stale")
    )
    assert t.actions[0].reason == "stale" and t.actions[0].status == "rejected"
    assert not t.stages


def test_benchmark_missing_and_corrupt(tmp_path: Path) -> None:
    assert benchmarks(tmp_path) == {"rows": []}
    path = tmp_path / "paired_groq.jsonl"
    path.write_text("bad row")
    assert benchmarks(tmp_path)["error"]
    trial = {"case": "click", "mode": "concurrent", "acted_correctly": True, "completed": True}
    path.write_text(json.dumps({**trial, "speech_to_action_ms": float("nan"), "calls": 1}))
    assert benchmarks(tmp_path)["error"]


def test_benchmarks_page_agrees_with_the_published_report() -> None:
    """The moving button and the late correction are where the two modes differ most."""
    rows: Any = benchmarks()["rows"]
    simulated = [r for r in rows if r["model"] == "simulated"]

    def passed(task: str, mode: str) -> tuple[int, int]:
        group = [r["success"] for r in simulated if task in r["task"] and r["mode"] == mode]
        return sum(group), len(group)

    assert passed("", "sequential") == (70, 80) and passed("", "concurrent") == (71, 80)
    assert passed("moves", "sequential") == (0, 10) and passed("moves", "concurrent") == (10, 10)
    assert passed("0.9 s", "concurrent") == (1, 10)
    assert all((r["first_action_ms"] is not None) == r["success"] for r in rows)
    assert sum(r["model"] == "groq" for r in rows) == 18


@pytest.fixture
async def server_url() -> AsyncIterator[str]:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        config = uvicorn.Config(
            create_app(Settings()), log_config=None, log_level="error", ws="websockets-sansio"
        )
        server = uvicorn.Server(config)
        task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            async with asyncio.timeout(10):
                while not server.started:
                    if task.done():
                        task.result()
                        pytest.fail("Uvicorn failed to start")
                    await asyncio.sleep(0.01)
            yield f"http://127.0.0.1:{sock.getsockname()[1]}"
        finally:
            server.should_exit = True
            await task


@pytest.mark.browser
@pytest.mark.skipif(
    not (ROOT / "dashboard/dist/index.html").exists(), reason="Build dashboard first"
)
@pytest.mark.skipif(not Path("/Applications/Google Chrome.app").exists(), reason="Chrome missing")
async def test_react_monitor_and_real_websocket_reconnect(server_url: str) -> None:
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(channel="chrome", headless=True)
        page = await browser.new_page()
        page.set_default_timeout(10000)
        errors: list[str] = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        # Close a real network connection and let the production hook restore it.
        await page.add_init_script("""window.connections = [];
        window.WebSocket = class extends WebSocket {
          constructor(...args) { super(...args); window.connections.push(this); }
        }""")
        try:
            await page.goto(server_url)
            await expect(page.get_by_text("Connected", exact=True)).to_be_visible()
            await page.get_by_role("button", name="Concurrent", exact=True).click()
            await page.get_by_role("button", name="Start", exact=True).click()
            await expect(page.locator(".screen img")).to_be_visible(timeout=15000)
            await expect(page.locator(".action .executed").first).to_be_visible()
            action_id = await page.locator(".action").first.get_attribute("title")
            await page.evaluate("connections[0].close()")
            await expect(page.locator(".link.Disconnected")).to_be_visible()
            await expect(page.get_by_role("button", name="Start", exact=True)).to_be_disabled()
            assert not await page.locator(".screen img").count()
            await page.wait_for_function("connections.length > 1")
            await expect(page.get_by_text("Connected", exact=True)).to_be_visible()
            await expect(page.locator(".screen img")).to_be_visible()
            await expect(page.locator(f'.action[title="{action_id}"]')).to_be_visible()
            await expect(page.locator(".actions")).to_contain_text(
                "Confirmation declined", timeout=10000
            )
            await page.get_by_label("Filter actions").select_option("Rejected")
            await expect(page.locator(".action")).to_have_count(1)
            await page.get_by_role("button", name="Pause", exact=True).click()
            await expect(page.get_by_role("button", name="Resume", exact=True)).to_be_enabled()
            await expect(page.locator(".screen img")).to_have_count(0)
            await page.get_by_role("button", name="Resume", exact=True).click()
            await expect(page.locator(".screen img")).to_be_visible(timeout=15000)
            await page.get_by_role("button", name="Emergency stop").click()
            await expect(page.locator(".heading .badge")).to_have_text("Stopped", timeout=10000)
            await page.get_by_label("Filter actions").select_option("All")
            await page.get_by_role("button", name="Sequential", exact=True).click()
            await page.get_by_role("button", name="Start", exact=True).click()
            await expect(page.locator(".screen img")).to_be_visible(timeout=15000)
            await expect(page.locator(".action .executed").first).to_be_visible()
            await expect(page.locator(".voice")).to_contain_text("Search for Mira")
            await expect(page.locator(".preview")).to_contain_text("On demand")
            await page.get_by_role("button", name="Emergency stop").click()
            await expect(page.locator(".heading .badge")).to_have_text("Stopped", timeout=10000)
            await page.get_by_role("button", name="Benchmarks", exact=True).click()
            await expect(page.locator(".chart")).to_have_count(3)
            await expect(page.locator(".reportInfo")).to_contain_text("160 recorded trials")
            await page.get_by_label("Results").select_option("groq")
            await expect(page.locator(".reportInfo")).to_contain_text("18 recorded trials")
            await page.set_viewport_size({"width": 390, "height": 844})
            assert await page.evaluate("document.body.scrollWidth <= innerWidth")
            assert await page.evaluate("localStorage.length + sessionStorage.length") == 0
            assert errors == []
        finally:
            await browser.close()
