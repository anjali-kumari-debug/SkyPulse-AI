"""A single, loopback-only dashboard session shared by all connected tabs."""

import asyncio
import json
from dataclasses import replace
from typing import Literal
from urllib.parse import urlsplit

from fastapi import WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from skypulse.agents.sequential import SequentialAgent
from skypulse.config import Settings
from skypulse.errors import EmergencyStopError
from skypulse.models import Model, Transcript
from skypulse.providers.mock import MockSpeech
from skypulse.providers.registry import Providers, create_providers
from skypulse.session import AgentSession, agent_session
from skypulse.state import StopLatch
from skypulse.telemetry import Telemetry, benchmarks, encode_preview


class Command(Model):
    command: Literal["start", "pause", "stop", "resume"]
    mode: Literal["sequential", "concurrent"] | None = None


# Mock audio chunks arrive every 32 ms. Send actual interim and final updates
# through VoiceListener, including a correction and a sensitive command.
DISCONNECT_GRACE_S = 5.0
DEMO = (
    ("Search for Mira", "Search for Mira"),
    ("Delete the record", "Delete the record"),
    ("Click save", "Click save, actually click cancel"),
    ("Enter Asha as the name and save", "Enter Asha as the name and save"),
)


def demo_speech(start: int) -> MockSpeech:
    script = []
    for i, (partial, final) in enumerate(DEMO[start:], start=start):
        chunk = 8 + 100 * (i - start)
        for offset, text, done in [(0, partial, False), (24, final, True)]:
            script.append(
                (chunk + offset, Transcript(utterance_id=i + 1, text=text, is_final=done))
            )
    return MockSpeech(script=script)


class Dashboard:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.mode = settings.mode
        self.status = "idle"
        self.error: str | None = None
        self.stats = Telemetry()
        self.live: dict[str, object] = {}
        self.preview: str | None = None
        self.task: asyncio.Task[None] | None = None
        self._stop = StopLatch()
        self._clients = 0
        self._orphan: asyncio.TimerHandle | None = None
        self._next = 0
        self._revision = 0

    def command(self, cmd: Command) -> None:
        if cmd.command == "stop":
            self.stop()
            return
        if cmd.command == "pause" and self.status == "running":
            self.status = "pausing"
            self._clear()
            self._stop.trigger("Paused")
            return
        if self.task is not None:
            raise ValueError
        if cmd.command == "start" and self.status in {"idle", "stopped", "error"}:
            self.mode = cmd.mode or self.settings.mode
            self.stats = Telemetry()
            self._next = 0
        elif cmd.command == "resume" and self.status == "paused":
            self.stats.log("resuming")
        else:
            raise ValueError
        self.error = None
        self._stop = StopLatch()
        self.status = "starting"
        self.task = asyncio.create_task(self._run(), name="dashboard-session")

    def _clear(self) -> None:
        self.live = {}
        self.preview = None
        self._revision += 1

    def stop(self) -> None:
        self._clear()
        self._stop.trigger("Dashboard stop")
        if self.task:
            self.status = "stopping"
        elif self.status == "paused":
            self.status = "stopped"
            self.stats.log("stopped")

    async def close(self) -> None:
        if self._orphan:
            self._orphan.cancel()
        self.stop()
        if self.task:
            await self.task

    def _providers(self, settings: Settings) -> Providers:
        providers = create_providers(settings, latch=self._stop)
        if settings.speech_provider == "mock" and settings.audio_provider == "mock":
            providers = replace(providers, speech=demo_speech(self._next))
        elif (settings.speech_provider, settings.audio_provider) != ("moonshine", "microphone"):
            raise ValueError
        return providers

    async def _run(self) -> None:
        target = self.settings.dashboard_target
        settings = self.settings.model_copy(
            update={
                "mode": self.mode,
                "screen_provider": target,
                "desktop_provider": target,
                "browser_headless": True,
            }
        )
        try:
            providers = self._providers(settings)
            async with agent_session(
                settings, live=True, voice=True, providers=providers
            ) as session:
                await self._monitor(session)
            # Include final cancellation and dispatch outcomes after cleanup.
            self.stats.sample(session)
        except EmergencyStopError:
            pass
        except Exception:
            self.error = "Session failed. Check Chrome, model credentials and audio settings."
        finally:
            self._clear()
            self.status = (
                "error" if self.error else "paused" if self.status == "pausing" else "stopped"
            )
            self.stats.finish(self.status)
            self.task = None

    async def _monitor(self, session: AgentSession) -> None:
        """Sample live sources without adding screen grabs or delaying control commands."""
        listener = session.listener
        assert listener
        if isinstance(session.agent, SequentialAgent):
            session.agent.preview_enabled = True
        self.status = "running"
        self.stats.log("session_started", self.mode)
        previous = None
        try:
            while not self._stop.is_set:
                frame = self.stats.sample(session)
                intent = listener.store.current
                if intent:
                    self._next = max(self._next, intent.utterance_id)
                self.live = {
                    "mic": listener.status,
                    "demoProgress": [self._next, len(DEMO)]
                    if self.settings.speech_provider == "mock"
                    else None,
                    "transcript": listener.heard,
                    "intent": intent.model_dump(include={"version", "text", "status"})
                    if intent
                    else None,
                }
                if frame and frame is not previous and frame.app_id in self.settings.approved_apps:
                    jpeg = await asyncio.to_thread(encode_preview, frame)
                    if self._stop.is_set:
                        break
                    self.preview = jpeg
                    self._revision += 1
                    previous = frame
                if previous:
                    self.live["frame"] = {
                        "id": previous.frame_id,
                        "width": previous.width,
                        "height": previous.height,
                    }
                try:
                    async with asyncio.timeout(0.12):
                        fault = await session.wait()
                except TimeoutError:
                    continue
                if fault:
                    raise RuntimeError
                break
        finally:
            self._clear()

    async def _send(self, ws: WebSocket, notifications: asyncio.Queue[str]) -> None:
        report = await asyncio.to_thread(benchmarks)
        await ws.send_json({"type": "benchmarks", **report})
        revision = -1
        while True:
            packet = {
                "type": "state",
                "mode": self.mode,
                "status": self.status,
                "error": self.error,
                "target": self.settings.dashboard_target,
                "model": self.settings.model_provider,
                "speech": self.settings.speech_provider,
                **self.stats.snapshot(),
                **self.live,
            }
            if revision != self._revision:
                revision = self._revision
                packet["preview"] = self.preview
            await ws.send_json(packet)
            try:
                async with asyncio.timeout(0.15 if self.task else 0.45):
                    message = await notifications.get()
            except TimeoutError:
                continue
            if message:
                await ws.send_json({"type": "error", "message": message})

    async def _receive(self, ws: WebSocket, notifications: asyncio.Queue[str]) -> None:
        while True:
            message = await ws.receive()
            if message["type"] == "websocket.disconnect":
                return
            raw = message.get("text")
            try:
                if not isinstance(raw, str) or len(raw) > 256:
                    raise ValueError
                self.command(Command.model_validate(json.loads(raw)))
                if notifications.empty():
                    notifications.put_nowait("")  # Wake the sender for immediate control feedback.
            except (ValidationError, ValueError):
                if notifications.empty():
                    notifications.put_nowait("Command unavailable in the current session state.")

    async def connect(self, websocket: WebSocket) -> None:
        # Avoid cross-origin access to local screenshots or controls, including DNS rebinding.
        origin = websocket.headers.get("origin")
        host = websocket.headers.get("host", "")
        try:
            local = urlsplit("//" + host).hostname in {"localhost", "127.0.0.1", "::1"}
        except ValueError:
            local = False
        if not local or origin not in (f"http://{host}", f"https://{host}"):
            await websocket.close(code=1008)
            return
        await websocket.accept()
        self._clients += 1
        if self._orphan:
            self._orphan.cancel()
        notifications: asyncio.Queue[str] = asyncio.Queue(maxsize=1)
        try:
            async with asyncio.TaskGroup() as group:
                sender = group.create_task(self._send(websocket, notifications))
                receiver = group.create_task(self._receive(websocket, notifications))
                await asyncio.wait({sender, receiver}, return_when=asyncio.FIRST_COMPLETED)
                sender.cancel()
                receiver.cancel()
        except* (WebSocketDisconnect, OSError):
            pass
        finally:
            self._clients -= 1
            if not self._clients:
                self._orphan = asyncio.get_running_loop().call_later(DISCONNECT_GRACE_S, self.stop)
