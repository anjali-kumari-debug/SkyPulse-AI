import json
import subprocess
import sys
from collections.abc import AsyncIterator

from fastapi.testclient import TestClient

from skypulse import __version__
from skypulse.app import create_app
from skypulse.config import Settings
from skypulse.inference.prompt import build_request
from skypulse.models import ActionAdapter, AudioChunk, Intent, IntentStatus
from skypulse.providers.mock import MockDesktop
from skypulse.providers.registry import create_providers


def test_health_is_ok_when_running(settings: Settings) -> None:
    with TestClient(create_app(settings)) as client:
        response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert (body["status"], body["version"], body["mode"]) == ("ok", __version__, "sequential")
    assert set(body["providers"]) == {"screen", "speech", "model", "desktop"}


def test_health_is_503_when_a_provider_is_down(settings: Settings) -> None:
    # Without the context manager the lifespan never runs, so no provider is started.
    response = TestClient(create_app(settings)).get("/health")
    assert response.status_code == 503
    assert response.json()["status"] == "degraded"


async def test_mock_providers_work_together(settings: Settings) -> None:
    """Speech to desktop by hand, without an agent."""
    desktop = MockDesktop()
    providers = create_providers(settings, desktop)

    async def audio() -> AsyncIterator[AudioChunk]:
        for _ in range(4):
            yield AudioChunk(samples=bytes(320))

    transcripts = [t async for t in providers.speech.transcribe(audio())]
    intent = Intent(
        version=1, utterance_id=1, text=transcripts[-1].text, status=IntentStatus.COMMITTED
    )
    frame = await providers.screen.capture()
    document = "".join(
        [chunk async for chunk in providers.model.stream(build_request(frame, intent))]
    )
    for raw in json.loads(document)["actions"]:
        await providers.desktop.execute(ActionAdapter.validate_python(raw), frame.region)
    assert [(e.kind, e.target) for e in desktop.events] == [("click", "Search")]


def test_default_app_loads_no_device_or_model_libraries() -> None:
    banned = ["mss", "pyautogui", "pynput", "sounddevice", "Quartz", "playwright"]
    code = f"import sys, skypulse.__main__; print([m for m in {banned} if m in sys.modules])"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"
