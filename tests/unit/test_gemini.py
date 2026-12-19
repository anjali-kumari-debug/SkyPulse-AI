"""Gemini adapter against a fake transport. No network or key is used."""

import json
from collections.abc import Callable

import httpx2
import pytest
from pydantic import SecretStr, ValidationError

from skypulse.errors import ModelError
from skypulse.inference.prompt import build_request
from skypulse.models import Click, Intent, ModelRequest, Stop
from skypulse.providers.gemini import GeminiModel
from skypulse.providers.mock import MockDesktop, MockScreen

KEY = "not-a-real-key"


@pytest.fixture
async def request_(desktop: MockDesktop) -> ModelRequest:
    frame = await MockScreen(desktop).capture()
    return build_request(frame, Intent(version=1, utterance_id=1, text="click save"))


def _event(text: str, finish: str | None = None) -> str:
    candidate: dict[str, object] = {"content": {"parts": [{"text": text}]}}
    if finish:
        candidate["finishReason"] = finish
    return f"data: {json.dumps({'candidates': [candidate]})}\n\n"


async def _ask(handler: Callable[[httpx2.Request], httpx2.Response], request: ModelRequest) -> str:
    model = GeminiModel(SecretStr(KEY), "test-model", httpx2.MockTransport(handler))
    await model.start()
    try:
        return "".join([chunk async for chunk in model.stream(request)])
    finally:
        await model.close()


async def test_streams_text_and_sends_the_image(request_: ModelRequest) -> None:
    def handler(http: httpx2.Request) -> httpx2.Response:
        assert http.url.path.endswith("/test-model:streamGenerateContent")
        assert http.headers["x-goog-api-key"] == KEY
        assert KEY not in str(http.url)
        parts = json.loads(http.content)["contents"][0]["parts"]
        assert "click save" in parts[0]["text"]
        assert parts[1]["inlineData"]["mimeType"] == "image/jpeg"
        return httpx2.Response(200, text=_event('{"actions":') + _event(" []}", "STOP"))

    assert await _ask(handler, request_) == '{"actions": []}'


@pytest.mark.parametrize(
    ("response", "message"),
    [
        (httpx2.Response(429, text="private"), "rate limit"),
        (httpx2.Response(500, text="private"), "HTTP 500"),
        (httpx2.Response(200, text="data: {broken\n\n"), "unreadable"),
        (httpx2.Response(200, text=_event("{", "MAX_TOKENS")), "MAX_TOKENS"),
        (httpx2.Response(200, text=_event("{")), "did not finish"),
        (httpx2.Response(200, text=""), "did not finish"),
    ],
)
async def test_failures_are_clear_and_private(
    request_: ModelRequest, response: httpx2.Response, message: str
) -> None:
    with pytest.raises(ModelError, match=message) as error:
        await _ask(lambda _: response, request_)
    assert "private" not in str(error.value)


async def test_network_failure(request_: ModelRequest) -> None:
    def handler(_: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("offline")

    with pytest.raises(ModelError, match="Could not reach Gemini"):
        await _ask(handler, request_)


async def test_missing_key_fails_at_start() -> None:
    with pytest.raises(ModelError, match="GEMINI_API_KEY is not set"):
        await GeminiModel(None, "m").start()


def test_decoding_converts_box_order_and_drops_unrelated_fields() -> None:
    model = GeminiModel(None, "m")
    raw = {"kind": "click", "target_label": "Save", "box": [10, 20, 30, 40], "text": ""}
    action = model.decode_action(raw)
    assert isinstance(action, Click)
    assert (action.box.y_min, action.box.x_min, action.box.y_max, action.box.x_max) == (
        10,
        20,
        30,
        40,
    )
    assert model.decode_action({"kind": "stop", "reason": "x" * 300}) == Stop(reason="x" * 200)
    for bad in ({"kind": "click", "target_label": "Save"}, {"kind": "shell"}, "click", None):
        with pytest.raises(ValidationError):
            model.decode_action(bad)


@pytest.mark.parametrize(
    "payload",
    [
        "null",
        '{"candidates":null}',
        '{"candidates":[null]}',
        '{"candidates":[{"content":{"parts":[{"text":42}]},"finishReason":"STOP"}]}',
        '{"candidates":[{"content":{"parts":["private"]}}]}',
    ],
)
async def test_malformed_stream_envelope_fails_privately(
    request_: ModelRequest, payload: str
) -> None:
    with pytest.raises(ModelError, match="unreadable"):
        await _ask(lambda _: httpx2.Response(200, text=f"data: {payload}\n\n"), request_)
