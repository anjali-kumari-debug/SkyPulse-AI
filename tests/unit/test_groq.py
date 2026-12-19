"""Groq adapter against a fake transport. No network or key is used."""

import base64
import json
from collections.abc import Callable
from io import BytesIO

import httpx2
import pytest
from PIL import Image
from pydantic import SecretStr, ValidationError

from skypulse.errors import InvalidResponseError, ModelError
from skypulse.inference.parser import parse_response
from skypulse.inference.prompt import build_request
from skypulse.models import Click, Intent, ModelRequest, Stop
from skypulse.providers.groq import GroqModel
from skypulse.providers.mock import MockDesktop, MockScreen

KEY = "not-a-real-key"
MODELS = httpx2.Response(200, json={"data": [{"id": "test/model"}]})
type Handler = Callable[[httpx2.Request], httpx2.Response]


@pytest.fixture
async def request_(desktop: MockDesktop) -> ModelRequest:
    frame = await MockScreen(desktop).capture()
    return build_request(frame, Intent(version=1, utterance_id=1, text="click save"))


def _event(text: str, finish: str | None = None, **extra: object) -> str:
    choice = {"delta": {"content": text}, "finish_reason": finish}
    return f"data: {json.dumps({'choices': [choice], **extra})}\n\n"


async def _start(handler: Handler, models: httpx2.Response = MODELS) -> GroqModel:
    def route(http: httpx2.Request) -> httpx2.Response:
        assert http.headers["Authorization"] == f"Bearer {KEY}"
        return models if http.url.path.endswith("/models") else handler(http)

    model = GroqModel(SecretStr(KEY), "test/model", httpx2.MockTransport(route))
    await model.start()
    return model


async def _ask(handler: Handler, request: ModelRequest) -> str:
    model = await _start(handler)
    try:
        return "".join([chunk async for chunk in model.stream(request)])
    finally:
        await model.close()


async def test_streams_text_sends_a_square_image_and_counts_tokens(
    request_: ModelRequest,
) -> None:
    def handler(http: httpx2.Request) -> httpx2.Response:
        content = json.loads(http.content)["messages"][0]["content"]
        assert content[0]["text"].startswith(request_.prompt)
        assert "The image is 400 x 400" in content[0]["text"]
        data = base64.b64decode(content[1]["image_url"]["url"].split(",")[1])
        with Image.open(BytesIO(data)) as image:
            assert image.size == (400, 400)
            assert image.getpixel((200, 390)) == (0, 0, 0)
        usage = {"prompt_tokens": 7, "completion_tokens": 3}
        body = _event('{"actions":') + _event(" []}", "stop", x_groq={"usage": usage})
        return httpx2.Response(200, text=body + "data: [DONE]\n\n")

    model = await _start(handler)
    assert "".join([c async for c in model.stream(request_)]) == '{"actions": []}'
    assert (model.tokens_in, model.tokens_out) == (7, 3)
    await model.close()


@pytest.mark.parametrize(
    ("response", "message", "retryable"),
    [
        (httpx2.Response(429, text="private"), "rate limit", False),
        (httpx2.Response(400, text="private"), "HTTP 400", False),
        (httpx2.Response(503, text="private"), "HTTP 503", True),
        (httpx2.Response(200, text="data: {broken\n\n"), "unreadable", False),
        (httpx2.Response(200, text="data: []\n\n"), "unreadable", False),
        (httpx2.Response(200, text='data: {"choices":[{"delta":null}]}\n\n'), "unreadable", False),
        (httpx2.Response(200, text='data: {"error":{"message":"private"}}\n\n'), "error", True),
        (httpx2.Response(200, text=_event("{", "length")), "length", False),
        (httpx2.Response(200, text=_event("{", "private")), "no known reason", False),
        (httpx2.Response(200, text=_event("{")), "did not finish", False),
    ],
)
async def test_failures_are_clear_and_private(
    request_: ModelRequest, response: httpx2.Response, message: str, retryable: bool
) -> None:
    with pytest.raises(ModelError, match=message) as error:
        await _ask(lambda _: response, request_)
    assert "private" not in str(error.value)
    assert error.value.retryable is retryable


async def test_network_failure_is_retryable(request_: ModelRequest) -> None:
    def handler(_: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("offline")

    with pytest.raises(ModelError, match="Could not reach Groq") as error:
        await _ask(handler, request_)
    assert error.value.retryable


@pytest.mark.parametrize(
    ("models", "message"),
    [
        (httpx2.Response(401), "rejected GROQ_API_KEY"),
        (httpx2.Response(500), "HTTP 500"),
        (httpx2.Response(200, json={"data": []}), "not available"),
        (httpx2.Response(200, text="?"), "unreadable"),
    ],
)
async def test_problems_are_found_at_start(models: httpx2.Response, message: str) -> None:
    with pytest.raises(ModelError, match=message):
        await _start(lambda _: httpx2.Response(500), models)


async def test_missing_key_fails_at_start() -> None:
    with pytest.raises(ModelError, match="GROQ_API_KEY is not set"):
        await GroqModel(None, "m").start()


async def test_pixel_boxes_are_normalized_and_extra_fields_dropped(
    request_: ModelRequest,
) -> None:
    """Width and height differ, so using one for both axes would fail here."""
    answer = (
        '{"final_intent": "click save", "actions": [{"kind": "click", "target_label": "Save", '
        '"bbox_2d": [60, 195, 120, 214], "text": null}]}'
    )
    model = await _start(lambda _: httpx2.Response(200, text=_event(answer, "stop")))
    document = "".join([c async for c in model.stream(request_)])
    action = parse_response(document, model.decode_action)
    assert isinstance(action, Click)
    assert (action.box.x_min, action.box.x_max) == (150, 300)
    assert (action.box.y_min, action.box.y_max) == (782, 858)  # 260 px high
    assert model.decode_action({"kind": "stop", "reason": "x"}) == Stop()
    await model.close()


@pytest.mark.parametrize(
    "box", [None, [1, 2, 3], [5, 5, 1, 1], [0, 0, 5000, 5000], ["1", 2, 3, 4], [True, 1, 2, 3]]
)
def test_bad_boxes_are_rejected(box: object) -> None:
    raw = {"kind": "click", "target_label": "Save", "bbox_2d": box}
    with pytest.raises(ValidationError):
        GroqModel(None, "m").decode_action(raw)
    with pytest.raises(InvalidResponseError):
        parse_response(json.dumps({"actions": [raw]}), GroqModel(None, "m").decode_action)
