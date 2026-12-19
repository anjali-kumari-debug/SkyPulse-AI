"""Groq vision model over its OpenAI-compatible streaming API.

Calls may be billed, and only approved apps may be captured. Requests are never retried here,
so the caller decides and records it. See docs/M0_RESULTS.md for why the image is padded and
coordinates are in pixels.
"""

import asyncio
import base64
import json
from collections.abc import AsyncIterator
from io import BytesIO
from typing import Any, override

import httpx2
from PIL import Image
from pydantic import SecretStr

from skypulse.errors import ModelError
from skypulse.inference.prompt import JPEG_QUALITY
from skypulse.models import Action, ActionAdapter, ModelRequest, ProviderHealth
from skypulse.providers.base import ModelClient

BASE_URL = "https://api.groq.com/openai/v1/"

# The model returns boxes slightly too high, increasingly so down the page. Padding the image to
# a square leaves only this one scale to correct. It was fitted on 27 answers about one page, so
# a very different layout may need checking.
Y_SCALE = 1.042

# JSON mode has no schema while streaming, so the format is described in words instead.
FORMAT = """

Reply with one JSON object only. First "final_intent": the instruction after applying the user's
corrections. Then "actions": exactly one of these:
{"kind":"click","target_label":"...","bbox_2d":[x1,y1,x2,y2]}
{"kind":"type_text","target_label":"...","bbox_2d":[x1,y1,x2,y2],"text":"text to type"}
{"kind":"press_key","key":"enter|tab|space|backspace|up|down|left|right"}
{"kind":"scroll","direction":"up|down"}
{"kind":"none"}
{"kind":"stop"}

target_label is the visible label of the target. bbox_2d is the target's box in absolute pixels.
The image is SIZE x SIZE, and any black area at the edge is padding.

Examples:
"click open no close" -> {"final_intent":"click close","actions":[{"kind":"click",...}]}
"click the red no the blue one" -> {"final_intent":"click the blue one","actions":[...]}
All steps already done -> {"final_intent":"...","actions":[{"kind":"stop"}]}
"""
_FIELDS = {
    "click": {"target_label", "box"},
    "type_text": {"target_label", "box", "text"},
    "press_key": {"key"},
    "scroll": {"direction"},
    "none": set[str](),
    "stop": set[str](),
}


def _pad(jpeg: bytes) -> tuple[bytes, int, int]:
    """Extend the image to a square. Returns it with its original size."""
    with Image.open(BytesIO(jpeg)) as image:
        width, height = image.size
        square = Image.new("RGB", (max(width, height),) * 2)
        square.paste(image, (0, 0))
    buffer = BytesIO()
    square.save(buffer, "JPEG", quality=JPEG_QUALITY)
    return buffer.getvalue(), width, height


class GroqModel(ModelClient):
    name = "groq"

    def __init__(
        self,
        api_key: SecretStr | None,
        model: str,
        transport: httpx2.AsyncBaseTransport | None = None,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._transport = transport
        self._client: httpx2.AsyncClient | None = None
        # Size of the newest image, to normalize boxes. A window that is resized between two
        # overlapping requests is caught later, because the executor compares window regions.
        self._size = (1, 1)
        self.tokens_in = self.tokens_out = 0

    @override
    async def start(self) -> None:
        """Connect now, so the first instruction does not wait for a TLS handshake."""
        if self._client:
            return
        if self._api_key is None:
            raise ModelError("GROQ_API_KEY is not set")
        client = httpx2.AsyncClient(
            base_url=BASE_URL,
            headers={"Authorization": f"Bearer {self._api_key.get_secret_value()}"},
            # With HTTP/1.1, cancelling a request closes its connection, and the next request
            # pays for a new one. HTTP/2 cancels only that request.
            http2=True,
            timeout=None,  # The caller enforces one deadline for the whole request.
            limits=httpx2.Limits(keepalive_expiry=300),
            transport=self._transport,
        )
        try:
            async with asyncio.timeout(10):
                response = await client.get("models")  # Free: lists models, runs none.
            if response.status_code == 401:
                raise ModelError("Groq rejected GROQ_API_KEY")
            if response.status_code != 200:
                raise ModelError(f"Groq returned HTTP {response.status_code}")
            if self._model not in {m["id"] for m in response.json()["data"]}:
                raise ModelError("The configured Groq model is not available to this account")
        except (httpx2.HTTPError, TimeoutError):
            await client.aclose()
            raise ModelError("Could not reach Groq") from None
        except (ValueError, KeyError, TypeError):
            await client.aclose()
            raise ModelError("Groq sent an unreadable response") from None
        except BaseException:
            await client.aclose()
            raise
        self._client = client

    @override
    async def close(self) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None

    @override
    async def health(self) -> ProviderHealth:
        ready = self._client is not None
        return ProviderHealth(name=self.name, healthy=ready, detail="" if ready else "not started")

    @override
    async def stream(self, request: ModelRequest) -> AsyncIterator[str]:
        if self._client is None:
            raise ModelError("Groq is not started")
        image, width, height = await asyncio.to_thread(_pad, request.image)
        self._size = (width, height)
        url = f"data:image/jpeg;base64,{base64.b64encode(image).decode()}"
        prompt = request.prompt + FORMAT.replace("SIZE", str(max(width, height)))
        body: dict[str, Any] = {
            "model": self._model,
            "stream": True,
            "temperature": 0,
            "max_completion_tokens": 300,
            "reasoning_effort": "none",
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": url}},
                    ],
                }
            ],
        }
        finish: str | None = None
        try:
            async with self._client.stream("POST", "chat/completions", json=body) as response:
                if response.status_code == 429:
                    raise ModelError("Groq rate limit or quota reached")
                if response.status_code != 200:
                    raise ModelError(
                        f"Groq returned HTTP {response.status_code}",
                        retryable=response.status_code >= 498,  # 498 means over capacity.
                    )
                async for line in response.aiter_lines():
                    if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                        continue
                    reason, chunk = self._read_event(line[5:])
                    finish = reason or finish
                    if chunk:
                        yield chunk
        except httpx2.HTTPError as error:
            raise ModelError(
                f"Could not reach Groq ({type(error).__name__})", retryable=True
            ) from None
        except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
            raise ModelError("Groq sent an unreadable response") from None
        if finish != "stop":
            reason = finish if finish in {"length", "content_filter"} else "no known reason"
            raise ModelError(f"Groq did not finish its answer ({reason})")

    def _read_event(self, data: str) -> tuple[str | None, str]:
        event = json.loads(data)
        if event.get("error"):
            raise ModelError("Groq stopped with an error", retryable=True)
        usage = (event.get("x_groq") or {}).get("usage") or {}
        self.tokens_in += int(usage.get("prompt_tokens", 0))
        self.tokens_out += int(usage.get("completion_tokens", 0))
        if not event.get("choices"):
            return None, ""
        choice = event["choices"][0]
        chunk = choice["delta"].get("content") or ""
        if not isinstance(chunk, str):
            raise ValueError
        return choice.get("finish_reason"), chunk

    @override
    def decode_action(self, raw: object) -> Action:
        """Convert pixel boxes, and drop fields that do not belong to the action."""
        if isinstance(raw, dict) and isinstance(raw.get("kind"), str) and raw["kind"] in _FIELDS:
            pixels = raw.get("bbox_2d")
            if (
                isinstance(pixels, list)
                and len(pixels) == 4
                and all(type(p) in (int, float) and abs(p) < 1e5 for p in pixels)
            ):
                width, height = self._size
                x1, y1, x2, y2 = pixels
                raw = raw | {
                    "box": {
                        "x_min": round(x1 * 1000 / width),
                        "y_min": round(y1 * Y_SCALE * 1000 / height),
                        "x_max": round(x2 * 1000 / width),
                        "y_max": round(y2 * Y_SCALE * 1000 / height),
                    }
                }
            fields = {"kind"} | _FIELDS[str(raw["kind"])]
            raw = {k: v for k, v in raw.items() if k in fields}
        return ActionAdapter.validate_python(raw)
