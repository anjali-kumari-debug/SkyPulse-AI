"""Gemini vision model over its streaming REST API.

Free-tier content may be read by human reviewers, so only approved apps may be captured.
Requests are never retried here: a hidden retry would distort the benchmark. Errors say whether
a retry makes sense, and the caller decides and records it.
"""

import base64
import json
from collections.abc import AsyncIterator
from typing import Any, override

import httpx2
from pydantic import SecretStr

from skypulse.errors import ModelError
from skypulse.models import Action, ActionAdapter, Key, ModelRequest, ProviderHealth
from skypulse.providers.base import ModelClient

BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models/"

# Flat, because a nested union is harder for models to follow. ActionAdapter does the real checks.
_ACTION: dict[str, Any] = {
    "type": "object",
    "required": ["kind"],
    "properties": {
        "kind": {
            "type": "string",
            "enum": ["click", "type_text", "press_key", "scroll", "none", "stop"],
        },
        "target_label": {
            "type": "string",
            "description": "Visible label. Required for click and type_text.",
        },
        "box": {
            "type": "array",
            "items": {"type": "integer"},
            "minItems": 4,
            "maxItems": 4,
            "description": "Target as [ymin, xmin, ymax, xmax], normalized to 0-1000. "
            "Required for click and type_text.",
        },
        "text": {"type": "string", "description": "Text to type. Required for type_text."},
        "key": {"type": "string", "enum": [k.value for k in Key]},
        "direction": {"type": "string", "enum": ["up", "down"]},
        "reason": {"type": "string", "description": "Short reason for none or stop."},
    },
}
SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["actions"],
    "properties": {"actions": {"type": "array", "minItems": 1, "maxItems": 1, "items": _ACTION}},
}
_FIELDS = {
    "click": {"target_label", "box"},
    "type_text": {"target_label", "box", "text"},
    "press_key": {"key"},
    "scroll": {"direction"},
    "none": {"reason"},
    "stop": {"reason"},
}


def _read_event(data: str) -> tuple[str | None, list[str]]:
    """Validate the whole selected candidate before exposing any command bytes."""
    event = json.loads(data)
    if not isinstance(event, dict) or not isinstance(event.get("candidates", []), list):
        raise ValueError
    if not event.get("candidates"):
        return None, []
    candidate = event["candidates"][0]
    if not isinstance(candidate, dict):
        raise ValueError
    finish = candidate.get("finishReason")
    if finish is not None and not isinstance(finish, str):
        raise ValueError
    content = candidate.get("content", {})
    if not isinstance(content, dict) or not isinstance(content.get("parts", []), list):
        raise ValueError
    chunks: list[str] = []
    for part in content.get("parts", []):
        if not isinstance(part, dict) or not isinstance(part.get("text", ""), str):
            raise ValueError
        if part.get("text") and not part.get("thought"):
            chunks.append(part["text"])
    return finish, chunks


class GeminiModel(ModelClient):
    name = "gemini"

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

    @override
    async def start(self) -> None:
        if self._api_key is None:
            raise ModelError("GEMINI_API_KEY is not set")
        self._client = httpx2.AsyncClient(
            headers={"x-goog-api-key": self._api_key.get_secret_value()},
            timeout=None,  # The caller enforces one deadline for the whole request.
            transport=self._transport,
        )

    @override
    async def close(self) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None

    @override
    async def health(self) -> ProviderHealth:
        """Reports local readiness only. A real check would use quota."""
        ready = self._client is not None
        return ProviderHealth(name=self.name, healthy=ready, detail="" if ready else "not started")

    @override
    async def stream(self, request: ModelRequest) -> AsyncIterator[str]:
        if self._client is None:
            raise ModelError("Gemini is not started")
        image = base64.b64encode(request.image).decode()
        body = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": request.prompt},
                        {"inlineData": {"mimeType": request.image_type, "data": image}},
                    ],
                }
            ],
            "generationConfig": {
                "responseMimeType": "application/json",
                "responseJsonSchema": SCHEMA,
                "maxOutputTokens": 800,
                "thinkingConfig": {"thinkingLevel": "minimal"},
            },
        }
        url = f"{BASE_URL}{self._model}:streamGenerateContent"
        finish: str | None = None
        try:
            async with self._client.stream(
                "POST", url, params={"alt": "sse"}, json=body
            ) as response:
                if response.status_code == 429:
                    raise ModelError("Gemini rate limit or daily quota reached")
                if response.status_code != 200:
                    raise ModelError(
                        f"Gemini returned HTTP {response.status_code}",
                        retryable=response.status_code >= 500,
                    )
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    reason, chunks = _read_event(line[5:])
                    finish = reason or finish
                    for chunk in chunks:
                        yield chunk
        except httpx2.HTTPError as error:
            raise ModelError(
                f"Could not reach Gemini ({type(error).__name__})", retryable=True
            ) from None
        except (ValueError, RecursionError):
            raise ModelError("Gemini sent an unreadable response") from None
        if finish and finish not in (
            "STOP",
            "MAX_TOKENS",
            "SAFETY",
            "RECITATION",
            "BLOCKLIST",
            "PROHIBITED_CONTENT",
            "SPII",
            "OTHER",
        ):
            # Remote metadata may contain arbitrary text. Never echo it to the CLI.
            finish = "unrecognized finish reason"
        if finish != "STOP":
            raise ModelError(f"Gemini did not finish its answer ({finish or 'no reason given'})")

    @override
    def decode_action(self, raw: object) -> Action:
        """Convert Gemini's box order, and drop fields that do not belong to the action."""
        if isinstance(raw, dict) and isinstance(raw.get("kind"), str) and raw["kind"] in _FIELDS:
            raw = {k: v for k, v in raw.items() if k == "kind" or k in _FIELDS[raw["kind"]]}
            if isinstance(raw.get("reason"), str):
                raw["reason"] = raw["reason"][:200]
            box = raw.get("box")
            if isinstance(box, list) and len(box) == 4:
                raw["box"] = dict(zip(("y_min", "x_min", "y_max", "x_max"), box, strict=True))
        return ActionAdapter.validate_python(raw)
