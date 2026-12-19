"""Turns a complete model response into one validated action. Never guesses or repairs."""

import json
from collections.abc import Callable

from pydantic import ValidationError

from skypulse.errors import InvalidResponseError
from skypulse.models import Action

MAX_RESPONSE_CHARS = 20_000


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return fields


def _invalid_constant(value: str) -> None:
    raise ValueError("Non-finite JSON number")


def parse_response(document: str, decode: Callable[[object], Action]) -> Action:
    try:
        body = json.loads(
            document, object_pairs_hook=_unique_fields, parse_constant=_invalid_constant
        )
    except (ValueError, RecursionError):
        raise InvalidResponseError("The model did not return valid JSON") from None
    actions = body.get("actions") if isinstance(body, dict) else None
    if not isinstance(actions, list) or len(actions) != 1:
        raise InvalidResponseError("The model did not return exactly one action")
    try:
        return decode(actions[0])
    except ValidationError as error:
        # Field names and reasons only: the rejected values may hold private text.
        problems = "; ".join(
            "unexpected field"
            if e["type"] == "extra_forbidden"
            else f"{'.'.join(map(str, e['loc'])) or 'action'}: {e['type']}"
            for e in error.errors()
        )
        raise InvalidResponseError(f"The model returned an invalid action ({problems})") from None
