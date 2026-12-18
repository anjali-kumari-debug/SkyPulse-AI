"""Recognize a complete single-command JSON document before the transport closes."""

from collections.abc import Callable

from skypulse.errors import InvalidResponseError
from skypulse.inference.parser import MAX_RESPONSE_CHARS, parse_response
from skypulse.models import Action

_OPEN = {"{": "}", "[": "]"}


class StreamParser:
    """Track nesting across chunks, then validate the actual bytes received.

    An inner object alone cannot establish the baseline's exactly-one-action rule.
    Wait for the enclosing list and object too, without waiting for the provider's
    end-of-stream notification. Never supply closing brackets on the model's behalf.
    """

    def __init__(self, decode: Callable[[object], Action]) -> None:
        self._decode = decode
        self._chunks: list[str] = []
        self._size = 0
        self._closers: list[str] = []
        self._in_string = False
        self._escaped = False
        self.action: Action | None = None

    def feed(self, chunk: str) -> Action | None:
        self._size += len(chunk)
        if self._size > MAX_RESPONSE_CHARS:
            raise InvalidResponseError("The model response was too long")
        if not chunk:
            return None
        if self.action is not None:
            if chunk.strip(" \t\r\n"):
                raise InvalidResponseError("Unexpected data after the model response")
            return None

        self._chunks.append(chunk)
        for character in chunk:
            if self._in_string:
                if self._escaped:
                    self._escaped = False
                elif character == "\\":
                    self._escaped = True
                elif character == '"':
                    self._in_string = False
            elif character == '"':
                self._in_string = True
            elif character in _OPEN:
                self._closers.append(_OPEN[character])
            elif character in "}]":
                if not self._closers or self._closers.pop() != character:
                    raise InvalidResponseError("The model did not return valid JSON")
                if not self._closers:
                    # Include the entire last chunk so trailing garbage fails validation.
                    self.action = parse_response("".join(self._chunks), self._decode)
                    self._chunks.clear()
                    return self.action
        return None

    def finish(self) -> None:
        if self.action is None:
            raise InvalidResponseError("The model did not return a complete command")
