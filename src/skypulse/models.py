"""Type-safe data shared by every part of the system. All models are immutable."""

from enum import StrEnum
from functools import cached_property
from hashlib import blake2b
from time import perf_counter_ns
from typing import Annotated, Literal, Self
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

type Point = tuple[int, int]
Coordinate = Annotated[int, Field(strict=True, ge=0, le=1000)]
Label = Annotated[str, Field(max_length=100, pattern=r"\S")]


class Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Box(Model):
    """Target area normalized to 0-1000 within the captured region.

    Fields are named because models order coordinates differently. Each model
    provider must convert its own format into this one.
    """

    x_min: Coordinate
    y_min: Coordinate
    x_max: Coordinate
    y_max: Coordinate

    @model_validator(mode="after")
    def _has_area(self) -> Self:
        if self.x_min >= self.x_max or self.y_min >= self.y_max:
            raise ValueError("box must have a positive width and height")
        return self


class Rect(Model):
    """Area in screen points."""

    x: int
    y: int
    width: int = Field(gt=0)
    height: int = Field(gt=0)

    def contains(self, point: Point) -> bool:
        x, y = point
        return self.x <= x < self.x + self.width and self.y <= y < self.y + self.height

    def center_of(self, box: Box) -> Point:
        """Convert the centre of a normalized box to screen points inside this area."""
        x = self.x + (box.x_min + box.x_max) * self.width // 2000
        y = self.y + (box.y_min + box.y_max) * self.height // 2000
        return min(x, self.x + self.width - 1), min(y, self.y + self.height - 1)


def _rescale(position: int, source: int, target: int) -> int:
    """Map a pixel index between sizes through pixel centres, so there is no edge drift."""
    if not 0 <= position < source:
        raise ValueError(f"position {position} is outside 0-{source - 1}")
    return (2 * position + 1) * target // (2 * source)


class Frame(Model):
    """One captured image. Kept in memory only.

    ``region`` is in screen points, the unit mouse input uses. The image may have a
    different size, because of Retina capture or resizing, so never mix the two:
    convert with ``to_screen`` and ``to_image``.
    """

    frame_id: int = Field(ge=1)
    captured_at_ns: int = Field(default_factory=perf_counter_ns)
    region: Rect
    window_id: int
    app_id: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    pixels: bytes = Field(repr=False)  # RGB

    @model_validator(mode="after")
    def _size_matches(self) -> Self:
        if len(self.pixels) != self.width * self.height * 3:
            raise ValueError("pixels must be RGB data matching the image size")
        return self

    @cached_property
    def fingerprint(self) -> str:
        """Identifies the image content. Equal images have equal fingerprints."""
        size = f"{self.width}x{self.height}:".encode()
        return blake2b(self.pixels, digest_size=16, person=size[:16]).hexdigest()

    def to_screen(self, image_point: Point) -> Point:
        """Image pixel to the screen point under its centre."""
        x, y = image_point
        return (
            self.region.x + _rescale(x, self.width, self.region.width),
            self.region.y + _rescale(y, self.height, self.region.height),
        )

    def to_image(self, screen_point: Point) -> Point:
        """Screen point to the image pixel showing it."""
        x, y = screen_point
        return (
            _rescale(x - self.region.x, self.region.width, self.width),
            _rescale(y - self.region.y, self.region.height, self.height),
        )


class AudioChunk(Model):
    """Mono 16-bit little-endian PCM."""

    samples: bytes = Field(repr=False)
    sample_rate: int = Field(default=16_000, gt=0)
    captured_at_ns: int = Field(default_factory=perf_counter_ns)  # When the last sample arrived.
    after_gap: bool = False  # Audio was lost just before this chunk.

    @property
    def duration_s(self) -> float:
        return len(self.samples) / 2 / self.sample_rate


class Transcript(Model):
    """One update about one utterance.

    An utterance is a run of speech between pauses. It has any number of partial updates,
    which are guesses that may be revised, then exactly one final update. A first partial
    with no text means that speech was detected but not yet recognized.
    """

    utterance_id: int = Field(default=1, ge=1)
    text: str = Field(repr=False)
    is_final: bool = False
    aborted: bool = False  # Final, but audio was lost, so the text must not be used.
    audio_until_ns: int | None = None  # Capture time of the newest audio considered.
    emitted_at_ns: int = Field(default_factory=perf_counter_ns)


class IntentStatus(StrEnum):
    PARTIAL = "partial"  # Still changing.
    STABLE = "stable"  # Unchanged for a moment: enough to prepare, never to act.
    COMMITTED = "committed"  # The user finished speaking. The first status that allows action.
    EXECUTING = "executing"
    CANCELLED = "cancelled"
    DONE = "done"


class Intent(Model):
    version: int = Field(ge=1)
    utterance_id: int = Field(ge=0)  # 0 if typed
    text: str
    status: IntentStatus = IntentStatus.PARTIAL
    speech_end_ns: int | None = None
    committed_at_ns: int | None = None


class Key(StrEnum):
    """Keys the model may press. Escape is excluded: it is the emergency stop."""

    ENTER = "enter"
    TAB = "tab"
    SPACE = "space"
    BACKSPACE = "backspace"
    UP = "up"
    DOWN = "down"
    LEFT = "left"
    RIGHT = "right"


class Click(Model):
    kind: Literal["click"] = "click"
    target_label: Label
    box: Box


class TypeText(Model):
    """Focus the target, then type. One action, so focusing does not look like a stale screen."""

    kind: Literal["type_text"] = "type_text"
    target_label: Label
    box: Box
    # Printable characters only, so typed text cannot contain Enter or Escape.
    text: str = Field(min_length=1, max_length=500, pattern=r"^[^\x00-\x1f\x7f]+$")


class PressKey(Model):
    kind: Literal["press_key"] = "press_key"
    key: Key


class Scroll(Model):
    kind: Literal["scroll"] = "scroll"
    direction: Literal["up", "down"]
    amount: int = Field(default=3, strict=True, ge=1, le=10)


class NoAction(Model):
    """Do nothing this step, for example while the page loads."""

    kind: Literal["none"] = "none"
    reason: str = Field(default="", max_length=200)


class Stop(Model):
    """End the run: the instruction is complete, or cannot be completed."""

    kind: Literal["stop"] = "stop"
    reason: str = Field(default="", max_length=200)


Action = Annotated[
    Click | TypeText | PressKey | Scroll | NoAction | Stop, Field(discriminator="kind")
]
ActionAdapter: TypeAdapter[Action] = TypeAdapter(Action)


class ModelRequest(Model):
    """Prepared model input. Built once, the same way, for every mode and provider."""

    intent: Intent
    frame_id: int = Field(ge=1)
    step: int = Field(default=1, ge=1)
    prompt: str
    image: bytes = Field(repr=False)
    image_type: Literal["image/jpeg"] = "image/jpeg"


class ActionEnvelope(Model):
    """Adds the versions that make an action safe to check. Created by our code, not the model."""

    action_id: UUID = Field(default_factory=uuid4)
    request_id: UUID  # The model request that proposed it.
    action: Action
    intent_version: int = Field(ge=1)
    frame_id: int = Field(ge=1)
    step: int = Field(default=1, ge=1)
    created_at_ns: int = Field(default_factory=perf_counter_ns)
    expires_at_ns: int
    attempt: int = Field(default=1, ge=1)


class ProviderHealth(Model):
    name: str
    healthy: bool
    detail: str = ""
