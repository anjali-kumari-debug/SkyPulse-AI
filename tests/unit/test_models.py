from uuid import uuid4

import pytest
from pydantic import ValidationError

from skypulse.models import (
    ActionAdapter,
    ActionEnvelope,
    Box,
    Click,
    Frame,
    PressKey,
    Rect,
    TypeText,
)

BOX = {"x_min": 100, "y_min": 200, "x_max": 300, "y_max": 400}


def test_kind_selects_the_action_type() -> None:
    click = ActionAdapter.validate_python({"kind": "click", "target_label": "Save", "box": BOX})
    assert isinstance(click, Click)
    key = ActionAdapter.validate_json('{"kind": "press_key", "key": "enter"}')
    assert isinstance(key, PressKey)
    typed = {"kind": "type_text", "target_label": "Name", "box": BOX, "text": "hi"}
    assert isinstance(ActionAdapter.validate_python(typed), TypeText)


@pytest.mark.parametrize(
    "action",
    [
        {"kind": "run_shell", "command": "ls"},
        {"kind": "click", "target_label": "Save"},
        {"kind": "click", "target_label": "Save", "box": BOX, "unexpected": 1},
        {"kind": "type_text", "target_label": "Name", "box": BOX, "text": ""},
        {"kind": "type_text", "target_label": "Name", "box": BOX, "text": "x" * 501},
        {"kind": "type_text", "target_label": "Name", "box": BOX, "text": "a\nb"},
        {"kind": "type_text", "target_label": "Name", "box": BOX, "text": "a\n"},
        {"kind": "press_key", "key": "cmd+q"},
        {"kind": "press_key", "key": "escape"},
        {"kind": "scroll", "direction": "down", "amount": 1000},
    ],
)
def test_unsafe_or_malformed_actions_are_rejected(action: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        ActionAdapter.validate_python(action)


@pytest.mark.parametrize("change", [{"x_max": 1001}, {"x_min": -1}, {"x_min": 300}, {"y_max": 100}])
def test_invalid_boxes_are_rejected(change: dict[str, int]) -> None:
    with pytest.raises(ValidationError):
        Box.model_validate(BOX | change)


def test_box_centre_includes_the_window_position() -> None:
    region = Rect(x=100, y=50, width=400, height=200)
    assert region.center_of(Box.model_validate(BOX)) == (180, 110)


def test_box_centre_stays_inside_the_region() -> None:
    region = Rect(x=0, y=0, width=10, height=10)
    corner = Box(x_min=999, y_min=999, x_max=1000, y_max=1000)
    assert region.contains(region.center_of(corner))


def test_frame_checks_size_and_hides_pixels() -> None:
    region = Rect(x=0, y=0, width=2, height=2)
    frame = Frame(
        frame_id=1, region=region, window_id=1, app_id="a", width=2, height=2, pixels=bytes(12)
    )
    assert "pixels" not in repr(frame)
    with pytest.raises(ValidationError, match="matching the image size"):
        Frame(
            frame_id=1, region=region, window_id=1, app_id="a", width=2, height=2, pixels=bytes(11)
        )


def test_envelopes_are_immutable_and_unique() -> None:
    action = PressKey.model_validate({"key": "tab"})
    first, second = (
        ActionEnvelope(
            action=action, request_id=uuid4(), intent_version=1, frame_id=1, expires_at_ns=1
        )
        for _ in range(2)
    )
    assert first.action_id != second.action_id
    with pytest.raises(ValidationError):
        first.intent_version = 2  # type: ignore[misc]
