import json
from io import BytesIO

import pytest
from PIL import Image

from skypulse.errors import InvalidResponseError, PolicyError
from skypulse.execution.policy import completes, needs_confirmation, require_approved
from skypulse.inference.parser import parse_response
from skypulse.inference.prompt import build_request
from skypulse.models import (
    Action,
    ActionAdapter,
    Click,
    Intent,
    Key,
    PressKey,
    Scroll,
    Stop,
    TypeText,
)
from skypulse.providers.mock import MockDesktop, MockScreen


def _decode(raw: object) -> Action:
    return ActionAdapter.validate_python(raw)


def test_parser_accepts_one_action() -> None:
    assert parse_response('{"actions": [{"kind": "stop"}]}', _decode) == Stop()


@pytest.mark.parametrize(
    "document",
    [
        "",
        "I will click Save",
        '{"actions": [{"kind": "stop"}',
        "[]",
        "{}",
        '{"actions": []}',
        '{"actions": [{"kind": "stop"}, {"kind": "stop"}]}',
        '{"actions": ["stop"]}',
        '{"actions": [{"kind": "run_shell"}]}',
        "[" * 100_000,
    ],
)
def test_parser_rejects_everything_else(document: str) -> None:
    with pytest.raises(InvalidResponseError):
        parse_response(document, _decode)


def test_parser_errors_do_not_repeat_model_output() -> None:
    document = json.dumps({"actions": [{"kind": "press_key", "key": "private text"}]})
    with pytest.raises(InvalidResponseError) as error:
        parse_response(document, _decode)
    assert "private" not in str(error.value)
    assert "key" in str(error.value)


async def test_request_has_history_and_a_full_size_image(desktop: MockDesktop) -> None:
    frame = await MockScreen(desktop).capture()
    done = TypeText(target_label="Name", box=desktop.box_for("Name"), text="Asha")
    intent = Intent(version=1, utterance_id=1, text="enter my name")
    request = build_request(frame, intent, [done], step=2)
    assert "Instruction: enter my name" in request.prompt
    assert '1. type_text "Asha" into Name' in request.prompt
    with Image.open(BytesIO(request.image)) as image:
        assert (image.format, image.size) == ("JPEG", (400, 260))


def test_only_approved_apps_pass() -> None:
    require_approved("a", ["a"])
    with pytest.raises(PolicyError, match="not approved"):
        require_approved("b", ["a"])


def test_sensitive_actions_need_confirmation(desktop: MockDesktop) -> None:
    def click(label: str) -> Click:
        return Click(target_label=label, box=desktop.box_for("Save"))

    assert needs_confirmation(click("Delete"), "click the last button")
    assert needs_confirmation(click("OK"), "sign out")
    assert needs_confirmation(PressKey(key=Key.ENTER), "submit the form")
    assert not needs_confirmation(click("Save"), "click save")
    assert not needs_confirmation(click("Border"), "click border")
    assert not needs_confirmation(Scroll(direction="down"), "scroll to the delete button")


@pytest.mark.parametrize(
    ("action", "instruction", "expected"),
    [
        (Scroll(direction="down"), "Scroll down.", True),
        (PressKey(key=Key.TAB), "press tab", True),
        (Scroll(direction="up"), "scroll down", False),
        (Scroll(direction="down"), "scroll down and click save", False),
        (Scroll(direction="down"), "scroll down to the history", False),
        (PressKey(key=Key.TAB), "press tab twice", False),
        (Stop(), "scroll down", False),
    ],
)
def test_only_an_exact_single_command_is_complete_after_one_action(
    action: Action, instruction: str, expected: bool
) -> None:
    assert completes(action, instruction) is expected
