import json

import pytest

from skypulse.errors import InvalidResponseError
from skypulse.inference.parser import parse_response
from skypulse.inference.stream_parser import StreamParser
from skypulse.models import Action, ActionAdapter, Box, Click, Stop, TypeText

BOX = Box(x_min=1, y_min=2, x_max=30, y_max=40)
ACTIONS: list[Action] = [
    Click(target_label="Save", box=BOX),
    TypeText(target_label='A "quoted" \\ label', box=BOX, text='}]} {"kind": "stop"} \\" é 😀'),
    Stop(reason="done"),
]


def document(*actions: Action, **extra: object) -> str:
    return json.dumps({**extra, "actions": [a.model_dump(mode="json") for a in actions]})


def parser() -> StreamParser:
    return StreamParser(ActionAdapter.validate_python)


@pytest.mark.parametrize("action", ACTIONS)
@pytest.mark.parametrize("indent", [None, 2])
def test_any_split_gives_the_baseline_result(action: Action, indent: int | None) -> None:
    text = json.dumps(json.loads(document(action, notes=[{"a": []}])), indent=indent)
    expected = parse_response(text, ActionAdapter.validate_python)
    for split in range(len(text) + 1):
        p = parser()
        found = [a for a in (p.feed(text[:split]), p.feed(text[split:])) if a]
        p.finish()
        assert found == [expected]
    p = parser()
    assert [a for c in text if (a := p.feed(c))] == [expected]


@pytest.mark.parametrize("action", ACTIONS)
def test_nothing_is_returned_before_the_document_closes(action: Action) -> None:
    text = document(action)
    p = parser()
    for position, character in enumerate(text, 1):
        assert (p.feed(character) is not None) == (position == len(text))
    assert p.feed(" \n") is None
    p.finish()


@pytest.mark.parametrize("action", ACTIONS)
def test_every_truncated_response_is_rejected(action: Action) -> None:
    text = document(action)
    for end in range(len(text)):
        p = parser()
        assert p.feed(text[:end]) is None
        with pytest.raises(InvalidResponseError):
            p.finish()


@pytest.mark.parametrize(
    "text",
    [
        '{"actions": [, {"kind": "stop"}]}',
        '{"actions": [{"kind": "rm"}]}',
        '{"actions": [{"kind": "click", "target_label": "x"}]}',
        '{"actions": [{"kind": "stop"]}',
        'Sure! {"actions": [{"kind": "stop"}]}',
        '{"actions": [{"kind": "stop"}]} trailing garbage',
        '{"actions": [{"kind": "stop"}], "actions": [{"kind": "none"}]}',
        '{"actions": [{"kind": "stop", "kind": "none"}]}',
        '{"actions": [{"kind": "stop"}], "score": NaN}',
        " " * 20_001,
    ],
)
def test_malformed_responses_are_rejected_at_once(text: str) -> None:
    with pytest.raises(InvalidResponseError):
        parser().feed(text)


def test_a_second_action_is_rejected() -> None:
    p = parser()
    text = document(Stop(), Click(target_label="Delete", box=BOX))
    with pytest.raises(InvalidResponseError, match="exactly one"):
        for character in text:
            p.feed(character)


@pytest.mark.parametrize("text", ["{}", "[]", '{"actions": []}', '{"other": [{"kind": "stop"}]}'])
def test_responses_without_an_action(text: str) -> None:
    p = parser()
    with pytest.raises(InvalidResponseError):
        p.feed(text)
