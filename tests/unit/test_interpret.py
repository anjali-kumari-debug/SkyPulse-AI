import pytest

from skypulse.perception.interpret import Meaning, interpret


@pytest.mark.parametrize(
    ("text", "instruction"),
    [
        ("Click save.", "Click save."),
        ("Click Save... actually, click Cancel.", "click Cancel."),
        ("click save no wait click cancel", "click cancel"),
        ("click save, sorry, I mean, press cancel, no, open settings", "open settings"),
        ("no, click cancel", "click cancel"),
        ("never mind, click cancel", "click cancel"),
        ("Don't click save, click cancel", "click cancel"),
        ("stop, click cancel", "click cancel"),
        ("click no", "click no"),
        ("click the no thanks button", "click the no thanks button"),
        ("turn on the do not disturb by clicking, click do not disturb", None),
        ("At tool, click cancel", None),
        ("can you open the settings", None),
        ("scroll down", None),
        ("save", None),
        ("Type actually, click cancel", "Type actually, click cancel"),
        ("type no", "type no"),
    ],
)
def test_instructions(text: str, instruction: str | None) -> None:
    result = interpret(text)
    assert result.meaning is Meaning.ACTION
    assert result.instruction == (instruction or text)


@pytest.mark.parametrize(
    "text",
    [
        "stop",
        "Stop!",
        "no",
        "Wait.",
        "Actually,",
        "oh no wait",
        "never mind",
        "cancel that",
        "stop the scroll",
        "don't click save",
        "don\u2019t click save",
        "please do not press delete",
        "no the other one",
        "click save, no",
        "click save no",
        "click save wait",
        "click save, no, cancel",
        "click save, actually cancel",
        "Click save. Don't click save.",
        "click save don't",
    ],
)
def test_retractions_never_become_instructions(text: str) -> None:
    assert interpret(text).meaning is Meaning.CANCEL


@pytest.mark.parametrize("text", ["click", "Click the", "open", "can you press", "type"])
def test_missing_targets_are_incomplete(text: str) -> None:
    assert interpret(text).meaning is Meaning.INCOMPLETE


@pytest.mark.parametrize(
    "text", ["", "...", "um", "hi", "I need to go home", "what type of car is it", "nice weather"]
)
def test_chatter(text: str) -> None:
    assert interpret(text).meaning is Meaning.OTHER


def test_wording_that_does_not_change_the_meaning_keeps_the_key() -> None:
    keys = {
        interpret(t).key for t in ("click save", "Click the Save!", "okay, um, please click save")
    }
    assert len(keys) == 1
    assert interpret("click save").key != interpret("click cancel").key
    assert interpret("type Hi").key != interpret("type hi").key
