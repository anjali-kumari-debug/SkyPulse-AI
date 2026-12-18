import json
from collections.abc import AsyncIterator

import pytest

from skypulse.inference.prompt import build_request
from skypulse.models import (
    ActionAdapter,
    AudioChunk,
    Click,
    Intent,
    Key,
    NoAction,
    PressKey,
    Scroll,
    TypeText,
)
from skypulse.providers.mock import (
    MockDesktop,
    MockDesktopExecutor,
    MockModel,
    MockScreen,
    MockSpeech,
)


async def test_frames_change_only_when_the_desktop_does(desktop: MockDesktop) -> None:
    screen = MockScreen(desktop)
    first, second = await screen.capture(), await screen.capture()
    desktop.move_widget("Save", x=250, y=200)
    third = await screen.capture()
    assert [first.frame_id, second.frame_id, third.frame_id] == [1, 2, 3]
    assert first.pixels == second.pixels != third.pixels


def test_rendering_clips_widgets_at_the_edge(desktop: MockDesktop) -> None:
    for x, y in [(-30, -10), (390, 250), (900, 900)]:
        desktop.move_widget("Save", x=x, y=y)
        assert len(desktop.render()) == 400 * 260 * 3


@pytest.mark.parametrize("label", ["Search", "Name", "Save", "Cancel"])
async def test_click_reaches_the_target(desktop: MockDesktop, label: str) -> None:
    action = Click(target_label=label, box=desktop.box_for(label))
    await MockDesktopExecutor(desktop).execute(action, desktop.region)
    assert [(e.kind, e.target) for e in desktop.events] == [("click", label)]


async def test_click_misses_a_target_that_moved(desktop: MockDesktop) -> None:
    """The stale-screen problem that a later milestone must prevent."""
    action = Click(target_label="Save", box=desktop.box_for("Save"))
    desktop.move_widget("Save", x=300, y=150)
    await MockDesktopExecutor(desktop).execute(action, desktop.region)
    assert desktop.events[0].target is None


async def test_type_key_scroll_and_none(desktop: MockDesktop) -> None:
    executor = MockDesktopExecutor(desktop)
    name = TypeText(target_label="Name", box=desktop.box_for("Name"), text="Asha")
    for action in (name, PressKey(key=Key.BACKSPACE), Scroll(direction="down"), NoAction()):
        await executor.execute(action, desktop.region)
    assert desktop.widget("Name").text == "Ash"
    assert desktop.scroll_offset == 3
    assert [e.kind for e in desktop.events] == ["click", "type", "key", "scroll"]


def test_clicks_outside_the_window_are_refused(desktop: MockDesktop) -> None:
    with pytest.raises(ValueError, match="outside"):
        desktop.click((0, 0))


async def _audio(chunks: int) -> AsyncIterator[AudioChunk]:
    for _ in range(chunks):
        yield AudioChunk(samples=bytes(320))


@pytest.mark.parametrize("chunks", [0, 1, 10])
async def test_speech_ends_with_one_final_transcript(chunks: int) -> None:
    results = [t async for t in MockSpeech("click save").transcribe(_audio(chunks))]
    assert [t.is_final for t in results] == [False] * (len(results) - 1) + [True]
    assert results[-1].text == "click save"


async def _ask(model: MockModel, desktop: MockDesktop, text: str, step: int = 1) -> list[str]:
    frame = await MockScreen(desktop).capture()
    request = build_request(frame, Intent(version=1, utterance_id=1, text=text), step=step)
    return [chunk async for chunk in model.stream(request)]


async def test_model_streams_one_scripted_action_per_step(desktop: MockDesktop) -> None:
    click = Click(target_label="Save", box=desktop.box_for("Save"))
    model = MockModel({"click save": [click]}, chunk_size=5)
    first = await _ask(model, desktop, "click save")
    assert len(first) > 1
    assert ActionAdapter.validate_python(json.loads("".join(first))["actions"][0]) == click
    second = json.loads("".join(await _ask(model, desktop, "click save", step=2)))
    assert second["actions"][0]["kind"] == "stop"


async def test_unscripted_instructions_stop(desktop: MockDesktop) -> None:
    document = json.loads("".join(await _ask(MockModel(), desktop, "something else")))
    assert document["actions"][0]["kind"] == "stop"
