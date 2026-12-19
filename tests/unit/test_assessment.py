"""Boundary and adversarial cases from the Scogo assessment. No hardware or network."""

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np
import pytest
from pydantic import ValidationError

from skypulse.errors import InvalidResponseError
from skypulse.execution.guard import still_valid
from skypulse.inference.parser import parse_response
from skypulse.inference.stream_parser import StreamParser
from skypulse.models import ActionAdapter, IntentStatus, Transcript, TypeText
from skypulse.perception.buffer import LatestFrameBuffer
from skypulse.perception.change import ChangeDetector
from skypulse.perception.intent import IntentStore
from skypulse.providers.gemini import GeminiModel
from skypulse.providers.mock import MockDesktop, MockScreen
from skypulse.telemetry import Telemetry
from skypulse.trace import Event, EventRecord


async def test_preview_does_not_acknowledge_unconsumed_frames(desktop: MockDesktop) -> None:
    screen, feed = MockScreen(desktop), LatestFrameBuffer()
    for number in range(1, 101):
        feed.publish(await screen.capture())
        preview = feed.peek()
        assert preview and preview.frame_id == number
    assert feed.counts() == (100, 99)
    assert await feed.wait_newer(99) is preview
    feed.publish(await screen.capture())
    assert feed.counts() == (101, 99)
    feed.close()
    assert feed.peek() is None


def test_change_threshold_and_refresh_with_virtual_time() -> None:
    detector = ChangeDetector(level=8, min_pixels=3, refresh_s=1)
    image = np.zeros((4, 4), dtype=np.int16)
    assert detector.changed(image, now=0)
    faint = image.copy()
    faint[0, :2] = 8
    assert not detector.changed(faint, now=0.999)
    assert detector.changed(faint, now=1)
    changed = faint.copy()
    changed[1, :3] = 8
    assert detector.changed(changed, now=1.001)
    assert not detector.changed(changed.copy(), now=301)


def test_stale_final_cannot_release_a_newer_utterance() -> None:
    store = IntentStore()
    store.apply(Transcript(utterance_id=1, text="click save"))
    revised = store.apply(Transcript(utterance_id=2, text="click cancel"))
    assert revised is not None
    store.apply(Transcript(utterance_id=1, text="click save", is_final=True))
    assert store.speaking and store.current == revised
    assert not store.claim(revised.version)
    current = store.apply(Transcript(utterance_id=2, text="click cancel", is_final=True))
    assert current and current.version == revised.version and store.claim(current.version)


def test_late_completions_and_concurrent_writers_are_serialized() -> None:
    store = IntentStore()
    first = store.submit("click save")
    gate = Barrier(8, timeout=3)

    def compete(index: int) -> int:
        gate.wait()
        version = store.submit(f"search for name {index}").version
        store.finish(first.version)
        return version

    with ThreadPoolExecutor(8) as pool:
        versions = list(pool.map(compete, range(8)))
    assert sorted(versions) == list(range(2, 10))
    assert store.current and store.current.version == 9
    assert store.current.status is IntentStatus.COMMITTED
    assert [v for v in versions if store.claim(v)] == [9]


def test_claim_deadline_with_virtual_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    now = 10**18
    monkeypatch.setattr("skypulse.perception.intent.perf_counter_ns", lambda: now)
    store = IntentStore(ttl_s=1)
    intent = store.submit("click save")
    now += 1_000_000_001
    assert not store.claim(intent.version)
    assert store.expired(intent.version)
    assert store.claim(store.submit("click cancel").version)


@pytest.mark.parametrize("bad", [True, "5", 3.0])
def test_action_coordinates_and_scroll_require_json_integers(bad: object) -> None:
    with pytest.raises(ValidationError):
        ActionAdapter.validate_python({"kind": "scroll", "direction": "down", "amount": bad})
    with pytest.raises(ValidationError):
        ActionAdapter.validate_python(
            {
                "kind": "click",
                "target_label": "Search",
                "box": {"x_min": bad, "x_max": 500, "y_min": 1, "y_max": 500},
            }
        )


@pytest.mark.parametrize(
    "raw",
    [
        {"kind": []},
        {"kind": "click", "target_label": "   ", "box": [1, 2, 20, 30]},
        {"kind": "press_key", "key": "escape"},
        {"kind": "click", "target_label": "Save", "box": [False, 2, 20, 30]},
    ],
)
def test_gemini_bad_action_cannot_cross_stream_boundary(raw: object) -> None:
    parser = StreamParser(GeminiModel(None, "mock").decode_action)
    doc = json.dumps({"actions": [raw]})
    for character in doc[:-1]:
        assert parser.feed(character) is None
    with pytest.raises(InvalidResponseError):
        parser.feed(doc[-1])
    assert parser.action is None


def test_model_supplied_field_names_are_not_error_messages() -> None:
    canary = "private-canary-003"
    doc = json.dumps({"actions": [{"kind": "press_key", "key": "tab", canary: 1}]})
    with pytest.raises(InvalidResponseError) as error:
        parse_response(doc, ActionAdapter.validate_python)
    assert canary not in str(error.value)


async def test_type_target_must_still_exist(desktop: MockDesktop) -> None:
    screen = MockScreen(desktop)
    field = TypeText(target_label="Name", box=desktop.box_for("Name"), text="sample")
    before = await screen.capture()
    desktop.move_widget("Name", 10, 50)
    assert not still_valid(field, before, await screen.capture())


def test_interleaved_request_timings_use_matching_request_ids() -> None:
    t = Telemetry()
    for at, key, event in [
        (0, "a", Event.REQUEST_STARTED),
        (1, "b", Event.REQUEST_STARTED),
        (4, "b", Event.FIRST_COMMAND),
        (6, "b", Event.ACTION_QUEUED),
        (7, "a", Event.REQUEST_DISCARDED),
        (11, "b", Event.ACTION_STARTED),
        (18, "b", Event.ACTION_FINISHED),
    ]:
        t.consume(
            EventRecord(t.started + at * 1000000, event, 1 if key == "a" else 2, request_id=key)
        )
    assert t.requests == 2
    assert list(t.stages.values()) == [3, 2, 5, 7]
    assert t.actions[0].latency == 17
    assert len(t.actions) == 1 and t.actions[0].version == 2


@pytest.mark.parametrize(
    ("instruction", "command"),
    [
        ("press tab", {"kind": "press_key", "key": "enter"}),
        ("scroll down", {"kind": "scroll", "direction": "up"}),
        ("click the search button", {"kind": "press_key", "key": "enter"}),
    ],
)
def test_direct_commands_do_not_authorize_other_actions(
    instruction: str, command: dict[str, str]
) -> None:
    from skypulse.errors import PolicyError
    from skypulse.execution.policy import require_requested_action

    with pytest.raises(PolicyError):
        require_requested_action(ActionAdapter.validate_python(command), instruction)
