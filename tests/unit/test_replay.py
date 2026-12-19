"""Matched replay delays must survive speculation and run resumption."""

import pytest

from benchmarks.compare import check_resume
from benchmarks.replay import ReplayModel, _completed
from skypulse.inference.prompt import build_request
from skypulse.models import Intent, Scroll
from skypulse.providers.mock import MockDesktop, MockScreen


def test_extra_requests_and_resumption_do_not_shift_replay_delays() -> None:
    def start() -> ReplayModel:
        return ReplayModel(list(range(1000)), seed="1:warm4")

    first, second = start(), start()
    first.begin_trial("moving")
    for step in (0, 0, 1, 2):
        first.delay_ms(step)
    first.begin_trial("multi_step")
    second.begin_trial("multi_step")
    assert first.delay_ms(0) == second.delay_ms(0)
    first.delay_ms(0)
    assert first.delay_ms(1) == second.delay_ms(1)
    resumed = start()
    resumed.begin_trial("multi_step")
    assert first.delay_ms(2) == resumed.delay_ms(2)
    assert len({first.delay_ms(i) for i in range(10)}) > 1


async def test_replay_step_follows_actual_action_history() -> None:
    frame = await MockScreen(MockDesktop()).capture()
    intent = Intent(version=1, utterance_id=1, text="Scroll down and click Archive")
    assert _completed(build_request(frame, intent).prompt) == 0
    action = Scroll(direction="down")
    assert _completed(build_request(frame, intent, [action], step=3).prompt) == 1


@pytest.mark.parametrize("key", ["seed", "settings", "delay_scheme", "model", "idle_s"])
def test_replay_refuses_incompatible_resumes(key: str) -> None:
    previous = {"seed": 1, "settings": {}, "delay_scheme": "scenario-step-v1", "model": "simulated"}
    check_resume(previous, previous)
    with pytest.raises(SystemExit, match=key):
        check_resume(previous, {**previous, key: "changed"})
