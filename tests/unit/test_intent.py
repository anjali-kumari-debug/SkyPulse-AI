import asyncio
import threading

import pytest

from skypulse.models import IntentStatus, Transcript
from skypulse.perception.intent import IntentStore


def say(store: IntentStore, utterance: int, *texts: str, final: bool = True) -> None:
    """Partials in order; the last text is also the final one unless told otherwise."""
    for text in texts:
        store.apply(Transcript(utterance_id=utterance, text=text))
    if final:
        store.apply(Transcript(utterance_id=utterance, text=texts[-1], is_final=True))


def status(store: IntentStore) -> IntentStatus:
    assert store.current
    return store.current.status


def test_partial_and_stable_text_can_never_act() -> None:
    store = IntentStore()
    say(store, 1, "click delete", final=False)
    assert status(store) is IntentStatus.PARTIAL
    assert not store.claim(1)
    store.mark_stable(1)
    assert status(store) is IntentStatus.STABLE
    assert not store.claim(1)
    say(store, 1, "click delete")
    assert status(store) is IntentStatus.COMMITTED
    assert store.claim(1)


def test_version_changes_only_with_meaning() -> None:
    store = IntentStore()
    say(store, 1, "", "click", "click the", "click save", "Click save.", "click the save")
    assert store.current and store.current.version == 1
    say(store, 2, "click cancel")
    assert store.current.version == 2


def test_revised_partial_gets_a_new_version() -> None:
    store = IntentStore()
    say(store, 1, "click the subscribe", "Click the search button")
    assert store.current
    assert (store.current.version, store.current.text) == (2, "Click the search button")


def test_duplicate_and_late_updates_are_ignored() -> None:
    store = IntentStore()
    say(store, 1, "click save")
    say(store, 1, "click save", "click cancel")
    assert store.current and store.current.version == 1
    assert store.claim(1)
    store.finish(1)
    say(store, 1, "click save")
    assert status(store) is IntentStatus.DONE
    assert not store.claim(1)


def test_repeating_before_it_runs_is_one_request_and_after_is_two() -> None:
    store = IntentStore()
    say(store, 1, "click next")
    say(store, 2, "click next")
    assert store.claim(1)
    store.finish(1)
    say(store, 3, "click next")
    assert store.claim(2)
    say(store, 4, "click next")  # Said again while the second was running
    assert not store.claim(2)
    assert store.claim(3)


def test_correction_in_one_utterance() -> None:
    store = IntentStore()
    say(store, 1, "click save", "click save actually", "Click Save... actually, click Cancel.")
    assert store.current and store.current.text == "click Cancel."
    assert not store.claim(1)
    assert store.claim(store.current.version)


def test_correction_in_a_second_utterance() -> None:
    store = IntentStore()
    say(store, 1, "click save")
    assert status(store) is IntentStatus.COMMITTED
    say(store, 2, "", final=False)  # Speech detected, no words yet: Save is held.
    assert not store.claim(1)
    say(store, 2, "actually", "actually click cancel")
    assert not store.claim(1)
    assert store.claim(2)


@pytest.mark.parametrize("second", ["Actually,", "wait", "click the", "stop", "don't click save"])
def test_unfinished_corrections_still_cancel(second: str) -> None:
    store = IntentStore()
    say(store, 1, "click save")
    say(store, 2, second)
    assert status(store) is IntentStatus.CANCELLED
    assert not store.claim(1)


def test_chatter_only_holds() -> None:
    store = IntentStore()
    say(store, 1, "click save")
    say(store, 2, "nice weather", final=False)
    assert not store.claim(1)
    say(store, 2, "nice weather")
    assert store.claim(1)


def test_a_draft_that_turns_into_chatter_is_dropped() -> None:
    store = IntentStore()
    say(store, 1, "click save", "quick save")
    assert status(store) is IntentStatus.CANCELLED


def test_correction_stops_the_remaining_steps() -> None:
    store = IntentStore()
    say(store, 1, "search for cats")
    assert store.claim(1)
    assert store.claim(1)
    say(store, 2, "click cancel", final=False)
    assert not store.claim(1)
    store.finish(1)  # The late finish of the old intent must not touch the new one.
    say(store, 2, "click cancel")
    assert store.claim(2)


def test_lost_audio_cancels() -> None:
    store = IntentStore()
    say(store, 1, "click save")
    say(store, 2, "click", final=False)
    store.apply(Transcript(utterance_id=2, text="", is_final=True, aborted=True))
    assert status(store) is IntentStatus.CANCELLED
    assert not store.speaking


def test_old_instructions_expire() -> None:
    store = IntentStore(ttl_s=0)
    say(store, 1, "click save")
    assert not store.claim(1)
    assert status(store) is IntentStatus.CANCELLED


async def test_wait_change_wakes_from_another_thread() -> None:
    store = IntentStore()
    waiting = asyncio.create_task(store.wait_change(store.revision))
    await asyncio.sleep(0)
    thread = threading.Thread(target=say, args=(store, 1, "click save"))
    thread.start()
    assert await asyncio.wait_for(waiting, 1) > 0
    thread.join()


def test_claim_and_correction_race() -> None:
    """Once a correction has been applied, the old version can never be claimed."""
    for _ in range(300):
        store = IntentStore()
        say(store, 1, "click save")
        corrected = threading.Event()
        late_claims: list[bool] = []

        def correct(store: IntentStore = store, done: threading.Event = corrected) -> None:
            say(store, 2, "click cancel")
            done.set()

        thread = threading.Thread(target=correct)
        thread.start()
        while not corrected.is_set():
            store.claim(1)
        late_claims.append(store.claim(1))
        thread.join()
        assert late_claims == [False]
        assert store.claim(2)
