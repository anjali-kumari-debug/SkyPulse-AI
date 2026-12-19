"""Time from the true end of synthetic speech to the action, with and without speculation.

    uv run python -m benchmarks.voice_to_action --rounds 5

Uses the real recognizer and engine, with a mock model whose delay is simulated.
"""

import argparse
import asyncio
from unittest.mock import patch

import numpy as np

from benchmarks.listen import TimedAudio, speak, summary
from skypulse.agents.concurrent import open_session
from skypulse.config import Settings
from skypulse.providers.mock import MockDesktop, MockModel
from skypulse.providers.registry import create_providers
from skypulse.state import StopLatch
from skypulse.trace import Event

TASKS = {"Click the search button": "Search", "Click save, actually, click cancel": "Cancel"}


async def trial(speech: np.ndarray, target: str, speculate: bool, delay_s: float) -> float | None:
    desktop = MockDesktop()
    settings = Settings(speculate=speculate, speech_provider="moonshine")
    providers = create_providers(settings, desktop)
    assert isinstance(providers.model, MockModel)
    providers.model.responses["click cancel"] = providers.model.responses["click save no cancel"]
    providers.model.chunk_delay_s = delay_s
    audio = TimedAudio(np.concatenate([speech, np.zeros(32_000, dtype="<i2")]))
    await providers.start()
    try:
        with patch("skypulse.agents.concurrent.create_audio", lambda _: audio):
            async with open_session(
                providers, settings, StopLatch(), live=True, voice=True
            ) as session:
                await session.wait()
                finished = [
                    r.at_ns
                    for r in session.agent.events.records
                    if r.event is Event.ACTION_FINISHED
                ]
    finally:
        await providers.close()
    clicks = [e.target for e in desktop.events]
    if clicks != [target]:
        print(f"wrong: expected {target}, clicked {clicks}")
        return None
    return (finished[0] - audio.times[audio.marks[1]]) / 1e6


async def main(rounds: int, delay_s: float) -> None:
    for speculate in (False, True):
        times: list[float] = []
        for text, target in TASKS.items():
            speech = speak(text)
            for _ in range(rounds):
                if (ms := await trial(speech, target, speculate, delay_s)) is not None:
                    times.append(ms)
        print(f"speculate={speculate!s:<5} correct {len(times)}/{rounds * len(TASKS)}")
        if times:
            print(summary("  speech end to action finished", times), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--chunk-delay", type=float, default=0.05, help="about 10 chunks")
    args = parser.parse_args()
    asyncio.run(main(args.rounds, args.chunk_delay))
