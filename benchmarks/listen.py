"""Measures voice latency on synthetic macOS speech, where the true end of speech is known.

    uv run python -m benchmarks.listen [--rounds 3] [--microphone]

``--microphone`` instead opens the real microphone for 10 s and prints numbers, never words.
"""

import argparse
import asyncio
import subprocess
import tempfile
import wave
from collections.abc import AsyncIterator
from pathlib import Path
from time import perf_counter_ns
from typing import override

import numpy as np
import psutil

from skypulse.models import AudioChunk, IntentStatus
from skypulse.perception.audio import CHUNK_SAMPLES, MockAudio
from skypulse.perception.intent import IntentStore
from skypulse.perception.listener import VoiceListener
from skypulse.perception.microphone import Microphone
from skypulse.providers.moonshine import MoonshineSpeech

PHRASES = {
    "Click the search button": "search",
    "Click save": "save",
    "Scroll down": "scroll",
    "Open the settings menu": "settings",
    "Click save, actually, click cancel": "cancel",
    "Type hello world in the search box": "hello",
}


def speak(text: str) -> np.ndarray:
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "speech.wav"
        command = ["say", "-o", str(path), "--data-format=LEI16@16000", "--", text]
        subprocess.run(command, check=True)
        with wave.open(str(path)) as file:
            return np.frombuffer(file.readframes(file.getnframes()), dtype="<i2")


class TimedAudio(MockAudio):
    """Notes when the chunks with the first and last speech samples were delivered."""

    def __init__(self, speech: np.ndarray) -> None:
        pause = np.zeros(8000, dtype="<i2")
        samples = np.concatenate([pause, speech, pause, pause])
        loud = np.flatnonzero(np.abs(samples) > 300)
        self.marks = (int(loud[0]) // CHUNK_SAMPLES, int(loud[-1]) // CHUNK_SAMPLES)
        self.times: list[int] = []
        data = samples.tobytes()
        size = CHUNK_SAMPLES * 2
        super().__init__([data[i : i + size] for i in range(0, len(data), size)], realtime=True)

    @override
    async def chunks(self) -> AsyncIterator[AudioChunk]:
        async for chunk in super().chunks():
            self.times.append(chunk.captured_at_ns)
            yield chunk


def summary(name: str, values: list[float]) -> str:
    p50, p95 = np.percentile(values, [50, 95])
    return f"{name:<38} p50 {p50:6.0f} ms   p95 {p95:6.0f} ms   max {max(values):6.0f} ms"


async def synthetic(rounds: int) -> None:
    firsts, finals, right, total = [], [], 0, 0
    process = psutil.Process()
    cpu, started = sum(process.cpu_times()[:2]), perf_counter_ns()
    for text, expected in PHRASES.items():
        speech = speak(text)
        for _ in range(rounds):
            audio = TimedAudio(speech)
            async with VoiceListener(audio, MoonshineSpeech(), IntentStore()) as listener:
                await listener.wait()
                intent = listener.store.current
                total += 1
                good = (
                    intent is not None
                    and intent.status is IntentStatus.COMMITTED
                    and expected in intent.text.casefold()
                )
                right += good
                if not good:
                    print(f"wrong: {text!r} -> {intent.text if intent else None!r}")
                if listener.timings:
                    first, last = (audio.times[i] for i in audio.marks)
                    timing = listener.timings[-1]
                    finals.append((timing.final_ns - last) / 1e6)
                    if text != "Click save, actually, click cancel" and timing.first_text_ns:
                        firsts.append((timing.first_text_ns - first) / 1e6)
    busy = (sum(process.cpu_times()[:2]) - cpu) / ((perf_counter_ns() - started) / 1e9)
    print(f"understood: {right}/{total}")
    print(summary("speech start to first text", firsts))
    print(summary("speech end to committed intent", finals))
    print(f"CPU (includes model loading): {busy:.0%} of one core")
    print(f"memory: {process.memory_info().rss / 1e6:.0f} MB")


async def microphone(seconds: float = 10) -> None:
    source = Microphone()
    process = psutil.Process()
    async with VoiceListener(source, MoonshineSpeech(), IntentStore()) as listener:
        cpu = sum(process.cpu_times()[:2])
        levels, statuses = [], set()
        for _ in range(int(seconds * 10)):
            await asyncio.sleep(0.1)
            levels.append(listener.meter.level_db)
            statuses.add(str(listener.status))
        busy = (sum(process.cpu_times()[:2]) - cpu) / seconds
        print(f"statuses: {sorted(statuses)}   error: {listener.error}")
        print(f"level: {min(levels):.0f} to {max(levels):.0f} dB   overflows: {source.overflows}")
        print(f"utterances: {len(listener.timings)}   CPU: {busy:.0%} of one core")
        begun = perf_counter_ns()
    print(f"closed in {(perf_counter_ns() - begun) / 1e6:.0f} ms, status {listener.status}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--microphone", action="store_true")
    args = parser.parse_args()
    asyncio.run(microphone() if args.microphone else synthetic(args.rounds))
