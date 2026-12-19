"""Spoken tasks for the comparison, with the exact input the page must receive.

The voice recordings are files, so every trial and both modes hear identical audio. They were
made once with the macOS "say" command. To test a human voice, replace the WAV files
(16 kHz, mono, 16-bit) and keep the pauses.
"""

import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from benchmarks.listen import speak
from skypulse.perception.audio import SAMPLE_RATE

RECORDINGS = Path(__file__).parent / "recordings"
LOUD = 300  # Of 32,768. Marks where speech starts and ends.

type Expected = tuple[str, str]  # Action kind, and the ID of the control it must reach


@dataclass(frozen=True)
class Scenario:
    title: str
    phrases: tuple[str, ...] = ()
    gap_s: float = 0  # Silence between the phrases
    expected: tuple[Expected, ...] = ()
    check: str = "true"  # JavaScript. The page must also end in this state.
    moves: bool = False  # Search jumps elsewhere while the model is answering
    animated: bool = False  # Part of the page repaints 60 times a second
    extra_delay_s: float = 0  # Added to every model answer, in both modes
    idle_s: float = 0  # No speech: watch an unchanged screen for this long


SEARCH = (("click", "search"),)
SEARCHED = "byId('status').textContent === 'Search clicked'"
CORRECTED = "byId('status').textContent === 'Cancel clicked'"

SCENARIOS = {
    "click": Scenario("Single click", ("Click the search button",), 0, SEARCH, SEARCHED),
    "click_type": Scenario(
        "Type, then click",
        ("Type hello in the name field and click save",),
        expected=(("type_text", "name"), ("click", "save")),
        check="byId('status').textContent === 'Save clicked: hello'",
    ),
    "scroll_select": Scenario(
        "Scroll, then select",
        ("Scroll down and click archive",),
        expected=(("scroll", ""), ("click", "archive")),
        check="byId('status').textContent === 'Archive clicked'",
    ),
    "multi_step": Scenario(
        "Four steps",
        ("Type Sara in the search box, click search, scroll down, and click archive",),
        expected=(("type_text", "query"), *SEARCH, ("scroll", ""), ("click", "archive")),
        check="byId('query').value.toLowerCase() === 'sara'"
        " && byId('status').textContent === 'Archive clicked'",
    ),
    "moving": Scenario(
        "Button moves during inference",
        ("Click the search button",),
        expected=SEARCH,
        check=SEARCHED,
        moves=True,
    ),
    "correction": Scenario(
        "Correction after 0.45 s",
        ("Click save", "Actually click cancel"),
        gap_s=0.45,
        expected=(("click", "cancel"),),
        check=CORRECTED,
    ),
    "late_correction": Scenario(
        "Correction after 0.9 s",
        ("Click save", "Actually click cancel"),
        gap_s=0.9,
        expected=(("click", "cancel"),),
        check=CORRECTED,
    ),
    "busy_screen": Scenario(
        "60 FPS screen, slow model",
        ("Click the search button",),
        expected=SEARCH,
        check=SEARCHED,
        animated=True,
        extra_delay_s=1.5,
    ),
    "idle": Scenario("Idle, nothing said", idle_s=15),
}


@dataclass(frozen=True)
class Recording:
    samples: np.ndarray
    onset: int  # Sample index of the first and last speech
    end: int
    correction: int | None  # Sample index where the second phrase starts


def _trim(samples: np.ndarray) -> np.ndarray:
    loud = np.flatnonzero(np.abs(samples) > LOUD)
    return samples[loud[0] : loud[-1] + 1]


def recording(name: str) -> Recording:
    """Read the recording, making it first if it does not exist yet."""
    scenario, path = SCENARIOS[name], RECORDINGS / f"{name}.wav"
    if not path.exists():
        gap = np.zeros(int(scenario.gap_s * SAMPLE_RATE), dtype="<i2")
        parts = [part for text in scenario.phrases for part in (_trim(speak(text)), gap)]
        path.parent.mkdir(exist_ok=True)
        with wave.open(str(path), "wb") as file:
            file.setparams((1, 2, SAMPLE_RATE, 0, "NONE", ""))
            file.writeframes(np.concatenate(parts[:-1]).tobytes())
    with wave.open(str(path)) as file:
        if (file.getframerate(), file.getnchannels(), file.getsampwidth()) != (SAMPLE_RATE, 1, 2):
            raise ValueError(f"{path} must be 16 kHz, mono and 16-bit")
        samples = np.frombuffer(file.readframes(file.getnframes()), dtype="<i2")
    loud = np.flatnonzero(np.abs(samples) > LOUD)
    correction = None
    if scenario.gap_s:
        pauses = np.flatnonzero(np.diff(loud) >= scenario.gap_s * SAMPLE_RATE * 0.9)
        if len(pauses) != 1:
            raise ValueError(f"{path} must contain exactly one pause of {scenario.gap_s} s")
        correction = int(loud[pauses[0] + 1])
    return Recording(samples, int(loud[0]), int(loud[-1]), correction)


def judge(
    name: str, kinds: list[str], clicked: list[str | None]
) -> tuple[list[tuple[str, str | None]], int, bool]:
    """Compare performed actions with the expected ones.

    Returns the actions with the control each one reached, how many were wrong, and whether
    every expected action happened. Repeated scrolling in a row counts as one scroll.
    """
    reached = iter(clicked)
    done: list[tuple[str, str | None]] = []
    for kind in kinds:
        action = (kind, next(reached, None) if kind in {"click", "type_text"} else "")
        if kind != "scroll" or done[-1:] != [action]:
            done.append(action)
    wanted = list(SCENARIOS[name].expected)
    wrong = 0
    for action in done:
        if wanted and action == wanted[0]:
            wanted.pop(0)
        else:
            wrong += 1
    return done, wrong, not wanted
