# Voice Listener

Listens continuously while a session is active and keeps the latest thing the user wants. The [concurrent engine](CONCURRENCY.md) uses it; on its own it performs nothing.

```bash
uv run skypulse listen          # real microphone; performs nothing
uv run skypulse listen --mock   # no microphone
```

The first real run downloads the speech model. After that it works offline, and audio never leaves the computer. Audio is not saved and transcripts are not logged, but `skypulse listen` shows them on screen.

## How it works

```mermaid
flowchart LR
    M[Microphone<br/>32 ms chunks] --> B[(Buffer<br/>max 2 s)]
    B --> R[Moonshine<br/>own thread]
    R -->|partial and final text| I[IntentStore]
    I -->|claim version| E[Executor]
```

**Streaming support.** [Moonshine's documentation](https://moonshine-voice.readthedocs.io/en/latest/using/transcription/) describes live streams that accept chunks of any length, revise the text during speech, and complete each line once when the speaker pauses. Our measurements agree: text arrives before the user finishes.

| Concern | Approach |
|---|---|
| Voice detection | Moonshine recognizes speech with a 0.2 s window. A separate level meter holds dispatch during speech-like audio. |
| Buffer overflow | Discards all waiting audio and cancels the utterance. Dropping single chunks could turn "do not click" into "click" |
| Disconnection | No audio for 1 s triggers up to four reconnection attempts, then a clear error. Pending instructions are cancelled if listening fails |
| Permission | Checked before opening and again when reconnecting. The error says which setting to change |
| Muted microphone | Two seconds of perfect digital silence shows "no signal" |
| Shutdown | Closes the microphone and cancels anything pending |

**Microphone status:** `off`, `starting`, `listening`, `hearing speech`, `no signal`, `reconnecting` or `failed`. `skypulse listen` shows it with a level meter.

## From words to an intent

| Status | Meaning | May act? |
|---|---|---|
| `partial` | Text is still changing | No |
| `stable` | Unchanged for 50 ms, during an 80 ms pause in the sound. Inference may prepare | No |
| `committed` | The recognizer finalized a line | After the audio hold clears |
| `executing` | The executor has claimed it | Already acting |
| `cancelled`, `done` | Finished | No |

- **Versions** increase when the meaning changes. Case, punctuation and fillers do not count, except in text to be typed.
- **While the user is speaking, nothing can start.** They may be correcting themselves.
- **`claim(version)` is the only gate.** It checks and takes the intent in one locked step, and must be called before every action.
- **Repeats:** saying the same thing again before it runs is one request. Afterwards, it is a new one.
- **Expiry:** a committed instruction not started within 10 seconds is dropped.

The recognizer may split a correction across lines. To allow for this, the listener holds dispatch until 650 ms after the most recent speech-like audio chunk (550 ms in sequential mode, which checks again after its slower model call). The interval overlaps recognition and concurrent inference. A clean end of a recording releases the hold. Only a recognized instruction can authorize input. Noise can delay it, and a correction arriving after dispatch cannot reverse an action. The [assessment audit](TEST_REPORT.md) covers the failure that motivated this setting and the synthetic retest.

### Corrections

| The user says | Result |
|---|---|
| "Click Save... actually, click Cancel" | Only "click Cancel" can run |
| "Click Save" (pause) "click Cancel" | Cancel replaces Save, even if "actually" is misheard |
| "Click Save" (pause) "Actually..." | Save is cancelled |
| "Don't click Save", "stop", "never mind" | Cancelled |
| "Click Save, no, Cancel" | Cancelled, because it is unclear. The user repeats the instruction |
| "Click Save" (pause) "nice weather" | Save waits for the speech to end, then can run |

These are simple English rules. When a retraction is unclear, they do nothing rather than guess.

## Measured results

18 December 2026, MacBook Air (Apple M5, 16 GB, macOS 26.5). Six phrases, four times each, spoken by **one synthetic macOS voice**.

| Voice window | Understood | Speech start to first text, p50 | Speech end to committed, p50 / p95 |
|---|---|---|---|
| 0.1 s | 24/24 | 206 ms | 299 / 378 ms |
| **0.2 s (used)** | 24/24 | 518 ms | **365 / 431 ms** |
| 0.3 s | 24/24 | 508 ms | 430 / 542 ms |

0.1 s is fastest, but a shorter window is more likely to split a command at a natural pause. 0.2 s is a compromise to revisit with a real voice.

Real microphone, 10 seconds without speech: no false utterances, no overflows, 5% of one CPU core, closed in 145 ms.

Reproduce with `uv run python -m benchmarks.listen`, adding `--microphone` for the real device.

## Limitations

- **No human voice has been tested yet.** Accents, distance and room noise may change accuracy and timing.
- The wait after speech uses over a third of the one-second target. Preparing inference on `stable` text is meant to recover some of it.
- "Click Save", a pause, then a correction can be too late. Save may start once it is committed, before the correction is heard.
- A pause inside a command, such as "click the (pause) search button", cancels it.
- Saying only "cancel" cancels the pending instruction. To press a Cancel button, say "click Cancel".
- Text to type keeps every word, so "type hello, actually, click Cancel" goes to the model in full.
- Disconnection was tested with a fake audio driver, not by unplugging a device.
- Anyone near the microphone can give instructions.
