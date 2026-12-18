# SkyPulse AI: Progress

Last updated: 18 December 2026

| Milestone | Status |
|---|---|
| M0: Feasibility | Groq meets the speed limit; accuracy still to be confirmed live |
| M1: Foundation | Mostly done |
| M2: Sequential baseline | Pipeline working on the test app; gate not met |
| M3: Concurrent perception | Screen observer and voice listener done; 5-minute gate run remaining |
| M4: Streaming inference | Engine done; 5-minute idle gate and quota counter remaining |
| M5: Safe execution | Done on the test app; gate timing not measured |
| M6–M7 | Not started |

## M0: Feasibility

Local speech recognition and screen capture are fast enough. Gemini was accurate on simple clicks but too slow. Groq is fast (566 ms median), and a retry raised its accuracy to 75%, or 92% with a correction so far calculated only offline. See [M0_RESULTS.md](M0_RESULTS.md).

## M1: Foundation

**Done**

- Python package with locked dependencies
- Central configuration from environment variables and `.env`
- JSON and text logging
- Validated, immutable data models
- Interfaces for screen, speech, model and desktop
- Mock providers and an in-memory desktop
- FastAPI application with `/health`
- README, `.env.example` and `.gitignore`
- JSONL latency trace
- Browser test app with event reporting
- Emergency stop latch, triggered by Ctrl+C or by Esc inside the test app

**Verified:** the server was started, returned `200` from `/health`, and shut down cleanly. It refused a network-facing host and an unknown provider.

**Still to do in M1**

- `skypulse doctor` permission checks
- Global stop key and corner fail-safe, needed before native desktop control
- CI workflow

The M1 gate in [PLAN.md](PLAN.md) has therefore not been met.

## M2: Sequential baseline

**Done**

- Pipeline: capture, prepare, model, validate, execute, observe, repeat
- Actions: click, type, scroll, allowlisted key, stop, no operation
- Gemini provider with a configurable model name
- Dry run by default; live runs need `--live`
- Approved-app list, confirmation for sensitive actions, timeouts, step limit
- `skypulse run` command and baseline demonstration script

**Verified:** 118 tests pass, including 6 in real headless Chrome. mypy (strict) and Ruff report no issues. Ctrl+C stopped a live run in 0.12 s. Measured results are in [BASELINE.md](BASELINE.md).

**Still to do in M2**

- Sequential voice input. The concurrent agent accepts voice and typed input
- Native macOS capture and input for the agent, limited to an approved window. The permissions are now granted
- The gate (9 of 10 clicks and 9 of 10 typing tasks) needs more trials and a reliable model

## M3: Concurrent perception

**Done:** screen observer with MSS capture up to 30 FPS, change detection, a latest-only buffer, Retina-safe coordinates and metrics.

**Verified:** all 157 project tests pass. In 60-second stress runs, the observer held 30.0 FPS, memory stayed flat, and a 2 FPS reader never received an outdated frame. See [OBSERVER.md](OBSERVER.md).

**Done:** voice listener with local streaming recognition, bounded audio, versioned intents, corrections, reconnection and a visible microphone status.

**Verified:** all 250 project tests pass, including the real recognizer on synthetic speech. The median wait from the end of speech to a committed instruction was 365 ms. See [LISTENER.md](LISTENER.md).

**Still to do:** a test with a human voice, and a 5-minute run for the M3 gate.

## M4 and M5: Concurrent engine

**Done:** event-driven inference, speculation before speech is final, incremental parsing, a bounded action queue, stale-target checks, limited retries, cancellation, timing events, and the `run --mode concurrent` and `voice` commands.

**Verified** with 342 passing tests, including 1,000 instructions with randomized timing, real Chrome in both modes and local recognition of synthetic speech. Strict mypy, Ruff lint and formatting checks passed. A two-step mock CLI run produced 20 trace events with distinct action IDs.

The engine now waits for complete JSON, rechecks the frame and transcript after encoding, and requires a newer frame after rejecting a target. A cancelled caller cannot cancel its successor. Blocked producers cannot restore discarded work. A provider that ignores cancellation retains its request slot, and a desktop action that fails to stop prevents further dispatch.

The earlier 713 ms median used a simulated model before the stricter JSON checks. See [CONCURRENCY.md](CONCURRENCY.md) for the state diagrams, limits and earlier measurements.

**Still to do:** a faster real model, a fix for the model repeating finished actions, the 5-minute idle run, and the time from a detected change to a cleared queue.

## Open decisions

- Which model to use: Groq is now the leading candidate, pending a live check. Gemini's free tier returned HTTP 503 in half of the baseline runs
- Whether the Groq account is on a paid plan

## Changes from the original design

| Change | Reason |
|---|---|
| Test app runs in a controlled Chrome window through Playwright | Real rendering and input without macOS permissions, and nothing outside the page can be touched |
| Gemini is called through `streamGenerateContent`, not the newer Interactions API | It does not store interactions, and the M0 tests confirmed the format |
| FastAPI added for health and control | Requested for the foundation. The agent loops will not communicate through it |
| Providers grouped in `providers/` | Keeps interchangeable parts together |
| Defaults live in `config.py`, not a TOML file | One source of truth |
| Boxes use named fields, not a list | The Groq test suggested that models differ in coordinate order |
