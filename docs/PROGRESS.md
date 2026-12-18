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
| M6–M7 | Integration demo and initial live checks complete. Paired benchmark, demo video and submission remain |

## Integrated agent and Chrome demo

The [session orchestrator](../src/skypulse/session.py) owns provider startup, voice and screen supervision, cancellation and cleanup. Both `run` and `voice` accept `--mode sequential` or `--mode concurrent` and respect `SKYPULSE_MODE`. In concurrent voice mode the observer, listener, inference scheduler and single executor run independently. Sequential voice mode waits for a final transcript and rechecks its version before dispatch.

The [local directory](../src/skypulse/providers/browser/testapp.html) includes Search, Save, Cancel and Delete buttons, two search fields, a name editor, scrollable contacts and an activity history. The [demo runner](../benchmarks/session_demo.py) opens a fresh restricted Chrome window per case. It checks ordered clicks, page state, unexpected key or scroll events and completion status. The moving-button case also requires a recorded stale rejection.

**Verification on 18 December 2026.** The final suite passed 371 tests in 58.17 s with no skips. It covered both modes, headless Chrome, local recognition of synthetic speech, voice startup failure, device loss, caller cancellation and emergency stop. Strict mypy, Ruff lint and formatting checks passed. The suite uses offline model tests. The live Gemini runs below were separate.

### Recorded demo runs

All six mock scenarios ran first. Gemini 3.5 Flash-Lite then ran the same cases. After the fixes below, only the two failed cases were rerun, again with mocks first. Results and traces include every attempt.

| Scenario | Mock first run | Gemini first run | Gemini after fixes |
|---|---|---|---|
| Sequential Search | Pass | Failed. Three clicks | Pass. One click |
| Enter Asha and save | Pass | Pass | No rerun |
| Search for Mira | Pass | Pass | No rerun |
| Search moves during inference | Pass | Failed. Intent expired before dispatch, zero clicks | Pass. One stale rejection and one correct click |
| Correct Save to Cancel | Pass | Pass. Only Cancel clicked | No rerun |
| Synthetic speech through Moonshine | Pass | Pass. One Search click | No rerun |

The first Gemini run passed **4 of 6**. Both targeted reruns passed with each model. Across the eight Gemini attempts the runner started 24 model calls, including speculative requests and retries. The correction case injects transcript updates after the first model chunk. The separate speech case uses macOS synthesis and real local recognition. No human microphone input was tested.

The [raw outcomes](../benchmarks/results/session_demo.jsonl) contain the six mock runs, six Gemini runs, two mock reruns and two Gemini reruns in order. [Timing traces](../benchmarks/results/session_trace.jsonl) cover all 16 sessions. These are functional checks. They do not establish a latency distribution or a speed advantage.

### Integration fixes and limits

- Shared speech recognition now starts and closes once. On clean audio completion the session waits for the final committed instruction. A failed device cancels pending work. A browser injected into the session shares its emergency stop latch.
- Gemini first reported completion after clicking Search three times. Both engines now clarify the history in the prompt and reject a consecutive click on the same label or within the previous target box. A rejected repeat fails the instruction. Intentional double clicks require separate instructions. Repeated keys or other actions can still occur across different steps.
- The initial moving-button response took about 12.8 s, exceeding the 10 s intent lifetime. The engine now reports expiry explicitly. The timeout was unchanged. The rerun rejected the target from frame 1, looked at frame 2 and clicked once. Slow provider responses can still expire.
- Remaining work includes human speech trials, longer idle and stress checks, measured cancellation latency, the paired benchmark and the submission video. Input stays inside the approved test app or mock desktop.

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

**Verified** with 349 passing tests, including 1,000 instructions with randomized timing, real Chrome in both modes and local recognition of synthetic speech. Strict mypy, Ruff lint and formatting checks passed. A two-step mock CLI run produced 20 trace events with distinct action IDs.

Regression tests now cover a correction arriving alongside a model response, unchanged frames published under new IDs, cross-thread shutdown and cancellation of a provider call or the executor itself. The screen health monitor no longer consumes frames. JSONL traces include frame capture time and the original action creation and expiry times.

The engine now waits for complete JSON, rechecks the frame and transcript after encoding, and requires a newer frame after rejecting a target. A cancelled caller cannot cancel its successor. Blocked producers cannot restore discarded work. A provider that ignores cancellation retains its request slot, and a desktop action that fails to stop prevents further dispatch.

The earlier 713 ms median used a simulated model before the stricter JSON checks. See [CONCURRENCY.md](CONCURRENCY.md) for the state diagrams, limits and earlier measurements.

**Still to do:** a faster real model, broader testing for repeated actions, the 5-minute idle run, and the time from a detected change to a cleared queue.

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
