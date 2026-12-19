# SkyPulse AI: Progress

Last updated: 19 December 2026

## Reliability follow-up

- Limited speculative drafts and extended the correction window for Save and sensitive commands. Added matched replay delays and resume validation. The [new measurements](FOLLOW_UP.md) are separate from the historical dashboard charts.
- Verified relocated input in isolated Chrome and a real Search button in a local AppKit window with mock inference. Added a macOS CI workflow and ran its checks locally. The initial hosted runs exposed a timing-dependent test. The [fix log](BUG_FIX_LOG.md) records the reproduction and virtual clock check.
- The [verification report](TEST_REPORT.md) records 503 passing tests, zero failures, zero skips and unsuccessful microphone attempts. The CLI now distinguishes low signal from missing final text. Live model validation of the revision still needs credentials and a spending decision.

## Earlier milestone review

| Milestone | Status |
|---|---|
| M0: Feasibility | Done. Groq chosen; checked live on the test page |
| M1: Foundation | Mostly done |
| M2: Sequential baseline | Pipeline working on the test app; gate not met |
| M3: Concurrent perception | Screen observer and voice listener complete. See the QA soak below. |
| M4: Streaming inference | Engine complete. The QA soak recorded no extra model requests over five minutes. |
| M5: Safe execution | Done on the test app; gate timing not measured |
| M6–M7 | Published on GitHub. Human speech and optimized live inference remain open. |

## Submission · 19 December 2026

- The [README](../README.md) links to a [43-second demo with sound](images/demo.mp4), the [findings](FINDINGS.md) and the [benchmark report](BENCHMARK_REPORT.md). The demo uses a computer voice, real speech recognition and scripted model answers. [This script](../benchmarks/record_demo.py) records it and stops if a click differs from its caption.
- All 190 simulated trials are accounted for. Median speech end to visible response was 940 ms concurrent and 1,201 ms sequential on successful warm spoken tasks. Success was 71/80 and 70/80 respectively. The concurrent agent handled every moving target and failed nine late corrections.
- Installation and the mock demo ran in a separate source copy without the existing virtual environment, dashboard dependencies or generated voice recordings. See the [test report](TEST_REPORT.md) for verification and the earlier five-minute QA soak.
- The live pilot below predates optimization. The simulated study does not establish live performance.

## Earlier milestones

### Groq and the paired pilot · 19 December 2026

**Done:** Groq model provider, a paired voice benchmark with call and cost limits, and a fix for repeated scrolls and key presses in both modes.

**Verified:** all 483 tests pass. Live checks used 58 Groq calls, about $0.08 at list price. In 8 matched pairs, the median speech-to-action time was 971 ms concurrent and 1,250 ms sequential. See [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md).

At this milestone the optimized benchmark, demo recording and submission were still pending.

## Observability dashboard · 19 December 2026

The [React and TypeScript dashboard](DASHBOARD.md) runs on the local FastAPI server. It uses a same-origin WebSocket for controls, screen preview, speech, versioned intents, timing events and action verdicts. The screen preview leaves the observer's unread-frame count intact. The benchmark view reads recorded mode demo rows and reports latency medians and success rates separately. No screenshot or transcript recording is enabled.

**Verification.** The full suite passed **383 tests in 79.51 seconds** with no skips. Eight dashboard tests include both modes, live WebSocket interruption and recovery in Chrome, control validation, privacy checks, startup faults and shutdown after the last tab disconnects. The React client recovered the same action ID and preview after reconnection. The production Vite build, TypeScript, Prettier, Ruff, strict mypy and whitespace checks passed.

**Scope.** Dashboard tests used the mock model, scripted speech and isolated headless Chrome or the in-memory desktop. Physical microphone input and new Gemini calls through the dashboard remain unverified. The charts use existing measurements. The full paired benchmark and earlier live-provider reliability issue remain open. Pause closes the target and cancels pending work. Resume starts a fresh target with the next scripted utterance.

## Integrated agent and Chrome demo

The [session orchestrator](../src/skypulse/session.py) owns provider startup, voice and screen supervision, cancellation and cleanup. Both `run` and `voice` accept `--mode sequential` or `--mode concurrent` and respect `SKYPULSE_MODE`. In concurrent voice mode the observer, listener, inference scheduler and single executor run independently. Sequential voice mode waits for a final transcript and rechecks its version before dispatch.

The [local directory](../src/skypulse/providers/browser/testapp.html) includes Search, Save, Cancel and Delete buttons, two search fields, a name editor, scrollable contacts and an activity history. The [demo runner](../benchmarks/session_demo.py) opens a fresh restricted Chrome window per case. It checks ordered clicks, page state, unexpected key or scroll events and completion status. The moving-button case also requires a recorded stale rejection.

**Verification on 18 December 2026.** The integration suite at that milestone passed 375 tests in 64.71 s with no skips. It covered both modes, headless Chrome, local recognition of synthetic speech, voice startup failure, device loss, caller cancellation and emergency stop. Strict mypy, Ruff lint and formatting checks passed. The suite uses offline model tests. The live Gemini runs below were separate.

### Latest integration checks

Two new tests initially timed out when an emergency stop arrived during model or audio startup. The orchestrator now races startup against the stop latch, joins the cancelled task and closes acquired resources in reverse order. Both regression tests passed. A separate test confirms that cancelling the caller preserves its cancellation exception.

The runner now verifies the saved contact, the exact search text and matching contact, and cancellation of the original Save instruction. It uses the same synthetic Search phrase for both sequential and concurrent speech. All seven mock cases passed before live testing began. Each [outcome](../benchmarks/results/integration_checks.jsonl) has a `trace_id` matching the `run_id` or `session_id` in the [timing records](../benchmarks/results/integration_events.jsonl).

| Scenario | Mock | Gemini 3.5 Flash-Lite, first attempt |
|---|---|---|
| Sequential Search | Pass | Pass. One Search click |
| Enter Asha and save | Pass | Pass. Name and Save clicked once each, contact present |
| Search for Mira | Pass | Expired. First complete command arrived after 16.13 s, beyond the 10 s intent lifetime |
| Search moves during inference | Pass. One stale rejection, one Search click | Failed. Both requests failed before the layout change, ending with HTTP 503 |
| Correct Save to Cancel | Pass | Pass. Save was superseded and only Cancel was clicked |
| Sequential synthetic speech | Pass | Pass. One Search click |
| Concurrent synthetic speech | Pass | Pass. One Search click |

Gemini passed **5 of 7** in this round with 16 model calls started. Both failures produced zero clicks. The moving-button scenario changes the layout after the first model chunk, so the HTTP errors prevented a live stale-target check on that attempt. The correction uses scripted transcripts. Both speech cases use local Moonshine recognition of synthesized audio.

**Two targeted live retries** used the same settings, bringing the total to 23 Gemini calls across nine attempts. The moving-button case passed with one stale rejection followed by one correct Search click. The Mira search produced the exact query and the single expected contact, but the follow-up model request failed after its retry with HTTP 503. The runner recorded `state_matches: true` and `success: false` because the agent never confirmed completion. No extra input was sent. This remains a live reliability issue. Neither timeout nor success criteria were relaxed.

### Earlier six-case demo and targeted reruns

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

- Whether the 650 ms quiet period suits human voices
- The size and budget of the final benchmark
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
