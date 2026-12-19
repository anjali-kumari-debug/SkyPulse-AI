# SkyPulse AI verification

## Reliability follow-up · 19 December 2026

**503 passed, 0 failed, 0 errors, 0 skipped in 108.05 seconds** after the [timing fixture correction](BUG_FIX_LOG.md). The preceding 114.14-second run’s JUnit XML contains 298 unit and 205 integration cases. The [README commands](../README.md#tests) run the suite after the dashboard build.

| Check | Evidence |
|---|---|
| Automated CI subset | 464 passed, 39 deselected in 24.47 seconds. This overlaps the full suite and excludes browser, speech, screen and native markers. |
| Static and build checks | Ruff lint and formatting, mypy, TypeScript, Prettier, Vite production build and actionlint passed locally. The first two hosted runs passed the build and failed one timing test. See the [workflow history](https://github.com/anjali-kumari-debug/SkyPulse-AI/actions/workflows/ci.yml) for subsequent results. |
| Real Chrome, scripted model | Both modes rejected the old position of a relocated Name field and typed hello at its new position. The supplied coordinates came from the fixture. |
| Real AppKit, scripted model | Two tests covered rejection of a vertically mirrored point, dry run, one click per live mode, rendered change and shutdown. The Swift demo invokes its own button without system-wide input. |
| Simulated inference | The [follow-up replay](FOLLOW_UP.md) counts task failures independently of pytest. No paid model requests were made. |

### Separate human microphone attempts

Two supervised local runs used microphone capture, Moonshine, a mock Search command and isolated Chrome. Neither the 25-second nor the 45-second window produced a final transcript, model request or click. The second detected sound. Its cause remains undetermined. The sessions closed and saved no recordings. This is **unverified human voice operation**. The synthetic recognition tests passed separately.

For an interactive check, run `uv run --locked skypulse listen --seconds 15` and speak after the listening prompt. The command prints text locally and never dispatches actions. If no final arrives, it reports whether any sound crossed the threshold. Both diagnostic branches have mock tests.

## Earlier submission checks · 19 December 2026

**487 passed, 0 failed, 0 errors, 0 skipped in 105.52 seconds.** There are 291 unit and 196 integration cases. This is the full suite for the submission checkout, including Groq transport tests. The earlier interrupted run stopped after 130 passing tests and is excluded from this total.

| Check | Observed result |
|---|---|
| Locked setup in a separate clean source copy | Python 3.12.16 with uv, npm clean install and Vite build passed. The local speech model was already cached on this Mac. |
| Typed command and seven-case mock demo | One Search click and all seven demo checks passed in headless Chrome. |
| Offline subset in the clean copy | 451 passed and 35 deselected in 27.43 seconds. This subset overlaps the full suite. |
| Public repository | A fresh download of the first public version installed, built and passed its 486 tests. One test was added afterwards. It checks that the dashboard's benchmark page agrees with the report. |
| Full suite in the workspace | All 487 passed, including the browser dashboard, WebSocket reconnect, local recognition of synthetic speech and in-memory macOS capture. |
| Static checks | Strict mypy, Ruff lint and format, TypeScript, Prettier and Git whitespace checks passed. |
| Public files | The credential and media scan covered the source tree and reachable Git blobs. Only three generated plots, the dashboard screenshot and the demo were identified as binary media. |

Run the [setup and testing commands](../README.md#tests) after building the dashboard. No paid model calls or human microphone trials were part of this verification. The [190-trial simulation](BENCHMARK_REPORT.md#simulated-results) is separate from the pytest pass count. It includes task failures for moving targets and late corrections.

## Historical assessment audit

> **This is a record of one audit.** The quiet period it describes was later raised from 550 to 650 ms. See the [optimization report](OPTIMIZATION_REPORT.md).

19 December 2026 · Base revision `668bbf5` with the audit changes in this checkout

**Verdict — the controlled prototype works. The sub-second target for a real voice-controlled desktop agent remains unverified.** The project has two working pipelines, an isolated Chrome application, an observable session lifecycle and a runnable dashboard. The principal submission gaps are a representative paired performance study, a demo video and a verifiable repository link.

## Executed suite

**427 passed, 0 failed, 0 errors, 0 skipped in 99.44 seconds.** The final pytest run includes 44 new cases. Counts were checked against the JUnit XML for the run. Earlier failures and separate experiments are reported below.

The categories below are mutually exclusive. A passing test for an intentionally demonstrated limitation means the expected behavior was reproduced.

| Environment | Passed | Failed | Skipped | New cases included |
|---|---:|---:|---:|---:|
| Unit tests with fixtures and mocks | 243 | 0 | 0 | 18 |
| Offline integration, concurrency and protocol tests | 152 | 0 | 0 | 18 |
| Isolated Chrome with mocked model, including dashboard WebSocket | 20 | 0 | 0 | 5 |
| Local Moonshine with synthetic audio or noise and mock devices | 6 | 0 | 0 | 2 |
| Local Moonshine with synthetic speech and isolated Chrome | 2 | 0 | 0 | 0 |
| macOS screen capture and invalid display or region checks | 4 | 0 | 0 | 1 |
| **Total** | **427** | **0** | **0** | **44** |

The production dashboard passed TypeScript, Prettier and the Vite build. Ruff lint, Ruff format, strict mypy and `git diff --check` passed. The historical provider experiments under `spikes/` were reviewed and syntax-compiled. No live provider experiment, external API request, human microphone trial or native desktop keyboard or mouse action was run for this audit.

**Environment.** macOS 26.5 arm64, Python 3.12.16, pytest 9.2.0, pytest-asyncio 1.5.0, Chrome 159.0.8154.108, Playwright 1.66.0, MSS 10.2.0, Moonshine 0.1.6, FastAPI 0.168.3, Uvicorn 0.58.0, Node 26.0.0. Tests run locally with the default provider environment cleared by [the fixture](../tests/conftest.py).

## Evidence outside the suite totals

### Idle and backpressure

- **Five-minute soak.** Before the fixes, the concurrent agent clicked Search once in isolated Chrome, made two mock requests including Stop, and remained under observation for 300.001 seconds. There were **4,500 captures**, 0 additional requests, 0 extra page events, 0 capture errors, 0 missed slots and **271 unread changed frames replaced**. Replacements reflect latest-only buffering. They do not indicate capture failures. The final suite runs the same test with a shorter idle interval.
- **Controlled producer and consumer.** A gated provider held each response while 15 new frames arrived, across 12 batches. The agent used the newest frame on each request. The buffer saw 181 publications including the initial frame and 168 overwrites. Peak model concurrency was one in this scenario. This verifies the 30-to-2 ratio by event count. A separate six-second wall-clock synthetic observer test drives a 30 FPS producer and 2 FPS consumer.
- **Real macOS capture.** An additional timed run closed the observer in **0.150 ms** after a 120 × 80 in-memory capture, with the next tick scheduled ten seconds later. This is one local sample. A separate blocked-provider test verifies cancellation before the ten-second capture timeout. Neither test establishes a universal operating-system shutdown bound.

### Synthetic end-of-speech to action

The initial 422-test pass missed an actual reversal failure. The separate [voice benchmark](../benchmarks/voice_to_action.py) played two Search phrases and two Save-to-Cancel corrections per setting. It uses macOS speech synthesis, real local Moonshine recognition, **concurrent** inference, a mock model with 50 ms delay per chunk and a mock desktop. Both rows in each pair use the same concurrent engine. This comparison isolates speculative inference.

| Run | Speculation | Correct | Incorrect | p50 | p95 | Max |
|---|---|---:|---:|---:|---:|---:|
| Before audio fix | Off | 2/4 | 2 | 826 ms | 830 ms | 830 ms |
| Before audio fix | On | 2/4 | 2 | 667 ms | 669 ms | 669 ms |
| After audio fix | Off | 4/4 | 0 | 794 ms | 831 ms | 832 ms |
| After audio fix | On | 4/4 | 0 | 722 ms | 769 ms | 770 ms |

The benchmark measures from delivery of the last loud synthesized audio chunk to the first completed mock action, using monotonic timestamps. Percentiles include only correct trials. Initially, **all four corrections clicked Save and then Cancel**. Tracing showed that Moonshine finalized Save before it signaled the next line. In one non-speculative replay, Save executed at 2.364 s and the next line began at 2.402 s. The benchmark exits successfully even when individual outcomes are wrong, so the new regression asserts the click sequence through its trial result.

The fix holds dispatch until 550 ms after the last speech-like audio chunk, overlapping recognition and concurrent inference. A new sound renews the hold even before the next transcript. A finalized correction supersedes the earlier intent. The same eight-trial protocol then passed. A long pause can still allow the first command to execute, and background noise can delay dispatch. Four trials per setting cannot establish tail performance. No claim about human speech, Gemini latency, first visible UI change or production p99 follows from these measurements.

## Failures found and disposition

All regression assertions were kept. Existing tests and historical measurement files were left unchanged.

| Priority | Evidence before the fix | Change and regression coverage |
|---|---|---|
| High | Four adversarial Chrome trials received Cancel or Delete when the user requested Search. A valid schema alone allowed an incorrect target. | Both modes check unambiguous direct requests. The browser and mock desktop check actual button identity independently of the model label. Keyboard activation of a focused Delete button is blocked in the controlled app. [Chrome checks](../tests/integration/test_assessment_browser.py) verify the page received no input. |
| High | A late final transcript could release the hold on a newer partial. A split spoken correction could execute both commands. | Ignore older utterance IDs while newer speech is active. Apply the audio hold described above. Test both gated audio and actual synthetic recognition with speculation on and off. |
| High | A pale text field moved without crossing the general pixel-difference threshold. | Text entry requires an unchanged target patch in concurrent mode. Ordinary clicks retain the tolerant comparison. This can reject a field with a blinking caret. |
| High | Both engines executed a scroll with JSON boolean `true` as amount 1. Numeric strings and floats were coerced. A list-valued Gemini action kind escaped validation and whitespace labels were accepted. | Require integer coordinates and amounts, meaningful labels and safe kind decoding. Test fragmented streams through the decoder and actual dispatch in both modes. |
| High | Emergency stop left capture active while the session context remained open. Closing a blocked async grab could hang until the timeout. | Stop the observer on the latch, cancel the pending provider future and reject new grabs on shutdown. Tests cover a held-open session and an in-flight capture. |
| High | An untrusted extra field name and an echoed provider finish reason appeared in error messages. | Report generic extra-field errors and allowlisted finish reasons only. Tests use synthetic canaries in a fake HTTP response, health, WebSocket and logs. Legacy diagnostics now select the named Gemini key and suppress raw failure bodies or exception text. |
| Medium | A request without a command was recorded as 0 ms in concurrent mode or as elapsed failure time in sequential mode. | [The benchmark](../benchmarks/baseline_demo.py) now pairs request-start and first-valid-command by request ID in both modes. Missing command timings become JSON null. Two rows of the historical mode demo contain zero placeholders and should be excluded from command-level latency analysis. |

The first 15 new unit cases produced nine failures. The first 12 new offline integration cases produced six failures, including a harness issue. The new stress harness initially hit the five-step limit and later moved the button behind another widget, producing identical frames. The fixture now explicitly allows 12 waits and a stop, moves the button in a visible strip and asserts each batch changes the image. No queue limits, production deadlines or success criteria were relaxed. Four new Chrome cases initially failed. The later synthetic speech experiment, the deterministic fresh-audio test and two failed-request timing tests exposed additional gaps after this first round.

## Assessment traceability

The source is the supplied `Scogo_AI_Engineering_Internship_Assessment.pdf`, pages 1–5. The suggested libraries and illustrative 850 ms budget are guidance. The required challenge is continuous awareness, concurrent execution, a working demo and a same-model comparison.

| Requirement | Evidence and remaining risk |
|---|---|
| Perception, listening, inference and execution | [Concurrent scheduler](../src/skypulse/agents/concurrent.py), observer thread, independent voice task and serialized executor. [Session tests](../tests/integration/test_session.py) exercise provider startup, cancellation, stop and device failure. Sequential mode intentionally lacks continuous stale-screen protection. |
| Latest frame, change detection and versioned intent | [Buffer](../tests/unit/test_buffer.py), [change detection](../tests/unit/test_change.py), [intent](../tests/unit/test_intent.py) and [audit boundaries](../tests/unit/test_assessment.py). Includes cross-thread readers, a barrier for competing writers, virtual-time expiry, threshold checks and preview reads that leave overwrite counts intact. |
| Streaming and safety | [Schema](../tests/unit/test_models.py), [stream parser](../tests/unit/test_stream_parser.py) and [guard](../tests/unit/test_queue_and_guard.py). All character split points and truncated prefixes, duplicate JSON keys, unapproved apps, stale targets, duplicate clicks and sensitive confirmation are exercised. A valid completed command can be accepted before a later transport error. |
| Backpressure and fault isolation | [Concurrent tests](../tests/integration/test_concurrent.py) cover full queues, blocked producers, bounded in-flight requests, corrections during inference, providers ignoring cancellation, retries, timeouts, cancellation during dispatch and shutdown. Five fixed seeds drive 1,000 iterations. [New integration cases](../tests/integration/test_assessment.py) also verify a late old response after a newer dispatch and loss of acknowledgement after the desktop already acted. Unknown outcomes are never replayed automatically. |
| Browser end-to-end | [Local Chrome scenarios](../tests/integration/test_browser.py) verify trusted page events for click, input and save, scroll, moving Search, instruction reversal, Escape during typing and emergency stop. [Additional scenarios](../tests/integration/test_assessment_browser.py) cover sustained idle and hostile text. These are real browser operations limited to the local test page. |
| WebSocket and privacy | [Dashboard tests](../tests/integration/test_dashboard.py) exercise invalid origins, dropped connections, reconnection to the same action ID, last-tab shutdown, browser storage, start, pause and stop. No tracked secret environment file was found. A tracked-file pattern check found no matching common Gemini, Groq or OpenAI key signatures. It does not cover untracked secrets, history or every credential format. |
| Same provider, action schema and timing | A fake Gemini HTTP transport captured byte-identical URLs and bodies for both requests in a static Search trial across modes, including JPEG, prompt, response schema and model settings. [Timing tests](../tests/unit/test_state_and_trace.py) and interleaved request records check monotonic accounting. Live dashboard action latency starts at request creation, so it excludes speech and earlier capture. |
| User-facing demonstration and submission | [Setup](../README.md), [architecture](ARCHITECTURE.md), [dashboard](DASHBOARD.md) and demo scripts exist. This checkout has no configured Git remote or tracked submission video. GitHub publication and the video remain unverified. |

## Release risks

1. **Performance evidence remains incomplete.** The existing [mode demo](../benchmarks/results/mode_demo.jsonl) contains 21/21 successful mock tasks per mode and 5/7 successful Gemini tasks per mode. Those are historical results with a small sample and older code. Repeat paired trials on the final revision with matched inputs, settings and hardware. Report success and wrong-click counts, stale rejections, cancellation time, calls per minute, resource use, cost per success and p50/p95/p99 from actionable speech to first visible action and total completion.
2. **Authorization has a defined scope.** The hostile-screen test renders a conflicting instruction and simulates a model following it. It exercises the executor's defense. Live vision-model resistance to prompt injection remains unmeasured. Complex multi-step instructions remain model-dependent. Dynamic pages can change during the gap between the last check and input. The step cap and serial dispatch do not provide an explicit actions-per-second limit.
3. **Platform coverage is limited.** The raw screen tests use macOS capture and invalid selection checks. The executor is limited to Chrome and mocks. A human microphone, physical device loss, native app input and live network reliability require separate validation.

## Reproduction

Run from the repository root on macOS with Chrome, screen recording permission, the cached Moonshine English model and macOS speech synthesis. Browser tests require the production frontend build. The opt-in soak and voice measurements are separate from suite totals.

```bash
uv sync
npm --prefix dashboard ci
npm --prefix dashboard run check
npm --prefix dashboard run build
uv run pytest -q -ra --tb=short --junitxml=/tmp/skypulse-qa.xml
uv run ruff check
uv run ruff format --check
uv run mypy

QA_IDLE_SECONDS=300 uv run pytest -qs tests/integration/test_assessment_browser.py::test_idle_after_completed_instruction
uv run pytest -qs tests/integration/test_assessment.py::test_stop_real_capture_without_waiting_for_next_tick
SKYPULSE_MODEL_PROVIDER=mock SKYPULSE_SCREEN_PROVIDER=mock SKYPULSE_DESKTOP_PROVIDER=mock uv run python -m benchmarks.voice_to_action --rounds 2 --chunk-delay 0.05
```
