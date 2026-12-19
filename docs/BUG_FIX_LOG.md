# SkyPulse reliability review

19 December 2026 · Base revision `6051e13` · macOS arm64 · Python 3.12.16

## Evidence and scope

The previous [assessment run](TEST_REPORT.md) passed 427 tests. The pytest failure cache was empty at the start of this review. No standalone runtime log files were available, and polling the running dashboard server produced no new log messages. The historical JSONL traces and the new test failures provide the runtime evidence below.

- [Baseline runs](../benchmarks/results/baseline_demo.jsonl) recorded seven HTTP 503 failures in 14 runs. A correct page state and successful agent completion are separate outcomes.
- [Integration checks](../benchmarks/results/integration_checks.jsonl) recorded seven successful mock runs and six successful Gemini runs in nine attempts including retries. In the [event trace](../benchmarks/results/integration_events.jsonl), the expired Search request took 16.131 seconds from request start to the first command. It exceeded the 10-second intent lifetime. The executor rejected it before dispatch. Two other attempts ended with HTTP 503. The trace contains four failed request events, including retries.
- [Session traces](../benchmarks/results/session_trace.jsonl) also contain stale and superseded proposals. Rejecting those proposals is expected. Existing gated-provider tests replay slow responses, corrections, 503 retries and cancellation-resistant streams. Neither the intent lifetime nor the retry budget was increased.

**Reproduction before production edits.** The new offline cases produced 22 failures in 4.91 seconds. The local Chrome wrong-field check failed separately in 1.25 seconds. The mock desktop actually recorded `AshaAsha` in both modes. A cancellation-resistant executor received a second dispatch. These tests used local fixtures, no API credentials and no native keyboard or mouse input.

## Changes and regression evidence

Test names below omit the common `test_` prefix. Links identify the affected code. The [unit reproductions](../tests/unit/test_reliability.py) cover the first eight rows.

| Issue and reproduction | Root cause and repair | Regression |
|---|---|---|
| A waiter stayed blocked after cancellation or completion during an audio hold. | [IntentStore.wait_clear](../src/skypulse/perception/intent.py) checked only the version. A terminal intent retained the same version. Exit with `SupersededError` when its status leaves the active set. | `wait_clear_ends_when_held_intent_retires` exercises both terminal states. |
| A stable draft lost its final update. Repeating the same instruction under a new utterance ID left it unclaimable. | [IntentStore.apply](../src/skypulse/perception/intent.py) coalesced the new final into the abandoned draft. Retire only unfinished drafts when a newer utterance begins. Keep coalescing already committed repeats. | `lost_final_cannot_strand_a_repeated_instruction` checks ownership and claim. |
| 500 partial utterances left 500 timing entries. Late finals could replace displayed text or duplicate a timing. | [VoiceListener._handle](../src/skypulse/perception/listener.py) kept every start until its final and updated the display independently of the store. Retain only the newest start and ignore older or finalized IDs. | `listener_forgets_abandoned_partials_and_ignores_late_finals` checks the bound, display and final count. |
| Empty audio bypassed the duration limit. A 200 ms block survived a 100 ms limit. | [AudioBuffer.put](../src/skypulse/perception/audio.py) always appended after clearing. Ignore empty callbacks, discard oversized blocks and preserve the discontinuity for the next valid block. | `bad_pcm_cannot_escape_buffer_budget` sends 100 callbacks in each case. |
| Starting or aborting a PortAudio stream could leak the device handle. | [Microphone](../src/skypulse/perception/microphone.py) assigned the handle only after start and skipped close on abort failure. Close locally on failed start and in a finally block on release. | `failed_portaudio_lifecycle_closes_stream` injects each failure and checks exactly one close. |
| A stalled Moonshine feed blocked recognition and queued cleanup behind itself. | [MoonshineSpeech](../src/skypulse/providers/moonshine.py) had no worker deadlines. Limit native operations to 5 seconds and first load to 120 seconds. Retire a stalled worker, schedule cleanup on that same thread and reject restart while it drains. Waiting for audio consumes no recognition budget. | `stalled_speech_worker_does_not_block_close` shortens the deadline, gates native work, checks restart refusal and observes eventual cleanup. |
| Backspace could be sent after visible focus moved between fields. | [still_valid](../src/skypulse/execution/guard.py) treated all commands without boxes like scrolling. A key now needs unchanged image dimensions and pixels in the same window. | `key_action_rejects_visible_focus_change` checks both unchanged and changed focus. |
| Browser frame age omitted screenshot and PNG decode time. Decode occupied the event loop. | [BrowserScreen.capture](../src/skypulse/providers/browser/session.py) defaulted the timestamp at frame construction. Record the monotonic capture start before calling Playwright and decode the PNG in a thread. | `browser_frame_age_includes_screenshot_and_decode_is_off_loop` checks timestamp ordering and thread identity. |
| A Name command aimed at Query or the background passed preflight. | [Browser](../src/skypulse/providers/browser/session.py) and [mock](../src/skypulse/providers/mock/providers.py) hit tests only recognized buttons. Check the normalized box centre against an enabled input and its [trusted demo labels](../src/skypulse/execution/policy.py). | Unit `typing_preflight_rejects_wrong_field_and_background` and Chrome [`mislabeled_field_cannot_receive_text`](../tests/integration/test_assessment_browser.py) check rejection and a valid alias. |
| Two identical typing steps appended the same text twice. | [Shared policy](../src/skypulse/execution/policy.py) only checked clicks. Both [sequential](../src/skypulse/agents/sequential.py) and [concurrent](../src/skypulse/agents/concurrent.py) agents now reject consecutive identical insertions into the same target within one instruction. | [`replayed_type_command_is_not_applied_twice`](../tests/integration/test_reliability.py) checks the final field value and failure status in both modes. |
| Valid JSON with invalid streaming metadata leaked Python type errors or non-text chunks. | [GeminiModel.stream](../src/skypulse/providers/gemini.py) trusted nested candidate and part shapes. Validate the entire selected candidate before yielding text and raise a sanitized model error. The command parser still requires a complete document. | [`malformed_stream_envelope_fails_privately`](../tests/unit/test_gemini.py) covers five malformed envelopes through an HTTP mock transport. |
| A self-cancelling provider cancelled the sequential caller. | [run_guarded](../src/skypulse/state.py) read a cancelled child result directly. Translate child cancellation into a provider error. Preserve caller cancellation and emergency-stop precedence. | [`provider_self_cancellation_is_a_failed_run`](../tests/integration/test_sequential.py) cancels mid-document and verifies zero input. |
| A timed-out desktop ignored cancellation and the next sequential run overlapped it. | [run_guarded](../src/skypulse/state.py) abandoned the task after one second without inhibiting dispatch. [Sequential dispatch](../src/skypulse/agents/sequential.py) now requests a latched stop for stuck input, records interrupted actions and consumes late task failures. | [`unresponsive_dispatch_blocks_a_second_run`](../tests/integration/test_sequential.py) verifies one dispatch and a stopped second run. |
| Sequential JPEG preparation blocked the event loop. | [SequentialAgent._loop](../src/skypulse/agents/sequential.py) called the encoder inline. Run the same request builder in a thread under the capture deadline and stop guard. The stages remain sequential. | [`sequential_encoding_does_not_block_the_loop`](../tests/integration/test_sequential.py) checks thread identity and normal completion. |

## Verification after fixes

**450 passed, 0 failed, 0 errors, 0 skipped in 101.18 seconds.** The JUnit report contained 260 unit and 190 integration cases, including all 23 new cases. No existing assertions were relaxed.

| Check | Result |
|---|---|
| Focused offline run including cancellation, parsing, timing, coordinate conversion and streaming | 204 passed, 4 environment-specific tests deselected, 8.17 seconds |
| Isolated Chrome wrong-field regression | 1 passed in 0.97 seconds |
| Full run, unit and offline integration cases | 417 passed |
| Full run, isolated Chrome including dashboard and WebSocket checks | 21 passed |
| Full run, local Moonshine with synthetic audio or noise | 6 passed |
| Full run, local Moonshine with synthetic audio and Chrome | 2 passed |
| Full run, macOS screen capture and invalid-selection checks | 4 passed |
| Static checks | Ruff lint and format, strict mypy across 86 files, TypeScript, Prettier, Vite production build and Git whitespace check passed |

The focused checks overlap the full run. The four deselected cases were included in the full run. The coordinate tests covered negative display origins, Retina scaling and resizing. No conversion error was reproduced. The wrong-field defect involved target identity at valid coordinates.

After the full run, the existing idle dashboard shut down cleanly. Startup logs confirmed the local backend loaded mock providers. Two consecutive loopback WebSocket connections each returned an idle state without starting an agent.

Reproduce the full checks with the dashboard built first. The XML output is local and excluded from the changes.

```sh
npm --prefix dashboard run check
npm --prefix dashboard run build
.venv/bin/ruff check
.venv/bin/ruff format --check src tests benchmarks
.venv/bin/mypy
.venv/bin/python -m pytest -q -ra --tb=short --junitxml=/private/tmp/skypulse-reliability.xml
git diff --check
```

## Remaining limits

- No live Gemini calls were made in this review. Service availability and long real-model response times remain unresolved. No latency improvement is inferred from mock results.
- The native worker deadline bounds the asynchronous caller. Python cannot forcibly interrupt a wedged native thread. Permanent native stalls can still delay process exit. Microphone failure tests use simulated PortAudio errors. Physical device removal and live human speech remain unverified.
- Key validation conservatively rejects unrelated visible changes. Invisible focus changes or a change between the last check and OS delivery can still escape a visual guard. The sequential baseline has no continuous observer. The trusted field aliases apply to the controlled demo only.
- Consecutive identical typing into one field is treated as a replay. A fresh instruction may repeat it. An unknown desktop outcome cannot be rolled back. The stop latch prevents further dispatch in that session.

## Follow-up on c66420d · 19 December 2026

| Reproduction and cause | Change and verification |
|---|---|
| The historical replay dispatched Save before 9 of 10 late corrections in concurrent mode. The ordinary quiet timer could expire before a late final arrived. | `perception/listener.py` re-arms a longer hold for Save and sensitive finals before yielding. `test_save_final_keeps_room_for_a_late_correction` covers the expired timer and superseded claim. |
| A loud sample 50 ms after Save replaced the 1.10 s hold with a 650 ms timer. The new test measured a deadline 400 ms earlier. | Preserve the later deadline in `_hold_until`. See `test_short_noise_burst_cannot_shorten_save_hold`. |
| Multiple stable revisions of one utterance each started speculative work. | `agents/concurrent.py` remembers the utterance that spent the draft allowance. `test_revised_drafts_share_one_speculation_but_final_can_run` checks cancellation and final progress. |
| Extra model calls advanced a shared random sequence so later tasks drew different delays across modes. | `benchmarks/replay.py` keys delays by seed, round, scenario and completed actions. Seven tests in `test_replay.py` cover step selection and compatible resumes. |
| The new AppKit test denied (128, 252) and accepted its vertical mirror (128, 108). The flipped view passed local coordinates to a parent-space hit test. | `NativeDemo.swift` converts to parent coordinates. The mirrored point is rejected and both modes click the correct button. |

See [measured outcomes](FOLLOW_UP.md) and the [suite results](TEST_REPORT.md).

## Hosted timing regression check · 19 December 2026

[GitHub Actions](https://github.com/anjali-kumari-debug/SkyPulse-AI/actions/runs/50496718696) ran commit `2694a19` twice. Both runs failed only `test_slightly_late_captures_do_not_halve_the_rate`, at 13.53 and 14.35 FPS. The test passed on the local Mac. The hosted logs do not isolate the source of the additional elapsed time.

The fixture treated a 35 ms OS sleep as a fixed capture duration. A longer sleep or thread descheduling could fail its 20 FPS threshold even when the observer added no delay. The revised fixture advances a virtual clock through capture and every requested wait. It requires exactly 45 captures at 1,000/35 FPS with zero added waits. A local negative control rounded fractional missed slots up and tripped the new assertion. The real-time 30 FPS producer stress test and production scheduler remain unchanged.
