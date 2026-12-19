# SkyPulse AI: Implementation Plan

**Status:** finished on 19 December 2026. This is the original plan, kept to show how the work was organized. Items marked "Not done" were dropped or are still open. Results are in [PROGRESS.md](PROGRESS.md), [M0_RESULTS.md](M0_RESULTS.md) and [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md).
**Design reference:** [ARCHITECTURE.md](ARCHITECTURE.md)

## 1. Scope

**MVP:** start a listening session, speak a one-step English command, and the agent performs it in an allowed window. It rejects stale actions and obeys corrections. The same tasks run in sequential and concurrent modes.

**Actions:** click, type, press an allowlisted key, scroll.

**Not in the MVP:** listening outside an active session, multi-step autonomy, multiple monitors, dashboard, local vision model, Windows or Linux.

## 2. Assessment coverage

| Requirement | Milestone | Evidence |
|---|---|---|
| Sees the screen | M3 | Observe loop trace |
| Listens to voice | M3 | Partial and final transcripts |
| Performs actions | M2 | Test page events |
| Concurrent, decoupled loops | M3–M5 | Overlapping spans in the trace |
| Sub-second target | M6 | Benchmark report |
| Backpressure | M3 | Dropped-frame count; buffer never above 1 |
| Stale UI | M5 | UI-change scenario |
| Changing instructions | M5 | Reversal scenario |
| Inference cost | M4 | Zero calls on an idle screen |
| Same-model benchmark | M6 | Raw data and report |
| Repository and demo | M7 | GitHub link and video |

## 3. Milestones

Each milestone ends with a review, and its gate must pass before the next one starts.

### M0: Feasibility

Small throwaway scripts that answer the questions most likely to change the design.

- [x] Install Python 3.12 with `uv`
- [x] Create a Gemini API key. Not done: record its daily limit
- [x] Time Flash-Lite with a synthetic test-page screenshot. 15 calls instead of 20, because it was already far too slow
- [x] Compare image resolutions. All were too slow
- Not done: confirm `store=false`, since Groq replaced Gemini
- [x] Measure Moonshine's transcript delay with a synthetic voice. Not done: a human voice
- [x] Measure MSS capture time
- Not done: push-to-talk and global stop keys. Esc works inside the test page

**Gate**

| Result | Decision |
|---|---|
| First action p50 ≤ 700 ms and ≥ 90% of boxes hit the target | Use Flash-Lite |
| Too slow or inaccurate | Run the same test on Groq, within its 100-request daily cap |
| Both miss the latency figure | Continue with the better one, rely on speculation, and report the result honestly |
| Daily quota below about 400 calls | Spread the benchmark over several days, or approve a small paid budget |

### M1: Foundation

- [x] Project skeleton, lockfile, configuration
- Not done: CI
- [x] Data models
- [x] JSONL trace
- [x] Test page with buttons, text field, controlled layout changes and event reporting
- Not done: `skypulse doctor`
- [x] Stop latch
- Not done: global stop key and corner fail-safe, since the agent controls only its own Chrome window

**Gate:** `doctor` detects each missing permission, and the stop key blocks a scripted action. Safety comes before any model-controlled click.

### M2: Sequential baseline

- [x] Capture, infer, wait, execute, observe, repeat
- [x] Record and transcribe
- [x] Shared prompt, schema, model client, policy and executor
- [x] Timestamps at every stage
- Not done: native macOS input. The agent acts only in the test page

**Gate:** at least 9 of 10 click commands and 9 of 10 type commands succeed on the test page. Every trial produces a complete trace.

### M3: Concurrent perception

- [x] Capture thread, change detection and latest-frame slot
- [x] Streaming speech and the intent store
- [x] Coalesced wake-ups

**Gate:** with a slow fake model, the frame buffer never exceeds 1 and memory stays flat for 5 minutes. Event-loop delay p95 stays under 20 ms. Speech keeps updating while the fake model is busy.

### M4: Streaming inference

- [x] Incremental parser
- [x] Event-driven inference with bounded requests in flight
- [x] Speculation with the commit rule
- [x] `429` handling, and call and cost limits in the benchmark

**Gate:** the parser gives identical results when the response is split at every character. No uncommitted action executes. A 5-minute idle run makes zero model calls.

### M5: Safe execution

- [x] Bounded queue and version checks
- [x] Target-patch guard with limited re-inference
- [x] Cancellation, queue draining and interruptible typing
- [x] Confirmation for sensitive actions

**Gate:** zero stale or superseded actions across 1,000 randomized timing runs with fakes. Change detected to queue cleared takes under 100 ms at p95.

### M6: Benchmark and optimization

- [x] Recorded commands with annotated speech end
- [x] Paired, randomized runner that can pause and resume across quota days
- [x] Pilot run (done), then fix the largest bottleneck
- [x] Final benchmark with the simulated model. Not done: a live run of the optimized version
- Not done: ablation of the final version without speculation
- [x] `docs/BENCHMARK_REPORT.md` with results, failures and limitations

**Originally planned trials per mode**

The [completed study](BENCHMARK_REPORT.md) used a smaller live pilot and a 190-trial simulated comparison. The original targets below remain a plan for a larger live evaluation.

| Scenario | Trials |
|---|---|
| Simple click | 50 |
| Simple type | 50 |
| UI change during inference | 30 |
| Instruction reversal | 30 |
| Idle screen | 3 runs of 5 minutes |

That is 320 action trials across both modes, plus retries, speculative calls and the ablation.

If quota is short, reduce the ablation first, then the trials equally in both modes. Report the reduced count, and drop the p99 figure if fewer than 100 simple trials remain.

**Gate:** the report can be regenerated from raw data with one command.

### M7: Demo and submission

- [x] README: setup, architecture, trade-offs, safety, results, limitations
- [x] Clean source copy with a new Python environment and npm install
- [x] Check the repository history for keys and private screenshots
- [x] Record the demo
- [x] Publish to GitHub

**Demo sequence**

1. Simple click with live timings
2. Typing into a field
3. A button that moves during inference: rejected, then retried
4. "Click Save, no, Cancel"
5. Emergency stop
6. Sequential and concurrent results side by side

## 4. Final acceptance criteria

These are targets. Actual results will be reported even if they fall short.

| Metric | Target |
|---|---|
| Instruction-to-action p50, simple commands | < 1.0 s |
| Instruction-to-action p95, simple commands | < 1.5 s |
| Simple task success | ≥ 90% |
| Old-intent actions executed after the change is detected | 0 |
| Actions executed when the target changed before the final check | 0 |
| Cancellation p95 | < 100 ms |
| Frame buffer depth | ≤ 1 |
| Model calls on an idle screen | 0 |
| Unit and integration tests | Pass without a key, microphone or display |

## 5. Main risks

| Risk | Early signal | Response |
|---|---|---|
| Free model is too slow | M0 timings | Lower image resolution, tighter crop, speculation, Groq |
| Free quota is too small | AI Studio limits | Multi-day benchmark or small paid budget |
| Clicks miss small targets | M0 accuracy | Higher resolution; larger controls on the test page, stated openly |
| Speech errors | M0 voice test | Shorter commands, or sherpa-onnx |
| MSS fails on this macOS version | Blank or slow frames | ScreenCaptureKit adapter |
| Stale guard rejects too much | M5 logs | Tune the threshold on pilot data only |
| Laptop heats up and skews results | Drift across trials | Plugged in, paired random order, pauses |

## 6. If time runs short

**Cut in this order:** scroll, ablation, sherpa-onnx or Groq adapters, terminal polish.

**Never cut:** the sequential baseline, version and stale checks, emergency stop, raw benchmark data, README and demo video.

## 7. What changed from the plan

- **Model:** Groq became the main model because Gemini's free tier was too slow.
- **Listening:** the agent listens throughout a session instead of using push-to-talk. A quiet period after speech replaces the key release.
- **Dashboard:** added, although the plan left it out.
- **Trial counts:** 18 live and 190 simulated trials, fewer live ones than planned.
