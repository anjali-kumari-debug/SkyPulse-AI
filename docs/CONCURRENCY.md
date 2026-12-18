# Concurrent Inference Engine

Observes, listens, infers and executes at the same time. It uses the same model provider, prompt, action schema, image settings and safety policy as the [sequential baseline](BASELINE.md).

```bash
# Typed instruction
uv run skypulse run "click the search button" --mode concurrent --app testapp --model mock --live

# Spoken instructions, until Ctrl+C
uv run skypulse voice --app testapp --model mock --live
```

Without `--live`, nothing is performed.

## Structure

```mermaid
flowchart LR
    S[Screen] --> O[Observe<br/>own thread] --> F[(Latest frame<br/>1)]
    M[Microphone] --> L[Listen<br/>own thread] --> I[(Intent store<br/>current only)]
    I -->|change| P[Infer]
    F --> P
    P <-->|stream, max 2| G[Model]
    P -->|complete command| Q[(Action queue<br/>4)]
    Q --> E[Execute<br/>one at a time]
    I -->|claim| E
    E --> D[Desktop]
    E -->|result| P
```

| Task | Waits for | Code |
|---|---|---|
| Observe | The next capture slot | `perception/observer.py` |
| Listen | Audio | `perception/listener.py` |
| Infer | An intent change, an action result or a new frame | `agents/concurrent.py` |
| Execute | The action queue | `execution/executor.py` |
| Watch screen, watch stop | A lost screen, an emergency stop | `agents/concurrent.py` |

## When the model is called

| Event | Model call? |
|---|---|
| The screen changes and there is no instruction | No |
| An instruction is stable or final | Start one task per version. With speculation disabled, wait for final text |
| An action finished | Ask for the next step using the latest frame. If nothing changes during the settling interval, reuse the unchanged frame |
| The model said "wait" | Only once the screen changes. Gives up after 5 s |
| The target moved before the action | Wait for a newer frame. Fail on capture timeout if no replacement arrives |
| Temporary error or invalid answer | Yes, after a short delay |
| Nothing changed | No |

Each step asks at most 3 times (1 + `MODEL_RETRIES`), and each instruction has at most 5 steps. Several changes at once cause one call, because the engine always reads the *current* intent and frame rather than a list of events.

## State transitions

**Intent** (one per version)

```mermaid
stateDiagram-v2
    [*] --> partial: speech
    [*] --> committed: typed
    partial --> stable: unchanged for 200 ms
    partial --> committed: user paused
    stable --> committed: user paused
    committed --> executing: claimed by the executor
    executing --> done
    committed --> done: nothing to do, or failed
    partial --> cancelled
    stable --> cancelled
    committed --> cancelled: corrected or expired
    executing --> cancelled: corrected
```

A changed meaning creates a *new version*, and the old one never becomes active again.
Cancelling a typed `run()` task withdraws only the version that call submitted. A newer
spoken or typed instruction survives cancellation of the original caller.

The observer publishes changes to the app, window and geometry even when pixels match.
The scheduler obtains a request slot before selecting a frame. If the observer publishes
a newer frame or the transcript changes during JPEG encoding, the scheduler rebuilds
the request from the latest pair within the capture deadline.

**Proposed action**

```mermaid
stateDiagram-v2
    [*] --> queued: complete, valid command
    queued --> held: not final, or user speaking
    held --> checking: claimed
    queued --> checking: claimed
    checking --> sent: all checks passed
    checking --> held: user began speaking
    checking --> stale: target changed
    queued --> superseded
    held --> superseded
    held --> expired: after 3 s
    checking --> superseded
    sent --> executed
    sent --> unknown: timeout, error or interruption
    stale --> [*]: ask again
    expired --> [*]: ask again when quiet
    unknown --> [*]: never repeated
```

## Guarantees

| Guarantee | How |
|---|---|
| **No action starts for an outdated instruction** | The last steps before acting are the stop check, `claim(version)` and the desktop call, with no `await` between them, so no other task can run in between. `claim` also takes the store's lock |
| **No action starts from unfinished speech** | `claim` refuses anything not committed, and everything while the user is speaking |
| **No incomplete command is executed** | The outer JSON object and its actions array must both close. The shared parser validates exactly one action and rejects duplicate fields |
| **No duplicates** | Each version is pursued once. The executor remembers the newest (version, step) it sent and refuses anything not newer |
| **Actions never overlap** | One executor. If a desktop call ignores cancellation past the cleanup deadline, the emergency stop blocks further dispatch |
| **No blind retries** | If an action was sent but not confirmed, it is `unknown` and the instruction ends |
| **Late answers are harmless** | Each answer goes to a private future. Cancelling the instruction closes it, so a provider that ignores cancellation is talking to nobody |
| **Bounded work** | 1 frame, about 2 s of audio, 1 intent, 2 model requests, 4 actions and 5,000 timing events |
| **The target is still there** | A fresh capture is compared with the area the model saw. Changes elsewhere are ignored |

**Request limit.** Normally one request is active. A second slot lets a new instruction start while an old request is still closing. The scheduler has its own timeout so a provider that ignores cancellation cannot keep the instruction waiting. Such a provider retains its slot until it exits. If both slots remain busy, new work times out.

**Queue saturation.** Producers wait for space. The queue remembers the highest discarded version so a blocked producer cannot reinsert obsolete work when a correction frees space.

**Streaming boundary.** The parser tracks strings, escapes and nesting across chunks. It never fills in missing delimiters. A complete JSON document can be used while the transport is still open. An error or extra data arriving in a later chunk cannot undo the action or cause it to be sent again.

**Limits**

- The screen can still change in the few milliseconds between the final capture and the click. Nothing on macOS makes that atomic.
- An action already sent cannot be undone. A correction interrupts long typing, but text already typed stays.
- The guard sees pixels, not meaning. A different button that looks the same would pass.
- The model can ask for an unnecessary extra action. Each one is a new step, so it is not treated as a duplicate.

## Failures and shutdown

| Failure | Effect |
|---|---|
| Model error, timeout or bad answer | That instruction fails. The next one works |
| Desktop error | Same |
| Screen lost | The session ends with a reason |
| Microphone lost | Pending work is cancelled, and a voice session ends |
| Emergency stop | Requests are cancelled, the current action is interrupted and inputs are released. Final for the session |

Shutdown cancels the intent first, so nothing new can be claimed. It then stops the tasks, empties the queue and releases inputs.

Temporary errors (HTTP 5xx or network) and invalid answers are retried after 0.25 s, then 0.5 s. Quota errors and timeouts are not retried. **The baseline never retries**, so set `SKYPULSE_MODEL_RETRIES=0` when comparing speed or reliability fairly. That also turns off looking again for a moved target.

## Timing events

Every proposed action carries a request ID, action ID, intent version, frame ID, step, attempt, creation time and expiry. `--trace FILE` writes these events, without any instruction text:

`intent_ready` → `request_started` → `first_chunk` → `first_command` → `action_queued` → `action_started` → `action_finished` → `intent_finished`

Others are `response_completed`, `request_cancelled`, `request_discarded`, `request_failed`, `action_rejected` and `action_interrupted`.

## Measured so far

18 December 2026, MacBook Air (Apple M5, 16 GB, macOS 26.5). These preliminary measurements predate the stricter JSON completion check. Rerun the benchmark before using them to describe current performance.

**Simulated model** (50 ms per chunk, headless Chrome, 3 rounds). Both modes completed all 21 runs. Values are medians.

| Task | First action, sequential → concurrent | Whole task, sequential → concurrent |
|---|---|---|
| Click | 455 → 433 ms | 929 → 790 ms |
| Type | 512 → 487 ms | 981 → 687 ms |
| Two steps | 507 → 484 ms | 1,676 → 1,156 ms |
| Scroll | 297 → 286 ms | 775 → 487 ms |

For a typed instruction the first action is only slightly faster, because nearly all the wait is the model. The larger gain is between steps.

**Voice to action** (synthetic voice, real recognizer, same simulated model, mock desktop, 10 runs each)

| | Correct | Speech end to action, p50 / p95 |
|---|---|---|
| Without speculation | 10/10 | 795 / 827 ms |
| With speculation | 10/10 | 713 / 766 ms |

**Gemini free tier** (1 round per mode). Each mode completed 5 of 7 tasks. When the button moved, sequential first clicked an empty area, while concurrent rejected the stale click and then clicked correctly. In both modes, the model kept repeating the action in the "click save no cancel" and "press tab" tasks. Response times varied from about 1 to 13 s, so one round says nothing about which mode is faster.

Reproduce with `benchmarks/baseline_demo.py --mode ...` and `benchmarks/voice_to_action.py`.

**Long run:** 600 instructions in one session left 2 frames and 5 tasks alive, and memory levelled off at 59 MB.

## Tests

The tests control when each model chunk, action and word arrives. They cover corrections at every stage, late answers from a provider that ignores cancellation, a full queue, responses split or cut at every character, errors, and stopping at any moment. A randomized test runs 1,000 instructions with fixed seeds and checks that no outdated, duplicate or overlapping action occurs.
