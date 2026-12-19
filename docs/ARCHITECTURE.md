# SkyPulse AI: Architecture

SkyPulse AI is a voice-controlled computer-use agent for macOS. It targets under one second from the end of a spoken instruction to the first action.

The sequential and concurrent engines work on the controlled browser test app. See [PROGRESS.md](PROGRESS.md) for outstanding work and [CONCURRENCY.md](CONCURRENCY.md) for current runtime behavior.
**Provider facts checked:** 18 December 2026, against official documentation ([sources](#17-sources)).
**Companion document:** [PLAN.md](PLAN.md) covers milestones and acceptance gates.

Labels used in this document:

- **Verified**: stated in official documentation or package source.
- **To measure**: a design assumption that Milestone 0 must test.

## 1. Overview

One Python process runs in one of two modes:

| | Sequential (baseline) | Concurrent (optimized) |
|---|---|---|
| Speech-to-text | Waits for final transcript before starting a step | Runs while the user speaks |
| Screen | Captured after the transcript is ready | Latest frame is already in memory |
| Inference | Waits for the complete response | Streams; may start before speech ends |
| Execution | After the complete response | On the first complete, valid action |
| Screen changes during inference | Not noticed | Target rechecked; stale action rejected |
| User changes their mind | Rechecks voice intent before dispatch | Cancels inference and queued actions |

Both modes share the model provider, prompt, action schema, image settings, desktop provider and app approval policy. Concurrent mode adds freshness checks, cancellation and limited retries.

**What concurrency can and cannot do.** It does not make the model respond faster. It moves work out of the period when the user is waiting. If the model alone takes over a second, the target will only be met when inference starts before speech ends.

### 1.1 Session lifecycle

`agent_session()` in [session.py](../src/skypulse/session.py) is the context manager used by both CLI modes. It starts providers once, sets up the selected engine, then starts audio for voice sessions. The concurrent engine observes, listens, infers and executes independently. The sequential engine takes a committed transcript and runs one step at a time. It checks the voice version again before sending input.

Clean end of recorded audio lets a committed instruction finish. A failed microphone cancels pending work and surfaces the device error. Ctrl+C and the test window's Esc signal the shared stop latch. The context manager unwinds the supervisor, listener, engine, observer and providers in reverse startup order, including on cancellation or failure during setup.

The orchestrator watches the stop latch from the start of provider initialization. If a stop arrives while a provider, observer or audio device is starting, the orchestrator cancels and joins the startup task before unwinding acquired resources. A caller cancelling the session receives `CancelledError`. An emergency stop during startup raises `EmergencyStopError` with the stop reason.

### 1.2 High-level architecture

```mermaid
flowchart TB
    MIC[Microphone] --> LISTEN
    SESSION[Session orchestrator] --> LISTEN
    SCREEN[Allowed window] --> OBSERVE

    subgraph PROCESS[Single Python process]
        OBSERVE[Observe loop<br/>capture, diff, replace]
        LISTEN[Listen loop<br/>streaming speech-to-text]
        FRAME[(Latest-frame slot<br/>capacity 1)]
        INTENT[(Intent store<br/>current version)]
        INFER[Infer loop<br/>stream, parse, validate]
        QUEUE[(Action queue<br/>capacity 4)]
        EXECUTE[Execute loop<br/>guard, then act]
        STOP{{Emergency stop}}
        TRACE[(JSONL trace)]
    end

    OBSERVE --> FRAME --> INFER
    LISTEN --> INTENT --> INFER
    INFER <--> MODEL[Cloud vision model]
    INFER --> QUEUE --> EXECUTE
    INTENT -. version check .-> EXECUTE
    FRAME -. source patch .-> EXECUTE
    EXECUTE -. stale: request retry .-> INFER
    STOP -. cancels .-> INFER
    STOP -. blocks .-> EXECUTE
    EXECUTE --> MAC[Controlled Chrome window]
    OBSERVE & LISTEN & INFER & EXECUTE -.-> TRACE
```

## 2. Data flow and sequences

### 2.1 Data flow

```mermaid
flowchart LR
    A[Raw pixels] --> B[Thumbnail diff]
    B -->|unchanged| X[Discard]
    B -->|changed| C[Frame with ID]
    D[Audio chunks] --> E[Partial transcript]
    E --> F[Intent with version]
    C --> G[Model request]
    F --> G
    G --> H[JSON chunks]
    H --> I[Complete action]
    I --> J{Schema, bounds<br/>and policy valid?}
    J -->|no| R[Reject and log]
    J -->|yes| K[Bounded queue]
    K --> L{Intent committed<br/>and current?}
    L -->|superseded| R
    L -->|yes| M{Target unchanged?}
    M -->|no| N[Reject and re-infer]
    M -->|yes| O[Execute]
```

### 2.2 Sequential baseline

```mermaid
sequenceDiagram
    actor U as User
    participant A as Agent
    participant M as Model
    participant D as Desktop
    U->>A: Speaks, then pauses
    A->>A: Wait for final transcript
    A->>D: Capture the screen
    A->>M: Send image and instruction
    Note over A: Wait for complete response before dispatch
    M-->>A: Complete response
    A->>A: Validate schema, bounds and policy
    A->>D: Execute
```

### 2.3 Concurrent, normal case

```mermaid
sequenceDiagram
    actor U as User
    participant L as Listen
    participant O as Observe
    participant I as Infer
    participant E as Execute
    participant M as Model
    par Continuous perception
        O->>O: Replace latest frame on change
    and
        U->>L: "Click the Search button"
        L->>I: Stable partial, version 7
    end
    I->>M: Speculative request (v7, frame 120)
    M-->>I: JSON stream
    I->>E: Queue action (v7, frame 120)
    Note over E: Held: v7 is not committed
    U->>L: Pauses
    L->>E: Final text matches, so v7 is committed
    E->>E: Check version and target patch
    E->>E: Execute click
```

### 2.4 Intent change and stale screen

```mermaid
sequenceDiagram
    actor U as User
    participant L as Listen
    participant I as Infer
    participant E as Execute
    participant D as Desktop
    U->>L: "Click Save..."
    L->>I: Version 8, speculative
    U->>L: "...actually click Cancel"
    L->>I: Version 9
    I->>I: Cancel v8 request
    I->>E: Drain v8 actions
    U->>L: Pauses, v9 committed
    I->>E: Click Cancel (v9, frame 200)
    D->>D: Layout shifts
    E->>D: Capture target area
    E->>E: Patch differs, so reject
    E->>I: Re-infer v9 with a new frame
    I->>E: Click Cancel (v9, frame 204)
    E->>D: Patch matches, so execute
```

## 3. Technology choices

### 3.1 Vision model

The project uses free API tiers, which makes quota and data policy architectural constraints.

| | **Gemini 3.5 Flash-Lite** (primary candidate) | **Groq Qwen 3.8 27B** (fallback candidate) |
|---|---|---|
| Free access | Verified: input and output free of charge | Verified: free plan exists |
| Published free limits | Not published; visible in AI Studio per project | 10 requests/min, 100/day, 8K tokens/min, 200K/day |
| Image cost | 280 / 560 / 1,120 / 2,240 tokens by resolution | 2,048 tokens per image |
| Structured output while streaming | Verified for Gemini structured outputs | **Not supported together**; use streaming tool calls |
| Thinking | Defaults to `minimal` | Can be disabled with `reasoning_effort: none` |
| Data use | Free-tier content is used to improve products and **may be read by human reviewers** | Inference data not retained by default; logs may be kept up to 30 days |
| Stability | Stable; released July 2026 | Preview: may be discontinued at short notice |

**Recommendation: Gemini 3.5 Flash-Lite**, subject to Milestone 0. It can stream schema-shaped JSON, has adjustable image cost, and defaults to minimal thinking.

Groq's limits are tight for this project. One image plus a prompt is about 2,500 tokens, so 8K tokens/min allows about three calls a minute. The 100-request daily cap would spread the benchmark over several days.

The Groq figures come from its rate-limit table. The page is ambiguous about which plan the table covers, but its models page lists 1K requests/min for this model on the Developer plan, so we read the lower figures as the Free plan. Both providers' live limits must be confirmed in their consoles.

**Gemini's free tier must not receive personal information.** Its terms say so explicitly. [Section 12](#12-security-privacy-and-emergency-stop) covers the controls.

**Paid fallback.** Flash-Lite's paid tier costs $0.30 per million input tokens and $2.50 per million output tokens, and its content is not used to improve products. At roughly 1,500 input and 60 output tokens, a call costs about $0.0006, so 500 calls cost about $0.30.

### 3.2 Other components

| Need | Choice | Why | Alternatives |
|---|---|---|---|
| Runtime | Python 3.12, `asyncio` | Good libraries; structured cancellation with `TaskGroup` | Swift: best macOS APIs, slower to build |
| Packages | `uv` with a lockfile | Reproducible setup | `pip` and `venv` |
| Screen capture | MSS 10.2 | Simple, and returns images in screen points, avoiding Retina scaling | ScreenCaptureKit through PyObjC |
| Change detection | NumPy, with Pillow for resize and JPEG | Fast enough on thumbnails; smaller than OpenCV | OpenCV; perceptual hashing |
| Speech-to-text | Moonshine Voice, local | MIT licence, streaming events, native Apple Silicon wheel, no API quota | sherpa-onnx; Groq Whisper (batch, uses quota) |
| Audio input | `sounddevice` | Small callback API | PyAudio |
| Input control | PyAutoGUI with `PAUSE = 0` | Simple; built-in corner fail-safe | Direct Quartz events |
| Global keys | `pynput` | Push-to-talk and stop key | Quartz event tap |
| Validation | Pydantic v2 | One definition gives both schema and validation | `jsonschema` |
| Tests | Pytest | Standard | `unittest` |
| Observability | JSONL timings, terminal status and React dashboard | Bounded live telemetry and recorded comparisons | Native desktop monitoring |

**Known risks in these choices**

- **MSS uses `CGWindowListCreateImage`** (verified in its source), which Apple deprecated in macOS 14. A developer report says it returns grey images on macOS 27 betas. This Mac runs 26.5, where it must be tested. Capture sits behind an interface so ScreenCaptureKit can replace it.
- **PyAutoGUI pauses 100 ms after every call by default** (verified). Leaving the default would waste a tenth of the budget.
- **System Python is 3.9.6**, but `google-genai` and current PyObjC need 3.11 or later. Setup must install a newer Python.

**Deliberately excluded:** LangChain, message brokers, databases, Docker, WebRTC and microservices. Everything runs in one process on one machine, so they would add latency or complexity without solving a problem here.

FastAPI serves health checks, the built React [dashboard](DASHBOARD.md) and a local WebSocket at `/ws`. One dashboard session owns an isolated agent and publishes bounded snapshots. The four loops still communicate in memory. Preview encoding runs off the event loop and does not trigger capture or inference.

## 4. Repository structure

```text
skypulse-ai/
├── README.md
├── pyproject.toml
├── uv.lock
├── .env.example              # Key names only, never values
├── docs/
├── src/skypulse/
│   ├── __main__.py           # Entry point
│   ├── app.py                # FastAPI health and control
│   ├── config.py             # All settings and defaults
│   ├── log.py                # Structured logging
│   ├── models.py             # Frame, Intent, Action
│   ├── providers/
│   │   ├── base.py           # Screen, speech, model, desktop interfaces
│   │   ├── registry.py       # Selects providers from configuration
│   │   ├── mock/             # Safe providers and in-memory desktop
│   │   └── ...               # gemini.py, browser/ (test app); moonshine.py; planned: pyautogui
│   ├── perception/           # source.py, change.py, buffer.py, observer.py, audio.py, microphone.py, listener.py, interpret.py, intent.py
│   ├── state.py              # StopLatch
│   ├── trace.py              # Monotonic timestamps to JSONL
│   ├── agents/               # sequential.py; concurrent.py
│   ├── inference/            # prompt.py, parser.py; stream_parser.py
│   └── execution/            # policy.py; planned: guards.py
├── tests/                    # unit/, integration/
├── spikes/                   # Throwaway feasibility tests
└── benchmarks/               # Planned: page/, audio/, run.py, report.py, results/
```

Interfaces exist only where tests need a fake or where the implementation may be swapped: screen, speech, model and desktop.

## 5. Data models

These are illustrative contracts, not implementation code.

**Frame** (immutable, in memory only)

| Field | Type | Purpose |
|---|---|---|
| `frame_id` | int | Increases with every accepted change |
| `captured_at_ns` | int | Monotonic time |
| `pixels` | array | Image in screen points |
| `region` | x, y, width, height | Position of the captured window on screen |
| `window_id`, `app_id` | int, str | Detects a window or app switch |

**Intent**

| Field | Type | Purpose |
|---|---|---|
| `version` | int | Increases when the meaning may have changed |
| `utterance_id` | int | Groups versions from one stretch of speech |
| `text` | str | Normalized transcript |
| `status` | `partial`, `stable`, `committed`, `executing`, `cancelled`, `done` | Only `committed` may start an action |
| `speech_end_ns`, `committed_at_ns` | int | Latency measurement |

**Action** (returned by the model)

| Field | Type | Rule |
|---|---|---|
| `kind` | `click`, `type_text`, `press_key`, `scroll`, `none`, `stop` | Anything else is rejected |
| `target_label` | str | Short name, for logs and risk checks |
| `box` | `x_min`, `y_min`, `x_max`, `y_max` | 0–1000; required for `click` and `type_text` |
| `text` | str | `type_text` only; length-limited |
| `key` | enum | Allowlisted keys only |
| `direction`, `amount` | enum, int | `scroll` only; amount is capped |

**ActionEnvelope** (added by our code, never by the model): `action_id`, `intent_version`, `frame_id`, `created_at_ns`, `expires_at_ns`, `attempt`.

Two choices here matter:

- **A box, not a point.** It gives the guard a region to compare. Fields are named because models order coordinates differently; each model provider converts its own format.
- **`type_text` includes its target.** The executor focuses the field and types as one action. A separate click would change the screen and make the following type action look stale.

## 6. Latest-frame buffer and backpressure

If capture runs at 15 FPS and the model handles two requests per second, a normal queue gains 13 outdated frames every second. Old frames have no value, so we keep only the newest.

- The slot holds one immutable frame. Writing replaces it.
- A dedicated thread handles capture (and another handles speech, whose calls blocked for up to about 100 ms in testing), because MSS blocks and would freeze the event loop.
- The thread writes to a lock-protected slot and sends **at most one pending wake-up**. One wake-up per frame would recreate an unbounded queue inside `asyncio`.
- An inference request keeps its own reference to its frame, so a replacement cannot alter it.
- Replaced frames are counted as `frames_dropped`. This is expected behaviour, not an error.

**Change detection.** Each capture is reduced to a small grayscale thumbnail and compared with the last accepted one. A frame is accepted when a few thumbnail pixels change clearly. Fainter differences are accepted after one second. Detection favours noticing small changes, such as a ticked checkbox, over ignoring a blinking cursor, because an extra frame costs no model call. Measurements are in [OBSERVER.md](OBSERVER.md).

| Data | Buffer | When full |
|---|---|---|
| Frames | 1 | Replace the old frame |
| Audio chunks | About 2 s | Cancel the utterance and report it, since gaps could change its meaning |
| Intent | Current only | Replace the old intent |
| Model requests | 2, normally 1 active | Cancel the old request, and wait if both are still closing |
| Actions | 4 | Wait for queue capacity |

## 7. Frame versioning and stale-action prevention

Comparing frame IDs alone would reject valid clicks whenever anything on screen moved. Instead, the guard asks whether the **target** changed.

Immediately before acting, the executor checks in order:

1. The emergency stop is not active.
2. The intent version is current and committed.
3. The action has not expired (default: 3 seconds after it was proposed). A frame of a still screen can be old and correct, so step 5 judges the picture instead.
4. The same window is in front, with the same position and size.
5. A **fresh capture** of the target box plus a margin matches the same area in the source frame.

If step 4 or 5 fails, the action is rejected and inference is requested with the newest frame. After two retries, the agent stops and tells the user.

For `press_key` and `scroll`, which have no box, step 5 is skipped.

Both modes accept exactly one action per response. A new step uses the latest available frame and the history of executed actions.

**Remaining limitation.** A few milliseconds pass between the check and the click, and macOS offers no way to make them atomic. We will measure that gap and report it.

## 8. Intent versioning and cancellation

The listener runs continuously during an active session. It creates a new version when the instruction changes meaning. A stable partial transcript can start inference after 50 ms, once the sound has paused for 80 ms. Only a final transcript can authorize execution, and speech in progress holds pending actions. Explicit corrections invalidate the old version. See [LISTENER.md](LISTENER.md) for the English correction rules.

**Cancellation is both cooperative and checked.** Cancelling the `asyncio` task closes the stream, but a late result could still arrive. Every envelope therefore carries its version, and the executor compares it with the current version under a lock at the moment of dispatch. Long text is typed in short chunks, with a check between each.

Cancelling a request stops us from using its result. It may still count against provider quota.

## 9. Streaming command parsing

The model returns `{"actions": [ ... ]}`, constrained by the Pydantic-generated schema.

1. Append each text chunk to a size-limited buffer.
2. Track brace depth, strings and escape characters.
3. Wait for the outer JSON object to close, including the single-action array.
4. Parse the entire received document with the same decoder and validation as the baseline.
5. Queue a validated action without waiting for the provider to close the stream.

Truncated JSON, duplicate keys, multiple actions and oversized documents fail validation. The parser never inserts missing delimiters. A later transport failure cannot reverse an action already dispatched.

**Expected benefit.** For one short action, most of the wait is likely to be time to first token, so streaming alone may save little. Earlier speech processing and speculation should matter more. The benchmark includes an ablation to test this.

## 10. Bounded action queue

- `asyncio.Queue(maxsize=4)` with one consumer, so actions never overlap.
- When full, the producer waits. Discarded intent versions stay invalid even after a blocked producer wakes.
- A version change drains the queue. The executor's check catches anything that slips through.
- The step and retry limits bound runaway behaviour. A separate rate cap was not needed.
- Actions are never retried blindly. If it is unclear whether a click happened, the agent observes again instead of clicking twice.

## 11. Inference cost control

| Mechanism | Effect |
|---|---|
| Intent-triggered inference | Screen changes alone never call the model, so idle use is zero calls |
| One pursuit per intent version | Prevents overlapping calls. A second request slot exists only so that a cancelled one can close |
| Stability delay | Avoids a call for every partial word |
| One inference task per intent version | Coalesces duplicate updates to stable text |
| At most two retries per step by default | Bounds transient errors and stale target recovery |
| Cropping to the allowed window | Sends fewer irrelevant pixels |
| Lowest image resolution that stays accurate | Chosen by test in Milestone 0 |
| Output token cap | Limits long responses |
| Local quota counter (planned) | Track remaining daily calls |

On a `429` response, the agent reports the limit and ends that instruction without retrying.

## 12. Security, privacy and emergency stop

### Privacy

Gemini's free-tier terms state that human reviewers may read API input, and tell users not to submit sensitive, confidential or personal information. The controls are therefore on by default:

- **Only an allowlisted app's window is captured**, never the full desktop. The default is a dedicated browser profile showing the local test page.
- If another app is in front, capture stops and nothing is sent.
- Screenshots are sent only for an active voice instruction.
- Frames stay in memory. Debug saving is an explicit option and is git-ignored.
- Audio is transcribed locally and never uploaded. The resulting text is sent to the model.
- Gemini is called through `streamGenerateContent`, which does not create stored interactions. This does **not** opt out of product-improvement use.
- API keys live in `.env`, which is git-ignored, and are never logged.

An allowlist controls which window is captured, not what it contains. Notifications or overlays may still appear, so use Do Not Disturb during demos.

### Execution safety

- The model can only request six action kinds, two of which (`none` and `stop`) do nothing. There is no shell, file or script action.
- Coordinates must fall inside the allowed window.
- Shortcuts such as Cmd+Q are not in the key allowlist.
- **Sensitive actions need a physical key press to confirm.** Examples: delete, send, pay, purchase, submit or sign out. The check covers both the transcript and the target label.
- On-screen text is treated as data. The prompt says so, but the real protection is the allowlist and confirmation enforced in code.

Word-based risk checks can miss unusual labels. This is a further reason to restrict the prototype to allowed windows.

### Emergency stop

1. **Esc** sets a thread-safe latch, cancels inference, drains the queue and releases held keys and mouse buttons.
2. **Moving the pointer to a screen corner** triggers PyAutoGUI's built-in fail-safe.
3. **Ctrl+C** in the terminal shuts down cleanly.

The stop stays active until the user explicitly resumes. The listener runs outside the event loop, so it works even if a loop stalls. Synthetic Esc presses are excluded from the model's key allowlist to avoid self-triggering.

## 13. macOS permissions

| Permission | Needed for | If missing |
|---|---|---|
| Screen & System Audio Recording | Capture | Capture may fail or omit window contents |
| Microphone | Voice input | Silence or an error |
| Accessibility | Mouse and keyboard control | Input events are ignored |
| Input Monitoring | Global push-to-talk and stop keys | Keys are not detected |

Permissions apply to the **app that launches Python**, such as Terminal or VS Code, and it must be restarted after a change. macOS may ask for screen recording approval again from time to time.

**Planned, not built:** `skypulse doctor` will test each capability by using it. It will check the screen recording permission through `CGPreflightScreenCaptureAccess`, then a non-silent microphone, pointer movement and key detection. A non-blank capture is not enough evidence: in testing, MSS returned a non-blank image even though the permission was missing. The agent will refuse to start if the stop key is not working.

## 14. Testing and evaluation

| Level | What it covers | Network or desktop? |
|---|---|---|
| Unit | Parser split at every character, schema, coordinates, diffing, policy | No |
| State | Version changes, commit rules, queue limits, stop latch | No |
| Integration | Four loops with fake screen, speech, model and desktop | No |
| Adversarial timing | Changes injected at each step, repeated with random delays | No |
| Live smoke | One click and one type on the test page | Yes; manual |
| Benchmark | Both modes, all scenarios | Yes; manual |

The first four levels need no API key, microphone or display. They run locally, as no CI is set up yet.

**Safety properties asserted in tests**

- No action from a superseded or uncommitted intent is dispatched.
- No action whose target changed before the final check is dispatched.
- Nothing is dispatched after the stop latch is set.
- No buffer exceeds its limit.

**Benchmark scenarios**

| Scenario | Checks |
|---|---|
| Simple click and type | Latency and accuracy |
| UI change during inference | Wrong clicks and stale rejections |
| Instruction reversal, mid-sentence and after release | Old-intent actions and cancellation time |
| Idle screen with minor animation, 5 minutes | Model calls and CPU use |

The local test page reports which element was actually clicked, so success does not depend on the agent's own opinion.

## 15. Latency measurement

All timestamps use `time.perf_counter_ns()` in one process. Wall-clock time is recorded only as a label.

```mermaid
flowchart LR
    S0[Speech starts] --> S1["Speech ends (T0)"]
    S1 --> S2[Intent committed]
    S2 --> S3[Request sent]
    S3 --> S4[First token]
    S4 --> S5[First action parsed]
    S5 --> S6[Guard passed]
    S6 --> S7["Input issued (T1)"]
    S7 --> S8["Visible change (T2)"]
```

In concurrent mode, the request and first token may occur **before** T0.

| Metric | Definition |
|---|---|
| **Instruction-to-action (headline)** | T1 − T0 |
| Instruction-to-visible-change | T2 − T0, accurate to about one capture interval |
| Onset-to-action | T1 − speech start |
| Time to first token | First token − request sent |
| Cancellation time | Version change detected to queue empty and request cancelled |

### Fairness rules

- Use the same model, prompt, schema, image settings, machine, network and executor in both modes.
- Replay the same recordings in real time. T0 is annotated in each audio file, and the key release is simulated at the same offset for both modes.
- Keep a warm, reused API connection in both modes. A cold baseline would exaggerate our gains.
- Use the same speech engine. Only when it runs differs.
- Give the baseline the same schema, bounds and safety checks, but not the stale-target check, since that belongs to the optimized design.
- Randomize mode order in pairs so network drift affects both equally.
- Discard declared warm-up runs. Keep every other trial, including failures and timeouts.

### Reporting

- Report p50, p95 and p99 with sample counts. Quote p99 only with at least 100 pooled trials, and note that it stays noisy at that size.
- Report latency for successful trials next to the success rate, so fast failures cannot look good.
- Include model calls and estimated cost per successful task, since speculation uses extra calls.
- Run an **ablation**: sequential, concurrent without speculation, and full concurrent. This shows where the gain comes from.
- Publish raw JSONL, macOS version, model ID, configuration and date.
- If the target is missed, say so and show which stage caused it.

## 16. Milestones

| Milestone | Outcome |
|---|---|
| M0 | Feasibility measurements and final provider choice |
| M1 | Foundation, test page and `doctor` |
| M2 | Sequential baseline |
| M3 | Concurrent perception |
| M4 | Streaming inference |
| M5 | Safe execution and cancellation |
| M6 | Benchmark and optimization |
| M7 | Demo and submission |

Tasks, acceptance criteria and cut lines are in [PLAN.md](PLAN.md).

## 17. Sources

Official documentation, checked 18 December 2026:

- Gemini: [pricing](https://ai.google.dev/gemini-api/docs/pricing), [rate limits](https://ai.google.dev/gemini-api/docs/rate-limits), [structured output and streaming](https://ai.google.dev/gemini-api/docs/structured-output), [media resolution](https://ai.google.dev/gemini-api/docs/media-resolution), [thinking levels](https://ai.google.dev/gemini-api/docs/thinking), [image understanding](https://ai.google.dev/gemini-api/docs/image-understanding), [interaction storage](https://ai.google.dev/gemini-api/docs/interactions), [terms](https://ai.google.dev/gemini-api/terms)
- Groq: [rate limits](https://console.groq.com/docs/rate-limits), [models](https://console.groq.com/docs/models), [vision](https://console.groq.com/docs/vision), [structured outputs](https://console.groq.com/docs/structured-outputs), [tool use](https://console.groq.com/docs/tool-use/local-tool-calling), [reasoning](https://console.groq.com/docs/reasoning), [data](https://console.groq.com/docs/your-data)
- Libraries: [MSS macOS source](https://github.com/BoboTiG/python-mss/blob/v10.2.0/src/mss/darwin.py), [PyAutoGUI source](https://github.com/asweigart/pyautogui/blob/master/pyautogui/__init__.py), [Moonshine Voice](https://pypi.org/project/moonshine-voice/), [pynput limitations](https://github.com/moses-palmer/pynput/blob/master/docs/limitations.rst)

Developer report, not official guidance: [capture behaviour on macOS 27 betas](https://developer.apple.com/forums/thread/849969).

**Not yet verified**

- Gemini's live free-tier limits for this project
- Model latency and click accuracy from this network
- Moonshine's accuracy on a real voice (only a synthetic voice has been tested)
- MSS capture of other apps' windows, once screen recording is allowed
- Streaming structured output on Flash-Lite specifically (the documentation's example uses a different Gemini model)
