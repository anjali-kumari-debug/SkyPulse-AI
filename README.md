# SkyPulse AI

**How quickly can a voice-controlled agent act while still catching a correction?** SkyPulse runs the same desktop task through two Python pipelines. One waits for each stage to finish. The other watches the screen, listens, asks a vision model and checks actions concurrently.

In a small live Groq pilot, recorded before the final optimizations, the median time from speech end to first action was **971 ms concurrent** and **1,250 ms sequential** across eight matched pairs. Five concurrent trials finished the first action in under a second. A late correction can still arrive after a click.

[Watch the 43-second demo, with sound](docs/images/demo.mp4) · [Run locally](#quick-start) · [Results](#benchmark-results) · [Engineering findings](docs/FINDINGS.md) · [Benchmark report](docs/BENCHMARK_REPORT.md)

The [follow-up replay](docs/FOLLOW_UP.md) uses matched delays for each logical step. Concurrent mode completed 24/24 warm spoken tasks, including three late corrections. Its median time to a visible change was **1,096 ms**. These measurements use synthetic speech and a simulated model.

## Working demo

The agent operates a contact directory in an isolated Chrome profile. It can search, fill fields, scroll and click controls. It has no general macOS input driver. The [recording](docs/images/demo.mp4) shows spoken commands, a click rejected because the button moved, a spoken correction, an emergency stop and the sequential agent missing the same moving button. The local dashboard receives live events over a WebSocket.

[![SkyPulse dashboard showing the isolated directory, current instruction, stage timings and action history](docs/images/dashboard.png)](docs/images/demo.mp4)

The recording uses a computer voice, the real speech recognizer and [scripted model answers](benchmarks/record_demo.py) with response times recorded from Groq. The dashboard's latest action latency starts at the model request. The voice benchmarks below start at the end of speech.

## Quick start

Use macOS with [Google Chrome](https://www.google.com/chrome/) and [uv](https://docs.astral.sh/uv/). Run these commands from the checkout root. The project pins Python 3.12. The first sync can download Python and dependencies.

```bash
uv sync --locked
uv run --locked skypulse run "click the search button" --app testapp --model mock --mode concurrent --live
```

The test page should receive one Search click. The mock model needs no key. Omit `--live` on `run` or `voice` to inspect the proposed action without dispatching it. Use `--mode sequential` for the baseline.

For the seven-case demo, run the following command. The speech cases use synthetic audio and local Moonshine recognition. First use may download the English speech model. Add `--headless --pause 0` for unattended verification.

```bash
uv run --locked python -m benchmarks.session_demo --model mock --live --pause 3
```

Watch the Search button jump during inference in `moving`. The concurrent agent rejects the old location and tries again. In `correction`, a provisional Save instruction becomes Cancel. The runner checks the clicks and final page state.

### Dashboard

Install Node.js 22.12 or newer with npm. Build the client before starting the server.

```bash
npm --prefix dashboard ci
npm --prefix dashboard run build
uv run --locked skypulse serve
```

Open [127.0.0.1:8765](http://127.0.0.1:8765/), select **Concurrent**, then **Start**. Inspect the preview, intent version, timeline, rejected actions and stage timings. **Pause** closes the target. **Resume** starts a clean one. **Emergency stop** cancels pending work. Stop before switching modes. The dashboard executes inside the demo target when started. Its benchmark tab shows the recorded comparison and the live pilot reported below. See the [dashboard guide](docs/DASHBOARD.md).

### macOS permissions

| Operation | Permission |
|---|---|
| Typed demo, local dashboard, headless Chrome, synthesized benchmark speech | No microphone, Screen Recording or Accessibility permission required |
| `skypulse listen` and `skypulse voice` with the physical microphone | Microphone |
| Standalone macOS screen observer and real capture tests | Screen Recording, also called Screen & System Audio Recording |

Grant just the needed permission to the host app, such as Terminal, in **System Settings → Privacy & Security**. Relaunch that app after changing permissions.

### Optional native smoke test

With Swift installed through Xcode or its Command Line Tools, run the following from a logged-in Mac desktop.

```bash
uv run --locked python -m benchmarks.native_demo --mode concurrent
uv run --locked python -m benchmarks.native_demo --mode sequential --live
```

This opens a temporary AppKit window. A typed command and mock model exercise the same session code. The demo renders only its own view and can invoke only its Search button. The first command verifies zero clicks and the second verifies one click and a visible change. Neither uses global input.

### Configuration and voice commands

Defaults use mocks. For a remote vision model, copy the [example settings](.env.example) once. Set only the required key in the local file or shell environment.

```bash
cp -n .env.example .env
```

| Setting | Purpose |
|---|---|
| `SKYPULSE_MODE` | `sequential` or `concurrent`. Pass `--mode` to choose explicitly. |
| `SKYPULSE_MODEL_PROVIDER` | `mock`, `groq` or `gemini`. The CLI also accepts `--model`. |
| `GROQ_API_KEY` / `GEMINI_API_KEY` | Credentials for the selected remote provider. Remote calls can incur charges. |
| `SKYPULSE_DASHBOARD_TARGET` | `browser` for the isolated page or `mock` for an in-memory target |
| `SKYPULSE_SPECULATE` | Set to `false` to wait for a committed instruction before inference. |

```bash
# Transcription only. Press Ctrl+C to stop.
uv run --locked skypulse listen --seconds 15

# Try saying “click the search button” with a scripted model.
uv run --locked skypulse voice --app testapp --model mock --mode concurrent --live

# Optional paid inference over the isolated test page.
uv run --locked skypulse run "search for Mira" --app testapp --model groq --mode concurrent --live
```

Press **Esc** in the test page or **Ctrl+C** in the terminal to stop. Neither shortcut is a system-wide emergency hotkey.

## Problem and architecture

A model can spend hundreds of milliseconds deciding what to click. During that interval, the button can move or the speaker can change their mind. Sending every frame to the model builds a backlog and wastes requests.

The two modes share providers, prompt builder, action schema, local speech recognizer and input policy. The [session orchestrator](src/skypulse/session.py) owns startup, cancellation, failure handling and cleanup.

| Stage | Traditional sequential | Concurrent |
|---|---|---|
| Observe | Capture on demand | Publish the newest meaningful frame, 15 FPS capture by default |
| Listen | Start the step after final text and normally 550 ms of quiet | Prepare from stable text during a pause. Require final intent and normally 650 ms of quiet before dispatch. |
| Infer | Wait for the response to finish | Parse the first complete, validated command while the stream is open |
| Correction | Check intent again before input | Cancel obsolete requests and discard late responses |
| Execute | Check active app and target identity | Also recheck a fresh frame and reject stale or expired proposals |

```mermaid
flowchart TB
    subgraph Sequential
        A[Final instruction] --> B[Capture] --> C[Complete response] --> D[Validate and act]
        D -->|next step| B
    end
    subgraph Concurrent
        S[Observe] --> F[(Latest frame)]
        M[Listen] --> I[(Versioned intent)]
        F --> P[Infer]
        I --> P
        P <-->|stream| G[Vision model]
        P --> Q[(Bounded queue)]
        Q --> E[Check and execute]
        I -->|claim| E
        E --> T[Isolated Chrome app]
        T --> S
    end
```

### Key engineering decisions

- **Keep one current frame.** Coalescing prevents a slow consumer from processing old images. A changing screen alone never triggers inference without an active intent.
- **Separate preparation from permission.** A transcript may become stable after 50 ms with an 80 ms speech pause. Only a committed, current instruction can authorize dispatch.
- **Bound work.** Defaults allow two model requests in flight and four queued actions. The executor serializes input. Each proposal carries frame, intent, request and action identifiers plus timing and expiration metadata.
- **Validate before dispatch.** The parser waits for the complete single-command JSON envelope. The executor checks the current version, target and deadline. It avoids retrying an action whose outcome is unknown.

See [concurrency guarantees](docs/CONCURRENCY.md), [architecture](docs/ARCHITECTURE.md) and the [reliability log](docs/BUG_FIX_LOG.md).

## Benchmark results

For both modes, Save and sensitive voice commands now have a longer correction window. See the [scheduler rules](docs/CONCURRENCY.md).

The earlier experiments below use synthetic macOS speech, local Moonshine and the Chrome test page. The timing endpoints and workloads differ.

| Experiment | Sequential | Concurrent | What the result means |
|---|---:|---:|---|
| [Live Groq pilot](benchmarks/results/paired_groq.jsonl) | 1,250 ms | **971 ms** | Median speech end to first action completion in eight pairs with correct initial input |
| [Optimization replay](docs/OPTIMIZATION_REPORT.md) | 1,184 ms | **805 ms** | Final median to action completion, 24 and 30 correct trials respectively. The model was simulated. |

The pilot used 50 calls across 18 trials before the optimizations. Full task success was **6/9 sequential** and **7/9 concurrent**. Correct first input can still lead to an unsuccessful task. The scroll attempts exposed repeated input. Both modes passed a separate [two-trial recheck](benchmarks/results/paired_groq_scroll_fix.jsonl) after the fix.

### Simulated comparison

The optimized agent ran **190 simulated trials** with a scripted model using delays sampled from the live pilot. These timings measure the first **visible page change** after speech ends. The medians and p95 include successful spoken tasks only. Each mode also ran five cold starts and ten idle trials.

| Warm spoken tasks | Sequential | Concurrent |
|---|---:|---:|
| Correct task outcomes | 70/80 | 71/80 |
| Median to first visible change | 1,201 ms | **940 ms** |
| p95 to first visible change | 2,710 ms | 2,337 ms |
| Correct and under one second | 0/80 | 43/80 |
| Model calls across the 80 tasks | 220 | 458 |

**Where speed helped and where it hurt.** Concurrent mode handled all ten moving targets. Sequential mode missed all ten. After a 900 ms pause before a correction, concurrent mode clicked Save before Cancel in nine trials. Sequential mode waited long enough to avoid that error in all ten. Both modes handled every 450 ms correction and made zero calls while idle.

![Individual successful trials and median latency to first visible action](benchmarks/results/compare_simulated/charts/latency.png)

![Task success by scenario, including failures](benchmarks/results/compare_simulated/charts/success.png)

[Full methodology and failure analysis](docs/BENCHMARK_REPORT.md) · [Model calls per task](benchmarks/results/compare_simulated/charts/calls.png) · [Raw trials](benchmarks/results/compare_simulated/trials.jsonl)

### Reproduce the measurements

Rebuild the charts and summarize the existing pilot and optimization runs without model calls.

```bash
uv run --locked python -m benchmarks.compare_report benchmarks/results/compare_simulated
uv run --locked python -m benchmarks.paired --model groq --report
uv run --locked python -m benchmarks.stages benchmarks/results/optimization/0_before.jsonl benchmarks/results/optimization/4_final.jsonl
```

To run a new simulation, keep the Mac awake and use a fresh output folder. Repeating the same command resumes unfinished cases. Allow about 25 minutes. The runner caches generated speech locally.

```bash
uv run --locked python -m benchmarks.compare --model simulated --rounds 10 --cold 5 --seed 1 --out benchmarks/results/mine
uv run --locked python -m benchmarks.compare_report benchmarks/results/mine
```

For a separate **paid** run, see the [Groq command and budget options](docs/BENCHMARK_REPORT.md#reproduce). Spending estimates depend on provider pricing and usage.

## Tests

**503 tests passed** on the submission Mac, including 298 unit and 205 integration tests. See the [verification report](docs/TEST_REPORT.md) for hardware and live model limits.

Build the dashboard first. The full suite includes loopback WebSocket reconnection, headless Chrome, synthetic speech, real screen capture and the Swift AppKit demo. It makes no paid inference calls. Check the skip summary for unavailable platform dependencies. The second command runs an offline subset.

```bash
uv run --locked pytest -q -ra
uv run --locked pytest -q -m "not browser and not speech and not screen and not native"
uv run --locked mypy
uv run --locked ruff check
uv run --locked ruff format --check
npm --prefix dashboard run check
```

[Verification and test scope](docs/TEST_REPORT.md)

## Security and privacy

- Chrome runs a local, network-isolated page in a temporary profile. The agent checks the approved app and resolves supported controls against trusted demo identities. Sensitive actions require confirmation. The unattended dashboard declines them.
- The dashboard binds to loopback and checks WebSocket origins. Treat anyone with access to the local session as able to see its contents.
- Normal sessions keep screenshots and live audio in memory. The CLI and dashboard display recognized text. The example media here shows only scripted demo data. Synthetic benchmark WAV files and local credentials are ignored by Git.
- Groq and Gemini receive screenshots and instructions when selected, including during speculative requests. Use only non-sensitive test content. A dry run can still contact the selected model.

## Engineering trade-offs and limits

| Decision | Benefit | Cost or limitation |
|---|---|---|
| Speculative inference | Overlaps recognition and inference | Corrections can waste model calls |
| Quiet window | Allows short corrections before dispatch | Adds a latency floor. A later correction cannot undo a click. |
| Fresh screenshot and target comparison | Catches moving controls | Adds capture time and can reject harmless visual changes |
| One action per response | Each step can use a current frame | Multi-step tasks need additional round trips |
| Local recognition | Raw microphone audio stays local | Human voices, accents and noisy rooms remain unverified |

The target policy and Groq coordinate adjustment were developed on this page. General desktop operation and consistent sub-second response remain open. The relocated field and AppKit checks use scripted model output. Human microphone recognition, live Groq grounding on changed layouts and the optimized paid benchmark remain open.

## Technology and source map

| Component | Implementation |
|---|---|
| [Agents](src/skypulse/agents/) and [execution](src/skypulse/execution/) | Python 3.12, asyncio, Pydantic |
| [Perception](src/skypulse/perception/) | Moonshine, PortAudio via sounddevice, MSS, Pillow, NumPy |
| [Providers](src/skypulse/providers/) | Playwright, Chrome DevTools Protocol, Groq, Gemini and mocks |
| [Dashboard](dashboard/) | FastAPI, WebSockets, React, TypeScript and Vite |
| [Testing](tests/) and [benchmarks](benchmarks/) | pytest, pytest-asyncio, Ruff, mypy and Matplotlib |
