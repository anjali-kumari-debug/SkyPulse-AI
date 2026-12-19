# SkyPulse AI

A voice-controlled computer-use agent for macOS, built to explore how running perception, inference and execution concurrently reduces the time from instruction to action.

**Status: sequential and concurrent modes work on the test app.** The agent carries out typed or spoken instructions in a controlled Chrome window, using a mock model or Gemini. It does not yet control the Mac itself, and the full benchmark has not been run.

## Requirements

- macOS
- [uv](https://docs.astral.sh/uv/) (`brew install uv`), which installs Python 3.12 if needed
- Google Chrome, for the test app

Typed commands in the Chrome test app need no macOS screen permissions. The standalone desktop observer needs Screen Recording, and real voice sessions need Microphone. An API key is needed only for Gemini.

## Run the agent

```bash
uv sync

# Dry run: shows the planned action and performs nothing
uv run skypulse run "click the search button" --app testapp --model mock

# Live, with a scripted mock model
uv run skypulse run "enter asha as the name and save" --app testapp --model mock --live

# Live, with Gemini (set GEMINI_API_KEY in .env first)
uv run skypulse run "search for mira" --app testapp --model gemini --live

# Concurrent typed command
uv run skypulse run "click the search button" --mode concurrent --app testapp --model mock --live

# Spoken instructions, until Ctrl+C
uv run skypulse voice --mode concurrent --app testapp --model mock --live
uv run skypulse voice --mode sequential --app testapp --model mock --live
```

Both commands accept `--mode`, which overrides `SKYPULSE_MODE`. With no mode configured, typed sessions default to sequential and voice sessions default to concurrent. Set the mode explicitly when comparing runs. Say “click the search button” or “click Save, actually click Cancel” with the mock model.

### Guided Chrome demo

```bash
uv run python -m benchmarks.session_demo --model mock --live
uv run python -m benchmarks.session_demo --case moving --case correction --live --pause 3
uv run python -m benchmarks.session_demo --case sequential-speech --case speech --live
```

A fresh local directory opens for each case. The demo checks the exact click sequence, final page state and agent status. It exits with code 1 if any scenario fails. Use `--out logs/demo.jsonl --trace logs/events.jsonl` to save results. Switching to `--model gemini` sends screenshots and generated instructions to Gemini and uses API quota.

| Case | What to watch |
|---|---|
| `baseline` | Sequential execution clicks Search once |
| `normal` | Enter Asha in Name, then Save |
| `search` | Search for Mira and check the filtered directory |
| `moving` | Search moves after the first model chunk. The agent rejects the old coordinates and asks again |
| `correction` | Scripted transcripts change “click Save” to “actually click Cancel” during inference. Only Cancel may be clicked |
| `sequential-speech` | Moonshine recognizes synthetic macOS speech. The baseline waits for a final transcript before capture |
| `speech` | Concurrent mode uses the same synthetic phrase. Neither speech case opens the microphone |

Each outcome includes a `trace_id`. Match it to `run_id` for sequential timings or `session_id` for concurrent events. A successful correction requires a superseded Save instruction and exactly one Cancel click. Save and search also check the resulting contact list.

The directory also has a scrollable list, a second filter field and an activity history below the fold. The mock model uses scripted coordinates for the two button positions. Gemini receives the actual page screenshots. See [results and limitations](docs/PROGRESS.md) and [concurrency guarantees](docs/CONCURRENCY.md).

Add `--headless` to hide the window, or `--trace FILE` to save stage timings. The mock model knows only a few scripted instructions and stops on anything else.

### Safety

- Nothing is performed without `--live`, which cannot be set in configuration.
- Only apps in `SKYPULSE_APPROVED_APPS` can be captured or controlled.
- The test app uses a temporary Chrome profile with all network access blocked.
- Sensitive actions, such as Delete, ask for confirmation in the terminal. Unattended runs decline them.
- **Emergency stop:** press Ctrl+C in the terminal, or Esc in the test app.
- Gemini's free tier may have human reviewers read what is sent. Do not add apps that show private information.

### Measured baseline

With Gemini's free tier, the median time to the first action was 2.9 s in a 14-run demonstration. See [docs/BASELINE.md](docs/BASELINE.md) for results and limitations.

## Try the voice listener

```bash
uv run skypulse listen
```

Shows the microphone status, live text and current instruction. It performs nothing, and speech is recognized on this computer. The first run downloads the speech model. See [docs/LISTENER.md](docs/LISTENER.md).

## Live dashboard

Build the React and TypeScript interface with Node.js 22.12 or later.

```bash
npm --prefix dashboard ci
npm --prefix dashboard run build
uv run skypulse serve
```

Open <http://127.0.0.1:8765/>, select a mode and click **Start**. The default demo runs in isolated headless Chrome with scripted speech and the mock model. Watch the screen, voice corrections, rejected actions and per-stage latency. The **Benchmarks** tab compares recorded runs. See [Dashboard setup and measurements](docs/DASHBOARD.md) for live microphone settings, WebSocket behavior and tests.

## Run the server

```bash
uv run skypulse
```

In a second terminal:

```bash
curl http://127.0.0.1:8765/health
```

Press Ctrl+C to stop. Interactive API docs are at <http://127.0.0.1:8765/docs> while it runs.

`/health` returns `200` when every provider is ready and `503` when any is not.

## Configure it

Defaults work without any configuration. To change them:

```bash
cp .env.example .env
```

Environment variables override `.env`. All settings are defined in `src/skypulse/config.py`.

The server accepts only loopback addresses, because it will eventually control the computer.

## Check it

See the [assessment audit and test report](docs/TEST_REPORT.md) for measured results, environment requirements and known limitations.

```bash
uv run pytest
uv run mypy
uv run ruff check
uv run ruff format --check
```

The dashboard browser test needs a production build and a local loopback port. Offline tests need no API key or microphone. Browser tests are skipped if Google Chrome is missing, real-screen tests if Screen Recording is not allowed, and real speech tests if the speech model is not downloaded.

## Layout

| Path | Purpose |
|---|---|
| `src/skypulse/session.py` | Session lifecycle, mode selection and voice supervision |
| `src/skypulse/config.py` | All settings |
| `src/skypulse/log.py` | Structured logging |
| `src/skypulse/models.py` | Frames, intents and actions |
| `src/skypulse/providers/base.py` | Provider interfaces |
| `src/skypulse/providers/registry.py` | Selects providers from configuration |
| `src/skypulse/providers/mock/` | Mock providers and in-memory desktop |
| `src/skypulse/providers/browser/` | Test app and its controlled Chrome window |
| `src/skypulse/providers/gemini.py` | Gemini vision model |
| `src/skypulse/agents/sequential.py` | The sequential agent |
| `src/skypulse/perception/` | Screen observer, microphone, voice listener and intent store |
| `src/skypulse/agents/concurrent.py` | The concurrent agent |
| `src/skypulse/inference/` | Prompt building, response validation and incremental parsing |
| `src/skypulse/execution/` | Safety policy, action queue, target check and executor |
| `src/skypulse/state.py` | Emergency stop and timeouts |
| `dashboard/` | React and TypeScript monitor and benchmark charts |
| `src/skypulse/dashboard.py` | WebSocket controls and session lifecycle |
| `src/skypulse/trace.py` | Stage timings and timing events |
| `src/skypulse/providers/moonshine.py` | Local streaming speech recognition |
| `src/skypulse/cli.py` | The `skypulse run`, `voice` and `listen` commands |
| `src/skypulse/app.py` | FastAPI application |
| `benchmarks/` | Baseline demonstration, observer and voice measurements, raw results |
| `tests/` | Unit and integration tests |
| `spikes/` | Throwaway feasibility tests, not part of the application |

### Adding a provider

1. Implement an interface from `providers/base.py`.
2. Add a factory to the matching table in `providers/registry.py`.
3. Select it with the matching setting, such as `SKYPULSE_MODEL_PROVIDER`.

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Implementation plan](docs/PLAN.md)
- [Progress](docs/PROGRESS.md)
- [Baseline results](docs/BASELINE.md)
- [Screen observer](docs/OBSERVER.md)
- [Voice listener](docs/LISTENER.md)
- [Concurrent engine](docs/CONCURRENCY.md)
- [Feasibility results](docs/M0_RESULTS.md)
