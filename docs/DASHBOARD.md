# SkyPulse dashboard

Build the dashboard in the repository checkout with Node.js 22.12 or later and start one local FastAPI worker.

```bash
uv sync
npm --prefix dashboard ci
npm --prefix dashboard run build
uv run skypulse serve
```

Open <http://127.0.0.1:8765/>. FastAPI mounts the production build at startup. For frontend development, run `npm --prefix dashboard run dev` separately. Vite proxies `/ws` to the default backend port.

## Run a demonstration

1. Choose **Concurrent** and click **Start**. Chrome opens a headless, isolated copy of the directory app. The mock speech provider sends partial and final transcripts through the regular voice listener.
2. Watch the search for Mira type into the search field and click Search. Expand the preview to inspect the page. The model requests and timeline come from the agent.
3. Filter **Rejected** to see the declined deletion. The dashboard provides no approval for sensitive actions. Switch to **All actions** to see the correction from Save to Cancel and the final name entry and save.
4. **Pause** cancels in-flight work, closes the target and releases audio. **Resume** opens a clean target and continues with the next scripted utterance. The new agent has a fresh intent store, so version numbers start over. Session counters and the timeline are retained. An action already dispatched cannot be undone.
5. **Emergency stop** trips the session latch, including during startup. Wait for **Stopped** before starting again. Choose **Sequential** and start to run the same script from the beginning. The script sends four utterances once and then waits without requesting additional inference.
6. Open **Benchmarks** and choose a model. Switching chart datasets makes no model calls.

### Provider configuration

| Setting | Dashboard behavior |
|---|---|
| `SKYPULSE_DASHBOARD_TARGET=browser` | Default headless Chrome test app. Use `mock` for the in-memory desktop without Chrome. The preview is restricted to the approved target. |
| `SKYPULSE_MODE` | Initial mode. Changing the selector sets the next run's mode. |
| `SKYPULSE_AUDIO_PROVIDER=mock` and `SKYPULSE_SPEECH_PROVIDER=mock` | Default scripted input. No microphone access. |
| `SKYPULSE_AUDIO_PROVIDER=microphone` and `SKYPULSE_SPEECH_PROVIDER=moonshine` | Live audio from the server machine. Grant microphone permission and say “click the search button” after starting. |
| `SKYPULSE_MODEL_PROVIDER=mock` | Default local scripted model. Setting `gemini` or `groq` requires `GEMINI_API_KEY` or `GROQ_API_KEY` and sends instructions and screenshots to that provider. Groq calls may be billed. Speculation can consume additional quota. |

The server's health providers remain separate from the dashboard's per-run resources. The dashboard routes input only to the controlled app or mock desktop. It never controls the user's native desktop.

## Reading measurements

| Display | Measurement |
|---|---|
| Capture rate | Concurrent mode uses the observer's recent capture timestamps, including unchanged frames. Sequential mode counts on-demand captures in the preceding second, so it can show zero while waiting. |
| Dropped frames | Unread changed frames overwritten plus scheduled capture slots missed. The preview reads without acknowledging a frame on behalf of inference. Sequential mode has no background buffer. |
| Model requests | Actual request starts, including retries and speculative requests. |
| Latest action latency | Model request start through successful dispatch completion for the most recent executed action. Excludes speech and earlier screen capture. |
| Pipeline latency | Inference until the first valid command, setup until proposed, queue and checks until dispatch starts, and execution until dispatch returns. The bars show each stage's share of total latency. |
| Actions and timeline | Most recent 60 actions and 100 events. Pending includes dispatch in progress. Unknown means dispatch began but completion was unconfirmed. Times use the same monotonic clock relative to the initial start. |
| Benchmarks | Groups recorded `benchmarks/results/mode_demo.jsonl` rows by model, task and mode. First-action and total times are medians of successful runs with a value. Success rates include all attempts. First-action benchmark times start at run start, unlike the live action metric. These are demo samples, not a new performance evaluation. |

## Connection and privacy

The same-origin loopback WebSocket accepts start, pause, resume and stop commands. All tabs share one agent per server process. Each receives an initial benchmark report and bounded state snapshots. New connections receive the latest preview, then only changed frames. An explicit null clears a previous image. A separate receive task lets emergency stop reach the latch during preview encoding or a slow send.

The client clears live content on disconnect and retries with exponential backoff from 400 ms to 5 seconds. Commands are never replayed. A running session continues during a five-second reconnect window after its last tab leaves, then stops automatically. Use Emergency stop before closing the tab when immediate cancellation is needed.

No screenshot, raw audio, transcript, intent text or typed payload is written by the dashboard to files, browser storage or the timeline. Preview images and speech text are transient state. Pause and stop clear them. The server serves local assets and checks the WebSocket origin. Keep it on loopback.

## Verification

```bash
npm --prefix dashboard run check
npm --prefix dashboard run build
uv run pytest -q tests/integration/test_dashboard.py
```

Build before testing. The browser test requires Chrome on macOS and permission to bind an ephemeral loopback port. It drops a real WebSocket, checks restoration against the original action ID, exercises both modes and checks that Web Storage stays empty. Tests use mock speech and model providers.
