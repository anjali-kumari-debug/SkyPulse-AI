# Screen Observer

Captures the screen continuously and keeps only the newest frame. The [concurrent engine](CONCURRENCY.md) uses it to watch the approved app.

## How it works

```mermaid
flowchart LR
    S[Screen] --> C
    subgraph T[Capture thread]
        C[MSS capture] --> D{Changed?}
        D -->|no| X[Discard]
        D -->|yes| R[Resize and fingerprint]
    end
    R -->|replace| B[(Latest frame<br/>capacity 1)]
    B --> A[asyncio reader]
```

| Concern | Approach |
|---|---|
| Rate | Up to 30 FPS. Fully missed slots are skipped, never made up in a burst |
| Blocking work | Capture, change detection, resizing and fingerprinting all run on one dedicated thread |
| Change detection | Compares a small grayscale thumbnail with the last *accepted* one, so gradual drift adds up |
| Tiny changes | Differences below the threshold are accepted after 1 second |
| Buffer | One immutable frame behind a lock. Publishing never waits for a reader |
| Wake-ups | At most one per waiting reader, however many frames arrive |
| Coordinates | Each frame stores its screen region in points and its own image size. `to_screen` and `to_image` convert between them |
| Retina | The scale comes from the real image size, so 1x and 2x captures both work |
| Failures | Five consecutive capture errors stop the observer, drop the frame and raise an error in the reader |
| Shutdown | The thread is stopped and joined, and it releases the screen itself |

## Measured results

18 December 2026, MacBook Air (Apple M5, 16 GB, macOS 26.5), on battery. Each run lasted 60 seconds at a 30 FPS target, with a simulated model reading 2 frames per second.

| | Synthetic motion, 1470 × 956 | Real screen, 1470 × 956 | Real screen, shrunk to 1000 px |
|---|---|---|---|
| **Actual capture rate** | 30.0 FPS | 30.0 FPS | 30.0 FPS |
| Frames captured | 1,806 | 1,802 | 1,802 |
| Changed frames | 1,806 | 849 | 732 |
| Overwritten before being read | 1,685 | 729 | 611 |
| Missed capture slots | 0 | 0 | 0 |
| Capture time, p50 / p95 | 1.4 / 1.6 ms | 22.8 / 25.3 ms | 24.9 / 27.2 ms |
| Processing time, p50 / p95 | 8.1 / 8.6 ms | 1.6 / 5.8 ms | 1.6 / 9.2 ms |
| Frames read | 120 | 119 | 120 |
| **Reads older than the newest frame** | **0** | **0** | **0** |
| Frame age when read, p50 / p95 | 26 / 42 ms | 66 / 141 ms | 74 / 130 ms |
| **Process memory, start → end** | 68.6 → 69.2 MB | 78.1 → 78.7 MB | 75.5 → 76.2 MB |
| Peak memory | 84 MB | 93 MB | 92 MB |
| Frames alive at once, peak | 3 | 3 | 3 |
| Event-loop delay, p95 | 1.2 ms | 1.7 ms | 1.7 ms |

Notes:

- Overwritten frames are expected. They show old frames being replaced rather than queued.
- On a still screen, frame age grows because nothing new is published. `checked_age_ms` shows how recently the frame was confirmed to match the screen.
- Memory start is taken after a warm-up period. Frames alive at once include the buffer, the frame being built and the one the reader holds.

**Retina check on the real display:** a 2400 × 1400 pixel capture and a 1200 × 700 point capture of the same region matched with a mean difference of 0.02 out of 255. Shifting one by 2 points raised it to about 6, so the alignment is accurate.

## Found during testing

- **Halved frame rate.** The first version skipped a whole slot when it was even slightly late, so a 33 ms cycle ran at 15.8 FPS. This is fixed, with a regression test.
- **Display sleep.** The display slept during one run, causing a stall of about 1.1 s. That run was discarded, and later runs kept the display awake.

## Limitations

- **30 FPS has little headroom.** Capture alone takes about 23 ms of each 33 ms slot once Screen Recording is allowed; the 6 ms measured in M0 was without permission. The default is 15 FPS.
- **It sees everything in the selected region,** including notifications. Frames are labelled `macos.screen`, which is not an approved app, so the agent refuses to use them. Restricting capture to an approved window must come before inference uses real screen frames.
- A blinking text cursor may count as a change. This costs a little processing but no model calls.
- The region is fixed when the observer starts. It does not follow a moved window or a resolution change.
- MSS relies on a deprecated macOS function, so a future macOS version may need a different source.
- Only one display, the built-in one, was tested.

## Try it

```bash
uv run python -m benchmarks.observe --source synthetic --seconds 60
caffeinate -d uv run python -m benchmarks.observe --source screen --seconds 60
```

Images stay in memory, and only numbers are printed.

| Setting | Default | Meaning |
|---|---|---|
| `SKYPULSE_OBSERVE_FPS` | 15 | Capture rate, up to 30 |
| `SKYPULSE_OBSERVE_MONITOR` | 1 | Which monitor |
| `SKYPULSE_OBSERVE_REGION` | whole monitor | Area in screen points |
| `SKYPULSE_OBSERVE_MAX_EDGE` | no limit | Shrinks larger images |
