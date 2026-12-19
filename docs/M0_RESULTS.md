# Milestone 0: Feasibility Results

**Status:** in progress. Measured 18 December 2026 on a MacBook Air (Apple M5, 16 GB, macOS 26.5).
Scripts are in [`spikes/`](../spikes/).

## Screen capture (MSS 10.2, 1470 × 956 points, 60 samples)

| Step | p50 | p95 |
|---|---|---|
| Full-screen capture | 6.1 ms | 8.3 ms |
| Target patch capture (200 × 100) | 2.7 ms | 5.6 ms |
| Thumbnail for change detection | 6.1 ms | 6.3 ms |
| JPEG encoding | 5.1 ms | 5.3 ms |

This is fast enough for the planned 15 FPS. Screen recording permission was not granted during this run, so the timings must be repeated with it enabled.

## Speech (Moonshine medium streaming, five commands at each of three update intervals)

| Update interval | Final transcript delay, p50 | Max |
|---|---|---|
| 0.5 s | 52 ms | 117 ms |
| 0.2 s | 71 ms | 123 ms |
| 0.1 s | 58 ms | 111 ms |

Delay runs from the last audible sample to the final transcript. All 15 transcripts had the right words, though Moonshine sometimes adds quotation marks and punctuation. Audio came from macOS's synthetic voice in a quiet signal, so real-voice accuracy is still unknown.

## Permissions (for the app that launched the tests)

| Permission | Granted |
|---|---|
| Screen recording | No |
| Accessibility | No |
| Input monitoring | No |

## Gemini 3.5 Flash-Lite (free tier, 15 calls, drawn test page)

| Test | Calls | Time to first token | Notes |
|---|---|---|---|
| Google SDK, image | 9 | 1.2–36.2 s, median 3.0 s or more at every resolution | One response was not valid JSON |
| Direct HTTP, image | 4 | 1.2–4.7 s | No retries |
| Direct HTTP, text only | 2 | 2.7 s and 3.6 s | No image sent |

**Latency gate: not met.** The target was a first action within 700 ms at p50; the fastest of 15 calls took about 1.2 s to the first token.

- Text-only calls were just as slow, so the image is not the main cause.
- Direct calls were also slow, so the SDK is not the main cause. The 36 s SDK call is unexplained; a hidden retry is possible.
- The delay is therefore mostly on the provider's side. This test cannot tell free-tier queueing from normal model speed.
- **Accuracy:** "Click the search button" hit the target in all 5 image calls. "Click save no cancel" failed in all 3 SDK calls, and the direct call with the same prompt chose Save. One call with a clearer prompt about spoken corrections chose Cancel. That fix needs more trials.

This is a small sample taken in one sitting, so the latencies are indicative only.

## Groq Qwen 3.8 27B (12 calls, drawn test page, no retries)

| Output mode | Calls | First output, p50 | Complete action, p50 | Slowest | Correct |
|---|---|---|---|---|---|
| JSON mode | 6 | 683 ms | 684 ms | 1,025 ms | 0 of 6 |
| Tool call | 6 | 812 ms | 815 ms | 1,096 ms | 2 of 6 |

**M0 gate: not met.** JSON mode is within the 700 ms latency limit at p50, but accuracy is far below 90%.

- Output arrived almost all at once, so incremental parsing would save almost nothing for one action.
- "Type hello world" returned `click` instead of `type_text` in all four calls.
- Some boxes look as if x and y were swapped. The requested coordinate format may not suit this model; this is untested.
- **Account limits:** response headers showed 500,000 requests/day and 250,000 tokens/min. These do not match the Free plan figures, so calls on this key may be billed. At list price, these 12 calls cost about $0.02.

## Groq retry (38 calls, real test page, about $0.07 at list price)

The first Groq test failed mainly because of how coordinates were requested. The model answers in **image pixels** even when asked for 0-1000 values.

**Finding a setup (14 calls, 3 or 4 tasks each)**

| Setup | Correct |
|---|---|
| 0-1000 coordinates | 0 of 3 |
| Pixel coordinates | 2 of 3 |
| Pixel coordinates, stated final intent | 2 of 4 |
| **Pixel coordinates, stated final intent, image padded to a square** | **3 of 4** |

**Checking the best setup (24 calls: 12 tasks, twice each)**

| Measure | Result |
|---|---|
| Correct as returned | 18 of 24 (75%) |
| Correct after the vertical correction below, calculated offline | 22 of 24 (92%) |
| Complete action, p50 / p95 | 566 / 971 ms |

- **Vertical drift:** boxes were consistently a little too high, and more so lower on the page. A 1.026 vertical scale, fitted on 4 earlier answers, moved all 18 boxes inside the control they named (14 without it).
- **Remaining failure:** after clicking Search, it clicked Search again instead of stopping, in both rounds.
- **Corrections:** "click save no wait click cancel" chose the right button in both rounds. The shorter "click save no cancel" chose Save in all 4 attempts across the setups.

**M0 gate: speed met, accuracy not yet confirmed.** The 92% figure was calculated after the fact on one page layout, and temperature 0 makes repeated calls similar, so it is closer to 12 independent tasks than 24. The correction must be tested live on a different layout.

Script and raw answers: [`groq_retry.py`](../spikes/groq_retry.py), [`groq_retry.jsonl`](../spikes/groq_retry.jsonl).

## Still to measure

- Groq accuracy on a layout other than the test page. The correction was refitted to 1.042 and checked live; see [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md)
- Whether the Groq account is on a paid plan
- Gemini free-tier daily limit
- Real-voice transcription
- Push-to-talk and stop key detection
