# Optimization Report

**Result:** the median time from the end of speech to the finished action fell from **916 ms to 805 ms** in concurrent mode, with 21% fewer model calls. These are simulated-model measurements. The optimized version has not been measured with the live model.

## How it was measured

Everything is real except the model's answers: Chrome, speech recognition, the agent, and Groq request building and response reading. Groq's servers are replaced by a [local stand-in](../benchmarks/replay.py) that waits for response times recorded in the [live pilot](BENCHMARK_REPORT.md). This makes before and after runs free and equal, but it cannot show changes in the model's speed or accuracy.

Each run covers 5 voice tasks, 6 times each, with a synthetic macOS voice on a MacBook Air (Apple M5, 16 GB). The laptop switched between battery and charger during the session.

## Where the time went before

Medians, in milliseconds.

| Stage | Sequential | Concurrent |
|---|---|---|
| Audio capture | 32 per chunk | 32 per chunk |
| Speech recognition, from the end of speech | 352 | 365 |
| Intent scheduling | 0.2 | < 0.1 |
| Screen capture | 52 | In the background |
| Image and prompt preparation | 2.3 | 1.6 |
| Provider preparation (padding, base64, JSON) | 4.0 | 3.0 |
| Model, first token | 578 | 577 |
| Model, first complete valid action | 578 | 577 |
| Waiting for permission to act | 0 | 0 |
| Action checks | 3.4 | 36 (p95 68) |
| Desktop execution | 5.1 | 5.0 |
| Action sent until visible | 42 | 38 |

Concurrent stages overlap, so they do not add up to the total. A real microphone adds its own delay, which these recordings skip. The driver reports 43 ms for this Mac's microphone.

**Bottlenecks, largest first**

1. **The model**, at about 580 ms. The whole answer arrives at nearly the same moment as its first token.
2. **The wait before asking it.** The agent waited for text to stay unchanged for 200 ms.
3. **Action checks** in concurrent mode. The fresh screenshot took 33 ms, or 47 ms when it collided with the observer.

The 550 ms quiet period, which leaves time for a correction, was never the last thing to finish (0 of 30 trials). Shortening it would have saved nothing. Change 5 makes it longer.

## Changes, one at a time

All trials passed before and after each change, except the sequential "moving button" case, which fails by design.

| Change | Before → after, concurrent median | Median saving (95% interval) | Model calls |
|---|---|---|---|
| 1. Prepare after 50 ms of unchanged text instead of 200 ms | 916 → 793 ms | 145 ms (130 to 154) | 98 → 150 |
| 2. Prepare only when the sound pauses for 80 ms | 793 → 814 ms | -10 ms (-21 to -1) | 150 → **81** |
| 3. Take screenshots through Chrome's own protocol | 814 → 811 ms | 3 ms (-8 to 18), not significant | 81 → 88 |
| 4. HTTP/2 | Measured separately, see below | | |
| 5. Wait for 650 ms of quiet before acting, instead of 550 ms | 811 → 805 ms | 1 ms (-10 to 9), no measurable cost | 88 → 77 |
| **All together** | **916 → 805 ms** | **141 ms (102 to 151)** | **98 → 77** |

The 95th percentile fell from 1,691 to 1,528 ms, and trials under 1 second rose from 19 to 23 of 30. The number of calls varies a little between runs.

Sequential mode shares changes 3 and 4. Its median fell from 1,205 to 1,184 ms.

### 1 and 2. Start preparing at the first pause

- **Trade-off:** change 1 alone made 53% more calls, because it guessed after every word. Change 2 gives back 10 ms to remove them.
- **Safety:** preparing never allows acting. An action still needs final text and the quiet period.

### 3. Faster screenshots

- **Effect:** sequential capture fell from 52 to 28 ms, and the p95 of concurrent checks from 63 to 36 ms. End to end, sequential gained 18 ms (14 to 28). Concurrent did not gain measurably.
- **Safety:** 400 screenshots taken right after a page change, 200 of them while the observer was also capturing, all showed the new content. A regression test keeps checking this.
- **A bug it introduced, now fixed:** if the page reloaded during a screenshot, Chrome never answered, and the agent saw nothing for 5 seconds. This happened in 51 of 80 deliberate attempts. It now falls back to the slower method after 150 ms, and 0 of 80 hang.
- **Trade-off:** the test page now hides the blinking text cursor, which would look like a changed target.

### 4. HTTP/2

Cancelling an HTTP/1.1 request closes its connection, so the next request pays for a new one. Concurrent mode cancels often. Measured against Groq's real server with the free list-models request, 20 times each:

| | Reused connection | After a cancelled request |
|---|---|---|
| HTTP/1.1 | 312 ms | 356 ms |
| HTTP/2 | 297 ms | **285 ms** |

- **Effect:** about 70 ms less after a cancellation. The simulated totals do not include this saving.
- **Trade-off:** three small extra packages.
- Connections stayed usable after 280 seconds idle in both versions.

### 5. A longer quiet period, because speed exposed a safety bug

After changes 1 to 3, "Click save, actually, click cancel" clicked Save **and** Cancel in 1 of 7 repeated test runs. The sentence has a natural pause of 608 ms, but the agent waited for only 550 ms of quiet. The slower version was rarely ready to act in those 58 ms. The faster one sometimes was.

- **Fix:** concurrent mode now waits for 650 ms. The same sentence then passed 40 of 40 times, half of them with a nearly instant model.
- **Cost:** none measurable, because the model usually takes longer than that anyway. With a faster model, it would become the limit.
- **Baseline:** sequential mode keeps 550 ms. It checks for corrections again after its model call, and slowing it down would make the comparison unfair.

## All 13 techniques

| Technique | Status |
|---|---|
| Latest-frame replacement | Already in place. A 2 FPS reader of a 30 FPS screen never got an outdated frame |
| Screen change detection | Already in place. An idle screen makes no model calls |
| Resizing and cropping | Not done. Groq counts every image as 2,048 tokens, whatever its size. The effect on speed and accuracy needs live tests |
| Connection reuse | **Improved** with HTTP/2 |
| Prompt caching | Not available. [Groq's documentation](https://console.groq.com/docs/prompt-caching) does not list this model |
| Compact action schema | Not done. Answers are already about 53 tokens. Shorter ones need live accuracy tests |
| Streaming command parsing | Already in place. Saves only about 2 ms with Groq |
| Event coalescing | **Improved** by waiting for a pause |
| Obsolete inference cancellation | Already in place. Now keeps the connection open |
| Non-blocking image processing | Already in place |
| Removing serialization | Not worth it. Preparation and serialization take under 7 ms in total |
| Fewer redundant requests | **Improved** by waiting for a pause |
| Preparation during speech | **Improved** by starting earlier |

## Is it consistently under 1 second?

**No.** In simulation, 23 of 30 trials were under 1 second. In the [live pilot](BENCHMARK_REPORT.md), before these changes, it was 5 of 8. What stands in the way:

- **The model's slow answers.** Its recorded p95 is 909 ms, which leaves almost nothing for the rest.
- **Retries.** When a button moves, the agent must ask again. That takes about 1.5 seconds.
- **The quiet period.** It sets a floor of about 0.7 seconds, whatever the model's speed.

The next gain has to come from the model call itself: a smaller image, a shorter answer or a faster host.

## Reproduce

```bash
uv run python -m benchmarks.paired --model replay --rounds 6 --out new.jsonl
uv run python -m benchmarks.stages benchmarks/results/optimization/0_before.jsonl new.jsonl

# Free, but needs a Groq key
uv run python -m benchmarks.connection --env-file .env
```

Raw data: [benchmarks/results/optimization](../benchmarks/results/optimization).
