# SkyPulse AI performance benchmarks

**The concurrent agent responded faster in all 21 simulated pairs where both agents completed the task correctly.** The median saving was **314 ms** from the end of speech to the first visible change. The concurrent agent also recovered from three moving buttons that the sequential agent missed. It made 92 model requests compared with 63, and its overall median visible response still exceeded one second.

[Architecture](docs/ARCHITECTURE.md) · [Trial records](benchmarks/results/paired_steps/trials.jsonl) · [Environment](benchmarks/results/paired_steps/environment.jsonl) · [Live pilot](#live-groq-pilot)

## Controlled comparison

On 19 December 2026, I ran 56 trials on an Apple M5 Mac with 16 GB of memory, macOS 26.5 and Python 3.12.16. Both modes used the same synthetic voice recordings, local Moonshine transcription, isolated Chrome page and scripted responses. The replay matched simulated delays by scenario, round, start type and completed action count. Extra requests could therefore no longer shift the delay sequence for later steps.

The sequential agent waits for a final transcript before taking a screenshot. The concurrent agent listens and observes in parallel, can start a request on a stable draft, and checks the target again before acting. The comparison measures the combined effect of these choices.

Each mode ran eight spoken scenarios three times in a warm session, one cold click and three 15-second idle periods. The tasks covered clicking, typing, scrolling, a four-step instruction, a moving target, two correction timings and a busy screen with a slow model. A pass required the expected action sequence and final page state, with no wrong action or timeout.

| Warm spoken trials | Sequential | Concurrent |
|---|---:|---:|
| Correct tasks | 21/24 (87.5%) | 24/24 (100%) |
| Correct with a visible change under 1 second | 1/24 | 9/24 |
| Wrong clicks | 3 | 0 |
| Stale proposals rejected | 0 | 3 |
| Model requests, including failed tasks | 63 | 92 |
| Requests per minute of recorded trial time | 29.8 | 48.2 |

Both cold clicks succeeded. Neither mode made a model request in any idle period.

### Latency in milliseconds

The clock starts at the last loud speech sample. The first action ends when the input call returns. The first visible change ends when the browser paints the effect. Task time ends when the agent finishes the instruction. Percentiles use linear interpolation over successful warm spoken trials only.

| Endpoint | Sequential p50 | p95 | p99 | Concurrent p50 | p95 | p99 |
|---|---:|---:|---:|---:|---:|---:|
| First action | 1,317 | 2,720 | 2,816 | 1,073 | 2,381 | 2,484 |
| First visible change | 1,329 | 2,743 | 2,837 | 1,096 | 2,400 | 2,512 |
| Task completion | 2,814 | 5,041 | 5,074 | 2,113 | 4,509 | 4,553 |

The **17.5% lower median** for visible response compares 21 sequential successes with 24 concurrent successes. The sequential sample excludes all three moving targets. Matching only successful pairs by scenario and round gives 21 observations per mode. The 314 ms saving above is the median of the individual differences. With samples this small, p99 is close to the largest observation.

![First visible response time by spoken task and mode](benchmarks/results/paired_steps/charts/latency.png)

### Resource use and corrections

- The concurrent observer captured 1,716 frames and missed zero scheduled capture ticks. New frames replaced 211 older frames in the buffer. Sequential mode takes screenshots on demand and has no comparable continuous capture counter.
- Across 20 measured cancellations, the median time from instruction replacement to the end of the obsolete request was 0.26 ms. This measures local cancellation in the simulation. Sequential mode recorded no cancellations.
- In the [earlier simulation](docs/BENCHMARK_REPORT.md), the concurrent agent clicked Save before Cancel in 9 of 10 late corrections. After extending the quiet period for Save, both modes clicked only Cancel in all three broad and seven [targeted rechecks](benchmarks/results/late_recheck/trials.jsonl) with the same 900 ms pause.
- In [one round without speculative requests](docs/FOLLOW_UP.md), the concurrent agent used 24 calls instead of 30 and still completed 8/8 tasks. Median visible latency rose from 1,168 to 1,197 ms. More rounds would help determine whether that trade-off holds.

## Live Groq pilot

This earlier pilot used Groq’s `qwen/qwen3.8-27b` before the scheduling changes. It measured time from speech end to first **action completion**. Eight pairs had a correct first action in both modes. Full task success additionally required the agent to finish correctly.

| Metric | Sequential | Concurrent |
|---|---:|---:|
| Median first action across eight matched pairs | 1,250 ms | 971 ms |
| Matched first actions under 1 second | 0/8 | 5/8 |
| Full task successes | 6/9 | 7/9 |
| Model calls | 22 | 28 |
| Estimated total cost | $0.0349 | $0.0366 |
| Estimated cost per successful task, including failures | $0.0058 | $0.0052 |

The median first action was about 22% faster. Both modes kept scrolling in two trials each. The sequential agent also missed the moving target. Cost uses the recorded dollar estimates for all calls divided by the number of fully successful tasks. The [scroll fix recheck](benchmarks/results/paired_groq_scroll_fix.jsonl) passed once per mode and is excluded from the [pilot data](benchmarks/results/paired_groq.jsonl).

## Reproduction and limits

Follow the [macOS setup instructions](README.md#quick-start). From the repository root, use a fresh output directory for each run.

```bash
uv run --locked python -m benchmarks.compare --model simulated --rounds 3 --cold 1 --seed 1 --out benchmarks/results/mine/paired
uv run --locked python -m benchmarks.compare_report benchmarks/results/mine/paired
```

The [follow-up notes](docs/FOLLOW_UP.md) describe the working tree used during collection and the additional correction and speculation experiments. The [original report](docs/BENCHMARK_REPORT.md) covers the separate 190-trial simulation, pilot pricing and reproduction steps.

The replay tests timing and execution with one synthetic voice and a controlled page. It cannot establish live visual reasoning accuracy or reliability with human speech. The revised scheduler still needs a live evaluation. Consistent sub-second visible response remains an open goal.
