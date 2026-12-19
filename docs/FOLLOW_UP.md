# Voice scheduling follow-up

19 December 2026 · Apple M5 · macOS 26.5 · Python 3.12.16

The [earlier evaluation](BENCHMARK_REPORT.md) exposed two problems. Concurrent mode often acted on Save before a late correction, and extra speculative calls advanced the replay delay sequence. The new scheduler prepares one stable draft per utterance and waits longer before dispatching Save and sensitive voice commands. Both modes now draw a repeatable simulated delay per seed, start type, round, scenario and completed action count. Requests for the same logical step reuse that delay. This simplifies real network variability.

## Three rounds on the full workload

The [56 trials](../benchmarks/results/paired_steps/trials.jsonl) used synthesized speech, local Moonshine recognition, isolated Chrome and scripted model answers. Latency runs from speech end to the first visible effect. Percentiles use successful warm spoken tasks only, with linear interpolation. Success and call counts include failures.

| Warm spoken metric | Sequential | Concurrent |
|---|---:|---:|
| Correct | 21/24 | 24/24 |
| Correct in under one second | 1/24 | 9/24 |
| Median | 1,329 ms | 1,096 ms |
| p95 | 2,743 ms | 2,400 ms |
| Requests | 63 | 92 |
| Wrong actions | 3 | 0 |

Both cold clicks succeeded. All six 15-second idle trials made zero requests. Sequential mode missed the moving target in all three rounds. Its latency distribution therefore excludes that task. Concurrent mode still made more requests and missed the sub-second median target.

![First visible change by task in the paired replay](../benchmarks/results/paired_steps/charts/latency.png)

[Task success](../benchmarks/results/paired_steps/charts/success.png) · [Requests per task](../benchmarks/results/paired_steps/charts/calls.png)

## Late corrections and request cost

The speaker paused 900 ms between Save and the correction to Cancel. Both modes dispatched only Cancel in all three broad rounds and all seven [targeted rounds](../benchmarks/results/late_recheck/trials.jsonl). The targeted run used 28 concurrent requests versus 14 sequential. These ten cases per mode cover one synthesized phrase and pause length. They cannot establish safety for arbitrary corrections.

In the [18-trial run without speculation](../benchmarks/results/no_speculation/trials.jsonl), concurrent mode completed 8/8 spoken tasks using 24 calls. With speculation, the matching first round completed 8/8 using 30 calls. Waiting for final text saved six requests (20%). The respective medians were 1,197 and 1,168 ms. Each got three tasks under one second. This single round cannot establish a reliable latency advantage. Sequential mode used 21 calls and missed the moving button in each run. Both idle trials without speculation made zero calls.

## Scope and reproduction

The runs used local changes on top of c66420d. The first two processes started before the additional guard against a brief sound shortening the quiet timer. The final process includes that guard. Some local tests ran concurrently. Timing differences across runs are exploratory. The [historical charts](BENCHMARK_REPORT.md) use the original sampling method and a larger workload. They cannot isolate the effect of these changes.

Use fresh output directories. The runner checks model, sampling scheme, seed, overrides and idle duration before resuming. Check the code revision and local configuration separately.

```bash
uv run --locked python -m benchmarks.compare --model simulated --rounds 3 --cold 1 --seed 1 --out benchmarks/results/mine/paired
uv run --locked python -m benchmarks.compare --model simulated --scenario late_correction --rounds 7 --cold 0 --seed 2 --out benchmarks/results/mine/late
uv run --locked python -m benchmarks.compare --model simulated --rounds 1 --cold 0 --seed 1 --set speculate=false --out benchmarks/results/mine/final_only
uv run --locked python -m benchmarks.compare_report benchmarks/results/mine/paired
```

These runs provide no live model accuracy or human microphone evidence. See [verification](TEST_REPORT.md) for the separate hardware checks.
