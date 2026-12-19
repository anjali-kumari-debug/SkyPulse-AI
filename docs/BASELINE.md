# Sequential Baseline: Measured Behavior

Measured 18 December 2026 on a MacBook Air (Apple M5, 16 GB, macOS 26.5), using headless Google Chrome and `gemini-3.5-flash-lite` on the free tier.

**This is a small demonstration, not the final benchmark.** It covers 7 tasks, run twice in one sitting, for 14 runs and 33 model calls.

## Summary

The sequential pipeline works end to end, but it is slow and fragile with this model. The median time to the first action was **2.9 seconds**, about 98% of it spent waiting for the model. Half of the runs ended early because Gemini returned HTTP 503.

## How it works

```mermaid
flowchart LR
    A[Capture] --> B[Prepare] --> C[Model: wait for<br/>complete response] --> D[Validate] --> E{Action}
    E -->|stop| Z[Finish]
    E -->|dry run| Z
    E -->|live| F[Execute] --> G[Observe] --> A
```

Nothing overlaps. The agent takes a new screenshot for every step, up to 5 steps.

## Results by task

Success means the test page received exactly what was asked and nothing extra. It is judged from the page's own events, not from what the model says.

| Task | Instruction | Correct runs | Notes |
|---|---|---|---|
| Click | "click the search button" | 2 of 2 | |
| Type | "type hello in the name field" | 2 of 2 | |
| Two steps | "enter asha as the name and save" | 2 of 2 | |
| Correction | "click save no cancel" | 1 of 2 | Once, it clicked Cancel three times, then **Save**, then Cancel |
| Scroll | "scroll down" | 1 of 2 | One run failed with HTTP 503 before acting |
| Key | "press tab" | 1 of 2 | Once, it pressed Tab twice |
| **Total, ordinary tasks** | | **9 of 12** | |
| Button moves during inference | "click the search button" | **0 of 2** | Clicked empty space, then reported success |

## Timing

| Measure | Samples | Median | Range |
|---|---|---|---|
| **Instruction to first action** | 13 | **2,873 ms** | 1,390–7,382 ms |
| Total, runs the model finished | 6 | 5,917 ms | 3,738–17,786 ms |

| Stage | Samples | Median | Range |
|---|---|---|---|
| Capture | 33 | 30 ms | 24–47 ms |
| Prepare input | 33 | 2 ms | 1–2 ms |
| **Model, complete response** | 26 | **2,226 ms** | 1,341–7,331 ms |
| Validate | 26 | 0.1 ms | 0.0–0.2 ms |
| Execute | 20 | 4 ms | 2–14 ms |
| Observe, including a 200 ms settling delay | 20 | 238 ms | 227–248 ms |

- Times use `time.perf_counter_ns()`. The first-action time ends when the browser accepts the action.
- Instructions were typed, so **speech time is not included**.
- The 7 failed model calls are excluded from the model row.
- There are too few samples for p95 or p99.

## Limitations observed

1. **It acts on an outdated screen.** When the button moved during inference, both clicks missed. The model then saw its own action history and declared the task complete.
2. **"Completed" does not mean "correct".** It means only that the model chose to stop.
3. **Repeated actions.** The model sometimes repeats an action it was told is done. For "click save no cancel", this led to a click on the wrong button.
4. **Every task needs an extra model call** to decide that it has finished.
5. **Provider errors end the run.** 7 of 14 runs ended with HTTP 503, mostly after the requested action had already been performed. Requests are not retried, because retries would hide latency.
6. **It is unresponsive to new instructions** until the run ends. Only the emergency stop can interrupt it.

Items 1 and 6 are the behavior the concurrent agent is meant to improve. Items 3 and 5 come from the model and provider, so concurrency will not fix them.

## Scope of these results

- Input goes to a controlled Chrome window, not through macOS. Native capture and input timings will differ.
- The test page is simple, with large, clearly labelled controls.
- Round 2 was not independent of provider load, which appeared high throughout.

## Reproduce

```bash
uv run python benchmarks/baseline_demo.py --model gemini --rounds 2 --pause 15 --headless
```

Raw data: [`baseline_demo.jsonl`](../benchmarks/results/baseline_demo.jsonl). New runs are appended to that file.

The checks for "correction" and "key" were tightened after this run to reject extra actions. The raw file therefore marks round 2 of "correction" and round 1 of "key" as successful, while the table above counts them as failures.
