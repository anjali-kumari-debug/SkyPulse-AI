# Benchmark Report

This report preserves the earlier experiments shown in the dashboard. The [follow-up measurements](FOLLOW_UP.md) use the revised correction window, draft limit and replay delay pairing. The original random stream could drift across modes when call counts differed.

**Two separate sets of results:**

| Set | Model | Agent version | Use it for |
|---|---|---|---|
| [Simulated](#simulated-results) | A stand-in that waits as long as Groq did in the pilot, then gives a scripted answer | Before the follow-up | Comparing the two designs |
| [Live pilot](#live-pilot) | Groq `qwen/qwen3.8-27b` | Before the [optimizations](OPTIMIZATION_REPORT.md) | Real speed and accuracy, with few samples |

**The current version has not been measured with the live model.**

## Method

**The same in both modes:** model and settings, prompt, speech recognition (Moonshine), recordings, starting page, actions, safety policy and computer.

**What differs**

| | Sequential | Concurrent |
|---|---|---|
| Screen | One screenshot per step | Watched at 15 images a second, newest kept |
| Model request | After final text and 550 ms of quiet | At the first pause in speech |
| Before acting | Checks that the instruction still holds | Also waits for 650 ms of quiet, then compares a fresh screenshot |
| Failed model request | Stops | Retries up to twice |

Retrying is an advantage for concurrent mode when the network is unreliable. The simulated model never fails, so it plays no part below.

**Tasks**

| Task | Spoken command |
|---|---|
| Single click | "Click the search button" |
| Type, then click | "Type hello in the name field and click save" |
| Scroll, then select | "Scroll down and click archive" |
| Four steps | "Type Sara in the search box, click search, scroll down, and click archive" |
| Button moves during inference | "Click the search button". Search jumps elsewhere as the model answers |
| Correction | "Click save", a pause of 0.45 s, "Actually click cancel" |
| Late correction | The same, with a pause of 0.9 s |
| 60 FPS screen, slow model | "Click the search button", with a moving strip on the page and 1.5 s added to each answer |
| Idle | Nothing is said for 15 s |

**Procedure**

- **Warm trials** share a running session and reset the page in between. The two modes take turns in a seeded random order.
- **Cold trials** each start a new process.
- **The voice is synthetic**, made with the macOS `say` command. The files are created on first use and are not in the repository. Another macOS version may produce slightly different audio.
- **Success** requires the expected input order and final page state. The scorer groups consecutive scrolls as one scroll. Idle also requires zero model calls.
- **Latency** runs from the last loud audio sample until the page has visibly changed. It covers successful trials only. A second figure counts every failed trial as 25 seconds, so that failing cannot look fast.
- **Trials interrupted by the laptop sleeping** are detected and discarded.

**Improvement** = (sequential − concurrent) / sequential × 100, using medians, with a 95% bootstrap interval.

## Simulated results

On 19 December 2026, the runner recorded **190 distinct simulated trials** on an Apple M5 Mac with 16 GB of memory and macOS 26.5. There were 160 warm spoken tasks, 20 warm idle periods and 10 cold clicks. Across the recorded trials, the simulated provider received 703 requests. Neither mode sent a request in any of the ten 15-second idle periods per mode.

### Warm tasks

Times are milliseconds from speech end to the first visible page change on successful trials. A dash means no applicable latency. The busy-screen scenario uses a page animation and adds 1.5 seconds to each model response. The observer still targets 15 FPS.

| Task | Sequential passed | Median | Concurrent passed | Median |
|---|---:|---:|---:|---:|
| Single click | 10/10 | 1,177 | 10/10 | 813 |
| Type, then click | 10/10 | 1,282 | 10/10 | 755 |
| Scroll, then select | 10/10 | 1,195 | 10/10 | 947 |
| Four steps | 10/10 | 1,200 | 10/10 | 987 |
| Button moves during inference | 0/10 | — | 10/10 | 1,413 |
| Correction after 0.45 s | 10/10 | 1,128 | 10/10 | 764 |
| Correction after 0.9 s | 10/10 | 1,165 | 1/10 | 1,034 |
| Busy screen, slow model | 10/10 | 2,702 | 10/10 | 2,300 |
| **All spoken tasks** | **70/80** | **1,201** | **71/80** | **940** |

![Latency distribution for successful warm tasks](../benchmarks/results/compare_simulated/charts/latency.png)

The concurrent median was 22% lower across successful warm tasks. The exploratory 95% bootstrap interval was 16–29% using independent resampling within modes. Success differs by task, so the two pooled distributions have different mixes. In the **61 pairs where both modes succeeded**, concurrent mode was faster in 59. The paired median saving was 355 ms. With a 25-second penalty assigned to each failure, the medians across all spoken trials were 1,229 ms sequential and 965 ms concurrent.

| Other warm measurements | Sequential | Concurrent |
|---|---:|---:|
| First visible change p95, successful tasks | 2,710 ms | 2,337 ms |
| Speech onset to first visible change, median | 3,657 ms | 3,002 ms |
| Speech end to intent completion, median | 2,803 ms | 2,133 ms |
| Successful with visible response under 1 second | 0/80 | 43/80 |
| Wrong actions / dispatched actions | 10/130 | 9/139 |
| Stale proposals prevented | 0 | 10 |
| Requests across spoken tasks | 220 | 458 |

### Failure analysis

![Correct task counts by scenario](../benchmarks/results/compare_simulated/charts/success.png)

- The sequential agent clicked empty space on all ten moving-target trials. The concurrent agent rejected ten stale proposals and reached the moved control each time.
- With a 900 ms pause, the concurrent agent clicked Save and then Cancel in nine trials. Ending on Cancel cannot reverse the extra click. Some raw times are negative because the page first changed before the speaker finished the second phrase. Those failures are excluded from successful latency measurements.
- Both modes completed all ten shorter corrections correctly. No recorded trial timed out. No failure was hidden by retrying a completed trial.

![Mean model requests per task](../benchmarks/results/compare_simulated/charts/calls.png)

Speculation cost more requests in this workload. The 21% call reduction in the [optimization study](OPTIMIZATION_REPORT.md) compares two concurrent configurations on a separate five-task workload.

### Cold starts and data integrity

All five cold clicks per mode succeeded. Mean time for a new process to become ready was 701 ms sequential and 714 ms concurrent. After the audio ended, the median to first visible change was 1,265 ms sequential and 763 ms concurrent. Startup is outside the speech-end latency.

The run resumed across multiple invocations with seed 1 and unchanged agent code. The output file was shortened during collection. I restored 26 original records from a separate copy, verified exact equality for overlapping records and ran the three missing trial slots. The final file has one entry for every planned combination of start type, mode, round and scenario. No sleep-affected trials were detected. Other local work ran during portions of the measurement. Treat small differences and resource numbers as machine-specific.

[Environment](../benchmarks/results/compare_simulated/environment.jsonl) · [Raw JSONL](../benchmarks/results/compare_simulated/trials.jsonl) · [Trials CSV](../benchmarks/results/compare_simulated/trials.csv) · [Summary CSV](../benchmarks/results/compare_simulated/summary.csv) · [Summary JSON](../benchmarks/results/compare_simulated/summary.json)

## Live pilot

19 December 2026, 18 trials, 50 model calls, about $0.07. One or two trials per task, so this is a first estimate only.

| Task | Sequential passed | Concurrent passed | Sequential median | Concurrent median |
|---|---|---|---|---|
| Click Search | 2/2 | 2/2 | 1,238 ms | 1,087 ms |
| Type in a field | 2/2 | 2/2 | 1,463 ms | 1,102 ms |
| Scroll down | 0/2 | 0/2 | 1,139 ms | 785 ms |
| "Click save, actually, click cancel" | 2/2 | 2/2 | 1,213 ms | 1,032 ms |
| Button moves during inference | 0/1 | 1/1 | Wrong place | 1,548 ms |

Here, latency ends when the first action finishes, about 30 ms before the page visibly changes. It includes every trial with a correct first action.

**In the 8 pairs where both modes were right at first:** the median was 1,250 ms sequential and **971 ms** concurrent, 22% less. None of the 8 sequential trials and **5 of the 8** concurrent ones took less than 1 second.

- **The model** took 573 ms (median) and 909 ms (p95).
- **Scrolling failed** in both modes because the model kept scrolling. After a fix, one live recheck per mode passed (1,226 and 844 ms). Those are not in the table.
- **One pair is missing**, because the run stopped at its call limit.

Raw data: [pilot](../benchmarks/results/paired_groq.jsonl), [scroll recheck](../benchmarks/results/paired_groq_scroll_fix.jsonl).

**Price:** $0.80 per million input tokens and $4.00 per million output tokens, from [Groq's model page](https://console.groq.com/docs/model/qwen/qwen3.8-27b) on 19 December 2026. A call costs about $0.0014.

## Limitations

- **The simulated model follows a script.** Simulated success rates measure scheduling and input behavior. They cannot establish visual reasoning accuracy.
- **Simulated times leave out** upload time and the cost of new connections.
- **Samples are small.** Each P99 is close to the slowest trial and should not be relied on.
- **One computer, one synthetic voice and one test page**, which was also used during development.
- **The safety policy knows this page's control names.** Other apps would not get that protection.
- **The laptop was running on battery** for at least part of the measurements.

## Reproduce

```bash
# Simulated, free, about 25 minutes. Keep the laptop open
uv run python -m benchmarks.compare --rounds 10 --cold 5 --out benchmarks/results/mine
uv run python -m benchmarks.compare_report benchmarks/results/mine

# Live. Calls are billed, and the run stops at these limits
uv run python -m benchmarks.compare --model groq --env-file .env \
    --rounds 5 --max-calls 300 --max-usd 0.45

# Summarize the recorded pilot, without model calls
uv run python -m benchmarks.paired --model groq --report
```

Add `--scenario click` to run one task, or `--seed 2` for a different order. An interrupted run continues when repeated with the same options.
