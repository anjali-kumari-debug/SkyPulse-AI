# Engineering findings

## 1. What I built

I built two versions of a voice-controlled agent for a local Chrome directory. Both can search, type, click, scroll and press keys. They share the speech recognizer, model adapter, prompt, command schema and execution policy. This gave me a way to isolate the effects of scheduling and screen freshness.

The sequential version waits for final text, captures the page and asks for the next step. The concurrent version maintains the latest image and a versioned intent while inference runs. A single executor checks each proposal before it can reach the page. I also built a [dashboard](DASHBOARD.md) and a [paired benchmark](BENCHMARK_REPORT.md) that feeds the same synthetic speech to both versions.

## 2. Where the time went

I measured from the last loud audio sample and traced the request, first valid command, dispatch and page update separately. In the [initial replay](../benchmarks/results/optimization/0_before.jsonl), the model delay dominated. The timing came from a live pilot and the local replay supplied scripted answers.

| Stage | Initial concurrent measurement | Implication |
|---|---:|---|
| First valid model action | 577 ms median | Overlap the request with speech finalization where possible |
| Text stability timer | 200 ms setting | Try an earlier request on a pause |
| End of speech to final text | 365 ms median | Require final text for execution but allow earlier preparation |
| Action checks | 36 ms median, 68 ms p95 | Measure capture costs before reducing protection |
| Image and prompt preparation | 1.6 ms median | Little room for gain |

These stages overlap. Adding their medians would overstate end-to-end latency.

## 3. What I changed

1. I reduced the stable-text delay from 200 to 50 ms. A partial transcript can trigger preparation but cannot authorize input.
2. I required an 80 ms pause in loud audio before preparing a speculative request. Continuing speech often changes the text.
3. I used Chrome DevTools Protocol for screenshots and kept Playwright capture as a timeout fallback.
4. I enabled HTTP/2 for Groq so a cancelled stream can leave the connection available for subsequent requests.
5. I increased the concurrent quiet window from 550 to 650 ms after observing a correction race. Sequential mode keeps its 550 ms wait before inference.

## 4. Which changes mattered most

Earlier inference produced the biggest latency improvement. Across matched replay trials it saved a median **145 ms**, but model calls rose from 98 to 150. Adding the pause check brought calls down to 81. The final configuration used **77 calls**, 21% fewer than the initial 98.

The concurrent median fell from **916 to 805 ms**. The difference between those two medians is 111 ms. Taking the difference within each of the 30 matched pairs first gives a median saving of 141 ms. The [optimization report](OPTIMIZATION_REPORT.md) explains both measures and the individual experiments.

Faster screenshots helped sequential mode more because continuous observation already hid much of that work in concurrent mode. In a separate [connection experiment](../benchmarks/results/optimization/4_connection.txt), a request following cancellation took 356 ms over HTTP/1.1 and 285 ms over HTTP/2 at the median. That experiment measured a model-list request, so I excluded it from the inference speedup calculation.

## 5. What was difficult

- **Faster dispatch exposed a correction race.** In one of seven repetitions, the agent clicked both Save and Cancel. A natural 608 ms pause exceeded the original 550 ms guard. After increasing it, the same phrase passed 40 repetitions. A 900 ms pause can still leave time for the original click.
- **A page reload could stall capture.** Chrome sometimes left a screenshot request unanswered. A 150 ms deadline now switches to Playwright capture. The original five-second stall was easy to miss in the median.
- **A correct first input could still fail the task.** Groq kept requesting another scroll. Both modes now recognize when a single requested scroll or key press completes the instruction.
- **Model coordinates needed calibration.** Groq predicted boxes too high on this layout. The adapter pads the image and maps coordinates back to the shared schema. I have only validated that adjustment on the demo page.

## 6. What I learned

The most useful diagnostic was the sequence of user intent, model proposal and actual page input. A model can report completion after clicking empty space. I needed the page's own event log to detect that failure. I also needed a trial where the user corrects themselves *after* a realistic pause. A test that always delivers both phrases before the first model answer misses the race.

Cancellation alone cannot guarantee safety. A provider can still deliver a late answer. Checking the intent version again at dispatch protects against that response. Once an input reaches the page, changing the version cannot retract it.

## 7. Did I achieve sub-second response?

**Sometimes. I have not demonstrated a consistent sub-second guarantee.** In the [live Groq pilot](../benchmarks/results/paired_groq.jsonl), eight matched pairs had correct initial input in both modes. Concurrent mode completed the first action in a median of 971 ms, with 5/8 under one second. Sequential mode took 1,250 ms, with 0/8 under one second. Full task success across all nine attempts per mode was 7/9 concurrent and 6/9 sequential.

The later [optimized replay](../benchmarks/results/optimization/4_final.jsonl) reached 805 ms and 23/30 under a second for concurrent action completion. Its p95 was 1,528 ms. The [broader simulated comparison](BENCHMARK_REPORT.md#simulated-results) measures when the page visibly changes, a later endpoint. Across 80 warm spoken tasks per mode, I measured a median of 940 ms on the 71 successful concurrent tasks and 1,201 ms on the 70 successful sequential tasks. Concurrent mode completed 43 tasks with a visible response under a second. It caught every moving target but clicked Save before Cancel in 9 of 10 late corrections. The concurrent agent also made 458 model requests versus 220 sequentially. On this workload, better responsiveness came with a higher request count.

Neither replay measures the accuracy or network latency of the optimized code against a live model. All speech here was synthesized.

I then limited preparation to one stable draft per utterance and gave Save and sensitive voice commands more time for corrections. I paired simulated delays by completed actions so an extra request could no longer shift the next task’s timing. In the [smaller follow-up](FOLLOW_UP.md), concurrent mode got all 24 warm tasks right. Only nine were under one second. I would not claim consistent sub-second performance.

## 8. What I would improve next

1. Repeat the paired live experiment on a fixed revision with a defined cost ceiling. Report task success, first visible change and tail latency together.
2. Test human speakers in quiet and noisy rooms, including varying pauses before corrections. Inspect the first unintended action separately from the final state.
3. Require explicit confirmation for actions that cannot be reversed. Explore undo for supported reversible edits.
4. Test visual grounding with a live provider on the relocated field and the single-button AppKit demo. The local checks use known coordinates.
