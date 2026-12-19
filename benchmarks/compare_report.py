"""Tables, CSV, JSON and charts from finished comparison trials. Makes no model calls.

    uv run python -m benchmarks.compare_report benchmarks/results/compare_simulated

Writes trials.csv, trials.json, summary.csv, summary.json and charts/*.png in that folder.
"""

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from benchmarks.compare import MODES, TIMEOUT_S
from benchmarks.scenarios import SCENARIOS

type Row = dict[str, Any]

P99_NEEDS = 100  # With fewer samples, P99 is only the slowest one or two trials.
COLORS = {"sequential": "#257de0", "concurrent": "#f47230"}
INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#efefef", "#ffffff"
LATENCIES = {
    "end_to_visible_ms": "Speech end to first visible action",
    "onset_to_visible_ms": "Speech start to first visible action",
    "task_ms": "Speech end to task finished",
}


def numbers(rows: list[Row], name: str) -> np.ndarray:
    return np.array([float(r[name]) for r in rows if r[name] is not None])


def improvement(before: np.ndarray, after: np.ndarray) -> float:
    """(baseline - optimized) / baseline * 100, on the medians."""
    old, new = np.median(before), np.median(after)
    return float((old - new) / old * 100)


def interval(before: np.ndarray, after: np.ndarray) -> tuple[float, float]:
    """95% bootstrap interval of the improvement."""
    rng = np.random.default_rng(1)
    draws = [
        improvement(rng.choice(before, len(before)), rng.choice(after, len(after)))
        for _ in range(4000)
    ]
    low, high = np.percentile(draws, [2.5, 97.5])
    return float(low), float(high)


def summarize(rows: list[Row], start: str, scenario: str, mode: str) -> Row:
    group = [
        r
        for r in rows
        if r["start"] == start
        and r["mode"] == mode
        and (r["scenario"] == scenario or (scenario == "all" and r["scenario"] != "idle"))
    ]
    passed = [r for r in group if r["success"]]
    actions = sum(r["actions"] for r in group)
    result: Row = {
        "start": start,
        "scenario": scenario,
        "mode": mode,
        "trials": len(group),
        "passed": len(passed),
        "timed_out": sum(r["timed_out"] for r in group),
        "success_rate": len(passed) / len(group) if group else None,
        "actions": actions,
        "wrong_actions": sum(r["wrong_actions"] for r in group),
        "wrong_action_rate": sum(r["wrong_actions"] for r in group) / actions if actions else None,
        "stale_prevented": sum(r["stale_prevented"] for r in group),
        "failed_requests": sum(r["failed_requests"] for r in group),
    }
    for name in LATENCIES:
        times = numbers(passed, name)
        for percent in (50, 95, 99):
            result[f"{name}_p{percent}"] = (
                float(np.percentile(times, percent)) if times.size else None
            )
    # As if every failed trial had taken until the timeout, so failing cannot look fast.
    spoken = [r for r in group if r["scenario"] != "idle"]
    penalized = [r["end_to_visible_ms"] if r["success"] else TIMEOUT_S * 1000 for r in spoken]
    result["end_to_visible_ms_p50_with_failures"] = (
        float(np.median(penalized)) if penalized else None
    )
    for name in (
        "calls",
        "tokens_in",
        "tokens_out",
        "agent_cpu_percent",
        "chrome_cpu_percent",
        "peak_memory_mb",
        "frames_captured",
        "frames_published",
        "frames_replaced",
        "frames_missed",
        "ready_ms",
    ):
        values = numbers(group, name)
        result[f"{name}_mean"] = float(values.mean()) if values.size else None
    cost = sum(r["usd"] for r in group)
    # Failed trials cost money too, so they are included.
    result["usd_per_success"] = cost / len(passed) if cost and passed else None
    waits = numbers(group, "cancel_ms")
    result["cancel_trials"] = len(waits)
    result["cancel_ms_p50"] = float(np.median(waits)) if waits.size else None
    result["cancel_ms_max"] = float(waits.max()) if waits.size else None
    return result


def write_csv(path: Path, rows: list[Row]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def _ms(value: float | None) -> str:
    return f"{value:,.0f}" if value is not None else "-"


def print_tables(rows: list[Row], summary: list[Row]) -> None:
    def find(start: str, scenario: str, mode: str) -> Row:
        return next(
            s for s in summary if (s["start"], s["scenario"], s["mode"]) == (start, scenario, mode)
        )

    for start in sorted({s["start"] for s in summary}):
        names = [s["scenario"] for s in summary if s["start"] == start and s["mode"] == MODES[0]]
        for measure, title in LATENCIES.items():
            print(f"\n### {start}: {title}, ms, successful trials\n")
            print(
                "| Scenario | Sequential n | P50 | P95 | P99 | Concurrent n | P50 | P95 | P99 "
                "| Improvement (95% interval) |\n|---|---|---|---|---|---|---|---|---|---|"
            )
            for name in names:
                if name == "idle":
                    continue
                cells = [SCENARIOS[name].title if name in SCENARIOS else "All spoken tasks"]
                samples = []
                for mode in MODES:
                    s = find(start, name, mode)
                    note = "" if s["passed"] >= P99_NEEDS else "*"
                    p99 = s[f"{measure}_p99"]
                    cells += [
                        f"{s['passed']}/{s['trials']}",
                        _ms(s[f"{measure}_p50"]),
                        _ms(s[f"{measure}_p95"]),
                        _ms(p99) + (note if p99 is not None else ""),
                    ]
                    samples.append(
                        numbers(
                            [
                                r
                                for r in rows
                                if r["success"]
                                and r["start"] == start
                                and r["mode"] == mode
                                and name in {r["scenario"], "all"}
                                and r["scenario"] != "idle"
                            ],
                            measure,
                        )
                    )
                if min(len(x) for x in samples) >= 3:
                    low, high = interval(*samples)
                    change = improvement(*samples)
                    cells.append(f"{change:.0f}% ({low:.0f} to {high:.0f})")
                else:
                    cells.append("not comparable")
                print("| " + " | ".join(cells) + " |")
        print(f"\n### {start}: reliability and resources\n")
        head = (
            "Scenario",
            "Mode",
            "Passed",
            "Timed out",
            "Wrong / all actions",
            "Stale stopped",
            "Median if failures = timeout",
            "Calls",
            "Tokens in / out",
            "Agent CPU",
            "Chrome CPU",
            "Peak MB",
            "Cancel P50 / max ms (n)",
            "Frames captured / published / replaced / missed",
            "$ per success",
        )
        print("| " + " | ".join(head) + " |\n" + "|---" * len(head) + "|")
        for name in names:
            for mode in MODES:
                s = find(start, name, mode)
                if not s["trials"]:
                    continue
                frames = [
                    s[f"frames_{k}_mean"] for k in ("captured", "published", "replaced", "missed")
                ]
                cost = s["usd_per_success"]
                cells = [
                    SCENARIOS[name].title if name in SCENARIOS else "All spoken tasks",
                    mode,
                    f"{s['passed']}/{s['trials']}",
                    str(s["timed_out"]),
                    f"{s['wrong_actions']} / {s['actions']}",
                    str(s["stale_prevented"]),
                    _ms(s["end_to_visible_ms_p50_with_failures"]),
                    f"{s['calls_mean']:.1f}",
                    f"{s['tokens_in_mean']:,.0f} / {s['tokens_out_mean']:.0f}",
                    f"{s['agent_cpu_percent_mean']:.0f}%",
                    f"{s['chrome_cpu_percent_mean']:.0f}%",
                    _ms(s["peak_memory_mb_mean"]),
                    f"{s['cancel_ms_p50']:.1f} / {s['cancel_ms_max']:.1f} ({s['cancel_trials']})"
                    if s["cancel_trials"]
                    else "-",
                    " / ".join(f"{f:.0f}" for f in frames) if frames[0] is not None else "-",
                    f"{cost:.4f}" if cost else "-",
                ]
                print("| " + " | ".join(cells) + " |")
    print(f"\n* Fewer than {P99_NEEDS} samples: nearly the slowest trial, not a reliable P99.")


def _axes(height: float, title: str, subtitle: str) -> tuple[Any, Axes]:
    layout = ConstrainedLayoutEngine(w_pad=0.15, h_pad=0.12)
    figure, axes = plt.subplots(figsize=(10, height), facecolor=SURFACE, layout=layout)
    axes.set_facecolor(SURFACE)
    figure.suptitle(title, x=0.015, ha="left", fontsize=13, fontweight="bold", color=INK)
    axes.set_title(subtitle, loc="left", fontsize=9.5, color=MUTED, pad=24)
    axes.spines[:].set_visible(False)
    axes.tick_params(length=0, colors=MUTED, labelsize=9.5)
    axes.set_axisbelow(True)
    return figure, axes


def draw(rows: list[Row], summary: list[Row], folder: Path, model: str) -> None:
    folder.mkdir(exist_ok=True)
    warm = [r for r in rows if r["start"] == "warm" and r["scenario"] != "idle"]
    names = [n for n in SCENARIOS if any(r["scenario"] == n for r in warm)]
    if not names:
        return
    places = {name: -i for i, name in enumerate(names)}
    offsets = {"sequential": 0.18, "concurrent": -0.18}
    rng = np.random.default_rng(1)
    label = f"{model}. Same recorded voice and test page."

    figure, axes = _axes(
        1.4 + 0.75 * len(names),
        "Speech end to first visible action",
        f"{model}. Each dot is a successful warm trial. Black bars mark medians.",
    )
    for mode in MODES:
        for name in names:
            times = numbers(
                [r for r in warm if (r["scenario"], r["mode"]) == (name, mode) and r["success"]],
                "end_to_visible_ms",
            )
            y = places[name] + offsets[mode]
            if not times.size:
                axes.text(
                    20, y, f"{mode}: no successful trial", va="center", fontsize=9, color=MUTED
                )
                continue
            jitter = rng.uniform(-0.08, 0.08, len(times))
            axes.scatter(
                times, y + jitter, s=34, color=COLORS[mode], alpha=0.75, linewidths=1,
                edgecolors=SURFACE, label=mode if name == names[0] else None,
            )  # fmt: skip
            middle = float(np.median(times))
            axes.plot([middle] * 2, [y - 0.15, y + 0.15], color=INK, lw=2.5)
            axes.text(
                float(times.max()) + 40, y, f"{middle:,.0f}", va="center", fontsize=9, color=INK
            )
    axes.axvline(1000, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=0)
    axes.text(1000, 0.55, "1 s target", ha="center", fontsize=9, color=MUTED)
    axes.margins(x=0.12)
    axes.set(xlim=(0, None), ylim=(-len(names) + 0.4, 0.7), xlabel="Milliseconds")
    axes.xaxis.label.set_color(MUTED)
    axes.grid(axis="x", color=GRID, lw=0.8)
    axes.set_yticks(list(places.values()), [SCENARIOS[n].title for n in names], color=INK)
    handles = [
        Line2D([], [], marker="o", ls="", ms=7, color=COLORS[m], label=m.capitalize())
        for m in MODES
    ]
    axes.legend(
        handles=handles, loc="lower right", bbox_to_anchor=(1, 1), ncols=2, frameon=False,
        labelcolor=INK, fontsize=9.5,
    )  # fmt: skip
    figure.savefig(folder / "latency.png", dpi=160)

    def bars(name: str, title: str, subtitle: str, value: str, scale: float, unit: str) -> None:
        figure, axes = _axes(1.4 + 0.7 * len(names), title, subtitle)
        for mode in MODES:
            for scenario in names:
                s = next(
                    s
                    for s in summary
                    if (s["start"], s["scenario"], s["mode"]) == ("warm", scenario, mode)
                )
                y, width = places[scenario] + offsets[mode], (s[value] or 0) * scale
                axes.barh(y, width, height=0.3, color=COLORS[mode])
                text = f"{s['passed']}/{s['trials']}" if unit == "%" else f"{width:.1f}"
                axes.text(width, y, f"  {text}", va="center", fontsize=9, color=INK)
        axes.set_yticks(list(places.values()), [SCENARIOS[n].title for n in names], color=INK)
        axes.grid(axis="x", color=GRID, lw=0.8)
        axes.margins(x=0.12)
        axes.set(xlim=(0, 112 if unit == "%" else None), xlabel=unit)
        axes.xaxis.label.set_color(MUTED)
        if unit == "%":
            axes.set_xticks(range(0, 101, 25))
        axes.legend(
            handles=[
                Rectangle((0, 0), 1, 1, color=COLORS[m], label=m.capitalize()) for m in MODES
            ],
            loc="lower right", bbox_to_anchor=(1, 1), ncols=2, frameon=False, labelcolor=INK,
            fontsize=9.5,
        )  # fmt: skip
        figure.savefig(folder / f"{name}.png", dpi=160)

    bars("success", "Tasks done correctly", f"Warm trials. {label}", "success_rate", 100, "%")
    bars("calls", "Model calls per task", f"Mean, warm trials. {label}", "calls_mean", 1, "Calls")
    plt.close("all")


def main(folder: Path) -> None:
    rows = [json.loads(line) for line in (folder / "trials.jsonl").read_text().splitlines()]
    discarded = [r for r in rows if r["slept"]]
    rows = [r for r in rows if not r["slept"]]
    summary = [
        summarize(rows, start, name, mode)
        for start in ("cold", "warm")
        for name in [*[n for n in SCENARIOS if any(
            (r["start"], r["scenario"]) == (start, n) for r in rows)], "all"]
        for mode in MODES
        if any(r["start"] == start for r in rows)
    ]  # fmt: skip
    write_csv(folder / "trials.csv", rows)
    write_csv(folder / "summary.csv", summary)
    (folder / "trials.json").write_text(json.dumps(rows, indent=1) + "\n")
    (folder / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    model = "Simulated model" if rows[0]["model"] == "simulated" else "Live model on Groq"
    print(f"{model}: {len(rows)} trials, {len(discarded)} discarded because the computer slept")
    print(f"Model calls: {sum(r['calls'] for r in rows)}, ${sum(r['usd'] for r in rows):.3f}")
    print_tables(rows, summary)
    for mode in MODES:
        for s in summary:
            if s["start"] == "cold" and s["mode"] == mode and s["scenario"] == "click":
                print(f"cold start until ready, {mode}: {s['ready_ms_mean']:,.0f} ms")
    draw(rows, summary, folder / "charts", model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    main(parser.parse_args().folder)
