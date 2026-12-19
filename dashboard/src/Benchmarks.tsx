import { useState } from "react";
import { ChartNoAxesColumn, Database } from "lucide-react";
import type { Report } from "./connection";

const modes = ["sequential", "concurrent"] as const;
const measures = ["success", "first_action_ms", "calls"] as const;
const titles = ["Task success rate", "Speech end to first action", "Model requests per task"];
const notes = ["All recorded trials", "Median of successful trials · ms", "Mean of all trials"];
const sets: Record<string, { name: string; about: string; source: string }> = {
  simulated: {
    name: "Simulated model, current version",
    about:
      "Scripted answers with response times recorded from Groq. Times end at the first visible page change.",
    source: "compare_simulated/trials.jsonl",
  },
  groq: {
    name: "Live Groq pilot, before optimizations",
    about:
      "Real model answers, one or two trials per task. Times end when the first action finishes.",
    source: "paired_groq.jsonl",
  },
};

function median(values: number[]) {
  const sorted = values.sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length ? (sorted[mid] + sorted[sorted.length - 1 - mid]) / 2 : null;
}

export function Benchmarks({ report }: { report?: Report }) {
  const [selected, setSelected] = useState("");
  if (!report || !report.rows.length)
    return (
      <section className="panel noReport" role="status">
        {report?.error || (report ? "No benchmark runs available." : "Loading benchmark results…")}
      </section>
    );
  const models = [...new Set(report.rows.map((row) => row.model))];
  const model = models.includes(selected) ? selected : models[0];
  const rows = report.rows.filter((row) => row.model === model);
  const tasks = [...new Set(rows.map((row) => row.task))];
  const set = sets[model];
  return (
    <>
      <div className="toolbar">
        <h1>Benchmark comparison</h1>
        <label>
          Results{" "}
          <select value={model} onChange={(e) => setSelected(e.target.value)}>
            {models.map((m) => (
              <option key={m} value={m}>
                {sets[m]?.name ?? m}
              </option>
            ))}
          </select>
        </label>
      </div>
      <div className="reportInfo">
        <span>
          <Database size={15} /> {rows.length} recorded trials · {tasks.length} tasks
        </span>
        <span>
          <i /> Sequential <i /> Concurrent
        </span>
      </div>
      <div className="charts">
        {measures.map((metric, index) => {
          const series = tasks.map((task) =>
            modes.map((mode) => {
              const group = rows.filter((r) => r.task === task && r.mode === mode);
              if (!group.length) return null;
              if (metric === "success")
                return (group.filter((r) => r.success).length * 100) / group.length;
              if (metric === "calls")
                return group.reduce((sum, r) => sum + r.calls, 0) / group.length;
              return median(
                group.flatMap((r) => (r.success && r[metric] != null ? [r[metric]] : [])),
              );
            }),
          );
          const max = metric === "success" ? 100 : Math.max(1, ...series.flat().map((n) => n ?? 0));
          return (
            <section key={metric} className="panel chart">
              <h2>
                <ChartNoAxesColumn />
                {titles[index]}
              </h2>
              <p>{notes[index]}</p>
              {series.map((pair, i) => (
                <div key={tasks[i]} className="group">
                  <strong>{tasks[i]}</strong>
                  {pair.map((value, j) => (
                    <div className="bar" key={j}>
                      <span className="sr-only">{modes[j]}</span>
                      <div className="track">
                        <div style={{ width: ((value ?? 0) / max) * 100 + "%" }} />
                      </div>
                      <code>
                        {value === null
                          ? "—"
                          : metric === "calls"
                            ? value.toFixed(1)
                            : Math.round(value).toLocaleString() +
                              (metric === "success" ? "%" : "")}
                      </code>
                    </div>
                  ))}
                </div>
              ))}
            </section>
          );
        })}
      </div>
      <p className="source">
        {set?.about} The voice is synthetic. A dash means no successful trial. &nbsp;·&nbsp; Source
        · benchmarks/results/{set?.source}
      </p>
    </>
  );
}
