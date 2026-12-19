import { useState } from "react";
import { ChartNoAxesColumn, Database } from "lucide-react";
import type { Report } from "./connection";

const modes = ["sequential", "concurrent"] as const;
const measures = ["first_action_ms", "total_ms", "success"] as const;
const titles = ["First action latency", "Total duration", "Task success rate"];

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
  const delays = [...new Set(rows.map((row) => row.chunk_delay_s * 1000))];
  return (
    <>
      <div className="toolbar">
        <h1>Benchmark comparison</h1>
        <label>
          Model{" "}
          <select value={model} onChange={(e) => setSelected(e.target.value)}>
            {models.map((m) => (
              <option key={m} value={m}>
                {m === "mock" ? "Mock model" : m}
              </option>
            ))}
          </select>
        </label>
      </div>
      <div className="reportInfo">
        <span>
          <Database size={15} /> {rows.length} recorded runs · {tasks.length} tasks{" "}
          {model === "mock" && "· " + delays.join(", ") + " ms mock chunk delay"}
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
              if (metric === "success")
                return group.length
                  ? (group.filter((r) => r.success).length * 100) / group.length
                  : null;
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
              <p>
                {metric === "success" ? "All recorded attempts" : "Median of successful runs · ms"}
              </p>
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
                          : Math.round(value).toLocaleString() + (metric === "success" ? "%" : "")}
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
        Source · benchmarks/results/mode_demo.jsonl &nbsp;·&nbsp; A dash means no eligible sample.
        These demo runs are separate from the live session.
      </p>
    </>
  );
}
