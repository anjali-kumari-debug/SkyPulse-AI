import { useEffect, useRef, useState, type ReactNode } from "react";
import { createRoot } from "react-dom/client";
import {
  Activity,
  AlertCircle,
  ArrowRight,
  AudioLines,
  Boxes,
  ChartColumn,
  CheckCircle2,
  ChevronDown,
  CirclePause,
  CircleX,
  Clock3,
  Cpu,
  Expand,
  Frame,
  GitFork,
  Goal,
  Layers,
  ListOrdered,
  LoaderCircle,
  LockKeyhole,
  Mic,
  Monitor,
  MousePointer2,
  OctagonX,
  Pause,
  Play,
  ScanLine,
  Settings2,
  Timer,
  VideoOff,
  WifiOff,
  X,
  type LucideIcon,
} from "lucide-react";
import { useSession, type Mode, type Snapshot } from "./connection";
import { Benchmarks } from "./Benchmarks";
import "@fontsource-variable/inter";
import "./style.css";

const cap = (s: string) => s.charAt(0).toUpperCase() + s.slice(1).replaceAll("_", " ");
const ms = (n: number) => (n < 1 ? n.toFixed(2) : n.toFixed(1));
function duration(n: number, precise = false) {
  const pad = (value: number) => String(Math.floor(value)).padStart(2, "0");
  return (
    [pad(n / 3600000), pad((n / 60000) % 60), pad((n / 1000) % 60)].join(":") +
    (precise ? "." + String(Math.floor(n % 1000)).padStart(3, "0") : "")
  );
}
type Session = ReturnType<typeof useSession>;
type Data = { data?: Snapshot };

function Dialog({
  title,
  close,
  children,
}: {
  title: string;
  close: () => void;
  children: ReactNode;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    ref.current?.showModal();
  }, []);
  return (
    <dialog
      ref={ref}
      aria-label={title}
      onCancel={close}
      onClick={(e) => {
        if (e.target === ref.current) close();
      }}
    >
      <div>
        <div className="panelHead">
          <h2>{title}</h2>
          <button aria-label="Close" className="icon" onClick={close}>
            <X />
          </button>
        </div>
        {children}
      </div>
    </dialog>
  );
}

function Controls({ session }: { session: Session }) {
  const { data, send } = session;
  const [choice, setChoice] = useState<Mode>();
  const status = data?.status;
  const ready = !!status && ["idle", "stopped", "error"].includes(status);
  const paused = status === "paused";
  const mode = ready && choice ? choice : data?.mode;
  const busy = status === "starting" || status === "stopping" || status === "pausing";
  return (
    <div className="toolbar">
      <div className="heading">
        <h1>Agent overview</h1>
        <span className={"badge " + status}>
          <i />
          {status ? cap(status) : session.link}
        </span>
      </div>
      <div className="controls">
        <div className="switch" role="group" aria-label="Execution mode">
          {(["sequential", "concurrent"] as const).map((item) => (
            <button
              key={item}
              aria-pressed={mode === item}
              onClick={() => setChoice(item)}
              disabled={!ready}
            >
              {item === "sequential" ? <ListOrdered /> : <GitFork className="fork" />}
              {cap(item)}
            </button>
          ))}
        </div>
        <div className="buttons">
          <button
            className="primary"
            disabled={!ready && !paused}
            onClick={() => send(paused ? "resume" : "start", mode)}
          >
            {busy ? <LoaderCircle className="spin" /> : <Play fill="currentColor" />}
            {paused ? "Resume" : "Start"}
          </button>
          <button
            className="pause"
            disabled={status !== "running"}
            onClick={() => send("pause")}
            title="Cancel pending work and release devices"
          >
            <Pause fill="currentColor" /> Pause
          </button>
          <button
            className="stop"
            disabled={!data || ready || status === "stopping"}
            onClick={() => send("stop")}
          >
            <OctagonX />
            Emergency stop
          </button>
        </div>
      </div>
    </div>
  );
}

const metrics: [string, LucideIcon, string, string][] = [
  [
    "Capture rate",
    ScanLine,
    "FPS",
    "Observer capture rate or sequential captures in the last second",
  ],
  ["Dropped frames", Frame, "", "Unread frames overwritten plus missed capture slots"],
  ["Model requests", Cpu, "", "Includes speculative inference and retries"],
  ["Latest action latency", Timer, "ms", "Request start to last completed action"],
];
function Trend({ values, index }: { values: number[]; index: number }) {
  if (values.length < 2) return null;
  const low = Math.min(...values),
    high = Math.max(...values);
  const points = values
    .map(
      (v, i) =>
        (i * 108) / (values.length - 1) +
        "," +
        (high === low ? 22 : 30 - (26 * (v - low)) / (high - low)),
    )
    .join(" ");
  return (
    <svg className="spark" viewBox="0 0 108 36" aria-hidden="true">
      <defs>
        <linearGradient id={"fill" + index} x1="0" y1="0" x2="0" y2="1">
          <stop stopColor="currentColor" stopOpacity=".22" />
          <stop offset="1" stopColor="currentColor" stopOpacity="0" />
        </linearGradient>
      </defs>
      <polygon points={"0,36 " + points + " 108,36"} fill={"url(#fill" + index + ")"} />
      <polyline
        points={points}
        fill="none"
        stroke="currentColor"
        strokeWidth="2"
        strokeLinejoin="round"
      />
    </svg>
  );
}
function Metrics({ data }: Data) {
  const latest = Object.values(data?.stages ?? {}).reduce((a, b) => a + b, 0);
  const values = [data?.fps?.toFixed(1), data?.dropped, data?.requests, latest ? ms(latest) : null];
  return (
    <div className="metrics">
      {metrics.map(([label, Icon, unit, hint], index) => (
        <section className="panel metric" key={label} title={hint}>
          <div className="metricTitle">
            <span className="tile">
              <Icon />
            </span>
            {label}
          </div>
          <div className="value">
            {values[index] ?? "—"} {unit && <small>{unit}</small>}
          </div>
          <Trend
            values={data?.samples.flatMap((row) => (row[index] == null ? [] : [row[index]])) ?? []}
            index={index}
          />
        </section>
      ))}
    </div>
  );
}

function Preview({ data }: Data) {
  const [expanded, setExpanded] = useState(false);
  const running = data?.status === "running";
  const label = data?.preview
    ? data.mode === "concurrent"
      ? "Capturing"
      : "On demand"
    : running
      ? "Awaiting frame"
      : data?.status === "paused"
        ? "Paused"
        : "Standby";
  const image = data?.preview && <img alt="Latest captured agent screen" src={data.preview} />;
  return (
    <section className="panel preview">
      <div className="panelHead">
        <h2>
          <Monitor />
          Screen preview
        </h2>
        <div>
          <span className={"badge " + (data?.preview ? "running" : "")}>
            <i />
            {label}
          </span>
          <button
            className="icon"
            aria-label="Expand preview"
            disabled={!image}
            onClick={() => setExpanded(true)}
          >
            <Expand />
          </button>
        </div>
      </div>
      <div className="screen">
        {image || (
          <div className="waiting">
            <div className="reticle">
              {data?.status === "starting" ? (
                <LoaderCircle className="spin" />
              ) : running ? (
                <Monitor />
              ) : data?.status === "paused" ? (
                <CirclePause />
              ) : (
                <VideoOff />
              )}
            </div>
            <b>
              {running
                ? "Waiting for first capture"
                : data?.status === "starting"
                  ? "Starting session"
                  : data?.status === "paused"
                    ? "Capture paused"
                    : "Capture inactive"}
            </b>
            <span>
              {!data
                ? "Waiting for connection"
                : running
                  ? "Sequential capture runs on demand"
                  : "Start or resume a session to view the screen"}
            </span>
          </div>
        )}
      </div>
      <div className="screenFoot">
        <span>
          <Layers />
          {!data ? "No source" : data.target === "browser" ? "Local test app" : "Mock desktop"}
        </span>
        {data?.frame ? (
          <code>
            {data.frame.width} × {data.frame.height} &nbsp;·&nbsp; Frame #{data.frame.id}
          </code>
        ) : (
          <span>
            <LockKeyhole />
            Memory only
          </span>
        )}
      </div>
      {expanded && image && (
        <Dialog title="Screen preview" close={() => setExpanded(false)}>
          {image}
        </Dialog>
      )}
    </section>
  );
}

function Voice({ data }: Data) {
  const intent = data?.intent;
  const finished = intent && ["done", "cancelled"].includes(intent.status);
  const outcome =
    finished &&
    data.events.find((e) => e.version === intent.version && e.event === "intent_finished")?.detail;
  return (
    <section className="panel voice">
      <div className="panelHead">
        <h2>
          <Mic />
          Voice &amp; intent
        </h2>
        <span className="sub">
          {data?.speech === "mock"
            ? "Scripted voice" + (data.demoProgress ? " · " + data.demoProgress.join("/") : "")
            : data?.speech === "moonshine"
              ? "Moonshine"
              : "—"}
        </span>
      </div>
      <div className="voiceBody">
        <div className="label">
          <AudioLines />
          Live transcript<span>{cap(data?.mic ?? "off")}</span>
        </div>
        <div className={data?.transcript ? "words" : "words muted"}>
          {data?.transcript || "Waiting for speech…"}
        </div>
        <div className="intent">
          <div className="label">
            <Goal />
            {finished ? "Last intent" : "Actionable intent"}
            {intent && (
              <>
                <code>v{intent.version}</code>
                <span>{cap(outcome || intent.status)}</span>
              </>
            )}
          </div>
          <div className={intent ? "words" : "words muted"}>
            {intent?.text || "No active intent"}
          </div>
        </div>
      </div>
    </section>
  );
}

function Pipeline({ data }: Data) {
  const total = Object.values(data?.stages ?? {}).reduce((a, b) => a + b, 0);
  return (
    <section className="panel pipeline">
      <div className="panelHead">
        <h2>
          <Activity />
          Pipeline latency
        </h2>
        <span className="sub">Latest action</span>
      </div>
      <div className="stages">
        {["Inference", "Preparation", "Queue & checks", "Execution"].map((stage) => {
          const value = data?.stages[stage];
          return (
            <div key={stage}>
              <span>{stage}</span>
              <div className="track">
                {value != null && <div style={{ width: (value / total) * 100 + "%" }} />}
              </div>
              <code>{value == null ? "—" : ms(value) + " ms"}</code>
            </div>
          );
        })}
      </div>
    </section>
  );
}

const reasons: Record<string, string> = {
  stale: "Screen target changed",
  declined: "Confirmation declined",
  duplicate: "Duplicate click",
  expired: "Action expired",
  superseded: "Intent superseded",
  interrupted: "Execution interrupted",
  failed: "Action check failed",
  stopped: "Session stopped",
  paused: "Session paused",
};
function ActivityLog({ data }: Data) {
  const [filter, setFilter] = useState("All");
  const items = data?.actions ?? [];
  const filtered = items.filter((row) => filter === "All" || cap(row.status) === filter);
  return (
    <>
      <section className="panel timeline">
        <div className="panelHead">
          <h2>
            <Clock3 />
            Execution timeline
          </h2>
          <span className="sub">Newest first</span>
        </div>
        <div className="list">
          {!data?.events.length && (
            <div className="empty">
              <Activity />
              No session events yet
            </div>
          )}
          {data?.events.map((event, i) => (
            <div key={event.ms + "-" + i} className={"event " + event.event}>
              <code>{duration(event.ms, true)}</code>
              <i />
              <span>{cap(event.event)}</span>
              <small>
                {(event.event === "action_rejected" && reasons[event.detail]) || cap(event.detail)}
              </small>
              {event.version && <code className="version">v{event.version}</code>}
            </div>
          ))}
        </div>
      </section>
      <section className="panel actions">
        <div className="panelHead">
          <h2>
            <MousePointer2 />
            Actions
          </h2>
          <label className="filter">
            <select
              aria-label="Filter actions"
              value={filter}
              onChange={(e) => setFilter(e.target.value)}
            >
              {["All", "Pending", "Executed", "Rejected", "Unknown"].map((name) => (
                <option key={name} value={name}>
                  {name === "All" ? "All actions" : name}
                </option>
              ))}
            </select>
            <ChevronDown />
          </label>
        </div>
        <div className="counts">
          {["pending", "executed", "rejected"].map((status) => (
            <button
              key={status}
              className={status}
              aria-pressed={filter === cap(status)}
              onClick={() => setFilter(filter === cap(status) ? "All" : cap(status))}
            >
              <i />
              {cap(status)} <b>{items.filter((item) => item.status === status).length}</b>
            </button>
          ))}
        </div>
        <div className="list">
          {!filtered.length && (
            <div className="empty">
              <Boxes />
              {filter === "All" ? "No actions yet" : "No " + filter.toLowerCase() + " actions"}
            </div>
          )}
          {filtered.map((row) => (
            <div className="action" key={row.id} title={row.id}>
              <span>{cap(row.kind)}</span>
              <code className="version">v{row.version}</code>
              <small>
                {row.reason
                  ? (reasons[row.reason] ?? cap(row.reason))
                  : row.latency != null
                    ? ms(row.latency) + " ms"
                    : ""}
              </small>
              <span className={"tag " + row.status}>
                {row.status === "executed" ? (
                  <CheckCircle2 />
                ) : row.status === "pending" ? (
                  <Clock3 />
                ) : (
                  <CircleX />
                )}
                {cap(row.status)}
              </span>
            </div>
          ))}
        </div>
      </section>
    </>
  );
}

function App() {
  const session = useSession();
  const { data, report, link, error } = session;
  const [page, setPage] = useState("Live monitor");
  const [settings, setSettings] = useState(false);
  return (
    <>
      <header>
        <div className="wrap headerInner">
          <div className="brand">
            <span>
              <Activity />
            </span>
            SkyPulse<b>AI</b>
          </div>
          <nav>
            {["Live monitor", "Benchmarks"].map((item, i) => (
              <button key={item} aria-pressed={page === item} onClick={() => setPage(item)}>
                {i ? <ChartColumn /> : <Activity />}
                {item}
              </button>
            ))}
          </nav>
          <div className="indicators">
            <span role="status" className={"link " + link}>
              <i />
              {link}
            </span>
            <span className="clock">
              <Clock3 />
              {duration(data?.elapsed ?? 0)}
            </span>
            <button
              className="icon"
              aria-label="Session settings"
              onClick={() => setSettings(true)}
            >
              <Settings2 />
            </button>
          </div>
        </div>
      </header>
      <main className="wrap">
        {data?.model && data.model !== "mock" && (
          <div className="notice">
            <AlertCircle />
            {data.model} receives the test app screen and instruction. Requests use API quota and
            may be billed.
          </div>
        )}
        {link === "Disconnected" && (
          <div className="alert" role="alert">
            <WifiOff />
            Disconnected from SkyPulse. Reconnecting automatically…
          </div>
        )}
        {(error || data?.error) && (
          <div className="alert" role="alert">
            <AlertCircle />
            {error || data?.error}
            {error && (
              <button className="icon" aria-label="Dismiss" onClick={session.dismiss}>
                <X />
              </button>
            )}
          </div>
        )}
        {page === "Live monitor" ? (
          <>
            <Controls session={session} />
            <Metrics data={data} />
            <div className="grid">
              <Preview data={data} />
              <div className="stack">
                <Voice data={data} />
                <Pipeline data={data} />
              </div>
              <ActivityLog data={data} />
            </div>
          </>
        ) : (
          <>
            {data && ["starting", "running", "paused", "pausing"].includes(data.status) && (
              <Controls session={session} />
            )}
            <Benchmarks report={report} />
          </>
        )}
        <footer>
          <span>
            <LockKeyhole />
            No local screenshot or transcript storage
          </span>
          <button onClick={() => setPage(page === "Live monitor" ? "Benchmarks" : "Live monitor")}>
            {page === "Live monitor" ? "Compare benchmarks" : "Live monitor"}
            <ArrowRight />
          </button>
        </footer>
      </main>
      {settings && (
        <Dialog title="Session settings" close={() => setSettings(false)}>
          <div className="settings">
            <dl>
              {[
                ["Model", data?.model],
                ["Speech", data?.speech],
                ["Screen", data?.target],
                ["WebSocket", link],
              ].map(([label, val]) => (
                <div key={label}>
                  <dt>{label}</dt>
                  <dd>{val || "—"}</dd>
                </div>
              ))}
            </dl>
            <p>
              Providers are configured on the local server. Starting runs the agent inside the
              isolated demo. Sensitive actions are declined.
            </p>
            {data?.model && data.model !== "mock" && (
              <p>{data.model} receives the screen and instruction for inference.</p>
            )}
            <p>
              Pause releases devices and cancels unfinished actions. Resume opens a fresh demo
              window. Emergency stop ends the session.
            </p>
          </div>
        </Dialog>
      )}
    </>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
