import { useEffect, useRef, useState } from "react";

export type Mode = "sequential" | "concurrent";
export type Command = "start" | "pause" | "stop" | "resume";
type Benchmark = {
  task: string;
  model: string;
  mode: Mode;
  total_ms: number;
  first_action_ms: number | null;
  chunk_delay_s: number;
  success: boolean;
};
export type Report = { type: "benchmarks"; rows: Benchmark[]; error?: string };
export type Snapshot = {
  type: "state";
  status: "idle" | "starting" | "running" | "pausing" | "paused" | "stopping" | "stopped" | "error";
  error: string | null;
  mode: Mode;
  target: string;
  model: string;
  speech: string;
  mic?: string;
  demoProgress?: [number, number] | null;
  transcript?: string;
  intent?: { text: string; version: number; status: string };
  frame?: { id: number; width: number; height: number };
  preview?: string | null;
  elapsed: number;
  fps: number | null;
  dropped: number;
  requests: number;
  samples: (number | null)[][];
  stages: Record<string, number>;
  actions: {
    id: string;
    version: number;
    kind: string;
    status: string;
    reason: string;
    latency: number | null;
  }[];
  events: { ms: number; event: string; detail: string; version: number | null }[];
};
type Packet = Snapshot | Report | { type: "error"; message: string };

export function useSession() {
  const [link, setLink] = useState<"Connecting" | "Connected" | "Disconnected">("Connecting");
  const [data, setData] = useState<Snapshot>();
  const [report, setReport] = useState<Report>();
  const [error, setError] = useState("");
  const socket = useRef<WebSocket | null>(null);

  useEffect(() => {
    let active = true;
    let timer: number;
    let watchdog: number;
    let delay = 400;
    const connect = () => {
      if (!active) return;
      const protocol = location.protocol === "https:" ? "wss:" : "ws:";
      const ws = new WebSocket(protocol + "//" + location.host + "/ws");
      socket.current = ws;
      function keepAlive() {
        window.clearTimeout(watchdog);
        watchdog = window.setTimeout(() => ws.close(), 5000);
      }
      keepAlive();
      let wsIsReady = false;
      ws.onmessage = ({ data: message }) => {
        if (!active || socket.current !== ws) return;
        try {
          const packet: Packet = JSON.parse(message);
          if (packet.type === "benchmarks") setReport(packet);
          else if (packet.type === "error") setError(packet.message);
          else if (
            packet.type === "state" &&
            Array.isArray(packet.events) &&
            Array.isArray(packet.actions) &&
            packet.stages
          ) {
            if (!wsIsReady) setError("");
            wsIsReady = true;
            delay = 400;
            setLink("Connected");
            // The server omits unchanged JPEGs. Explicit null clears a previous preview.
            setData((prev) => ({
              ...packet,
              preview: packet.preview === undefined ? prev?.preview : packet.preview,
            }));
          } else throw Error();
          keepAlive();
        } catch {
          setError("Invalid dashboard message. Reconnecting…");
          ws.close();
        }
      };
      ws.onerror = () => ws.close();
      ws.onclose = () => {
        if (!active) return;
        window.clearTimeout(watchdog);
        socket.current = null;
        setData(undefined);
        setLink("Disconnected");
        timer = window.setTimeout(connect, delay);
        delay = Math.min(5000, delay * 2);
      };
    };
    connect();
    return () => {
      active = false;
      window.clearTimeout(timer);
      window.clearTimeout(watchdog);
      socket.current?.close();
    };
  }, []);

  function send(command: Command, mode?: Mode) {
    const ws = socket.current;
    if (ws?.readyState !== WebSocket.OPEN) {
      setError("Connection lost. Command was not sent.");
      return;
    }
    setError("");
    ws.send(JSON.stringify({ command, mode }));
  }
  return { data, report, link, send, error, dismiss: () => setError("") };
}
