/// <reference types="vite/client" />
import { useEffect, useMemo, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { InterruptionRecordings } from "./interruption-recordings";
import { columns, latencyRows, latencyRowStatus, latencySummaries, parseLatencyMark, recordingMarks, type LatencyMark, type RecordingKind } from "./latency";
import "./latency.css";

declare global {
  interface Window {
    voiceAgentDesktop?: {
      isElectron: boolean;
      getBackendConfig(): Promise<{ apiBase: string }>;
      exportLogs(jsonl: string, kind: RecordingKind): Promise<{ saved: boolean; path?: string }>;
    };
  }
}

type Recording = "idle" | "connecting" | "recording" | "stopped";

function Recorder() {
  const socket = useRef<WebSocket | null>(null);
  const connectionTimer = useRef<number | undefined>(undefined);
  const attempt = useRef(0);
  const begunAt = useRef("");
  const [state, setState] = useState<Recording>("idle");
  const [marks, setMarks] = useState<LatencyMark[]>([]);
  const [notice, setNotice] = useState("");
  const [dropped, setDropped] = useState(false);
  const [saving, setSaving] = useState(false);
  const [kind, setKind] = useState<RecordingKind>("latency");
  const rows = useMemo(() => latencyRows(marks), [marks]);
  const isInterruption = kind === "interruption";
  const rowCount = rows.length;
  const active = state === "connecting" || state === "recording";

  useEffect(() => () => {
    attempt.current += 1;
    window.clearTimeout(connectionTimer.current);
    socket.current?.close();
  }, []);

  function stop(message = "") {
    attempt.current += 1;
    window.clearTimeout(connectionTimer.current);
    const current = socket.current;
    socket.current = null;
    current?.close();
    setState("stopped");
    setNotice(message);
  }

  async function start() {
    const run = ++attempt.current;
    setState("connecting");
    setNotice("");
    connectionTimer.current = window.setTimeout(() => {
      if (attempt.current === run) stop("连接超时。请确认语音后端已启动。");
    }, 5000);
    try {
      const base = window.voiceAgentDesktop
        ? (await window.voiceAgentDesktop.getBackendConfig()).apiBase
        : import.meta.env.DEV ? "http://127.0.0.1:8765" : window.location.origin;
      const health = await fetch(new URL("/health", base), {
        cache: "no-store",
        signal: AbortSignal.timeout(3500),
      });
      if (!health.ok) throw new Error("Voice backend health check failed");
      const { latency_trace_version: version } = await health.json();
      if (attempt.current !== run) return;
      if (version !== 2) {
        stop("当前语音后端版本不支持延迟记录。请重启运行语音的 Pi 客户端，再开始记录。");
        return;
      }
      const url = new URL("/ws/v1/latency", base);
      url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
      const ws = new WebSocket(url);
      const recordedTurns = new Set<string>();
      let ready = false;
      socket.current = ws;
      ws.onmessage = ({ data }) => {
        if (socket.current !== ws) return;
        let value;
        try { value = JSON.parse(data); } catch { return; }
        if (value?.kind === "ready") {
          ready = true;
          window.clearTimeout(connectionTimer.current);
          if (!begunAt.current) begunAt.current = new Date().toISOString();
          setState("recording");
        } else if (value?.kind === "dropped") {
          setDropped(true);
        } else {
          const mark = parseLatencyMark(value);
          if (!mark) return;
          if (mark.stage === "speech_end") recordedTurns.add(mark.traceId);
          if (recordedTurns.has(mark.traceId)) setMarks((previous) => [...previous, mark]);
        }
      };
      ws.onclose = () => {
        if (socket.current === ws) stop(ready
          ? "与语音后端的连接已断开。已收到的记录可导出。"
          : "语音后端在线，但延迟记录通道未建立。请重新开始记录。");
      };
    } catch {
      if (attempt.current === run) stop("无法连接语音后端。");
    }
  }

  async function exportLog() {
    setSaving(true);
    setNotice("");
    try {
      const jsonl = [{ kind: "capture", version: 1, recording: "latency", startedAt: begunAt.current, dropped },
        ...recordingMarks(marks, "latency")].map((row) => JSON.stringify(row)).join("\n") + "\n";
      if (window.voiceAgentDesktop) {
        const result = await window.voiceAgentDesktop.exportLogs(jsonl, "latency");
        if (result.saved) setNotice(`已保存到 ${result.path}`);
      } else {
        const url = URL.createObjectURL(new Blob([jsonl], { type: "application/x-ndjson" }));
        const link = document.createElement("a");
        link.href = url;
        link.download = "voiceagent-latency.jsonl";
        link.click();
        window.setTimeout(() => URL.revokeObjectURL(url), 1000);
      }
    } catch {
      setNotice("保存失败，记录仍可重新导出。");
    } finally {
      setSaving(false);
    }
  }

  const status = { idle: "未记录", connecting: "连接中", recording: "记录中", stopped: "已停止" }[state];
  const summaries = latencySummaries(rows);

  return (
    <main className="recorder">
      <header>
        <div className="heading">
          <span>MambaVoiceLab</span>
          <h1>{isInterruption ? "打断记录" : "语音延迟记录"}</h1>
        </div>
        {!isInterruption && <span className={`status ${state}`} role="status"><i />{status}</span>}
      </header>

      <nav className="recording-views" aria-label="记录类型">
        <button aria-pressed={!isInterruption} onClick={() => setKind("latency")}>延迟记录</button>
        <button aria-pressed={isInterruption} onClick={() => setKind("interruption")}>打断记录</button>
      </nav>
      {isInterruption ? <InterruptionRecordings /> : <>
      <section className="controls" aria-label="记录控制">
        <button className="primary" onClick={() => active ? stop() : void start()} disabled={saving}>
          {active ? "停止记录" : "开始记录"}
        </button>
        <button onClick={() => void exportLog()} disabled={!rowCount || active || saving}>
          {saving ? "正在保存…" : "导出延迟记录"}
        </button>
        <span>{rowCount} 轮</span>
      </section>

      {notice && <p className="notice" role="status">{notice}</p>}
      {dropped && <p className="notice" role="alert">部分事件传输丢失，统计可能不完整。</p>}
      {rows.at(-1)?.piTraceVersion === 0 && (
        <p className="notice" role="alert">当前 Pi 客户端仍在用旧版语音插件。请退出并重新打开 Pi 客户端，再开始一轮语音对话。</p>
      )}

      {rowCount === 0 ? (
        <section className="empty">
          <p>{state === "recording" ? "等待语音回合" : "暂无回合记录"}</p>
          <span>开始记录后，在当前 Pi 语音会话中照常对话。</span>
        </section>
      ) : (
        <section className="measurements" aria-label="逐轮及分位耗时">
          <div className="table-label">各阶段耗时 <span>ms</span></div>
          <div className="table-scroll" tabIndex={0} aria-label="延迟数据表">
            <table>
              <thead><tr><th scope="col">回合</th>{columns.map(([label, hint]) =>
                <th scope="col" title={hint} key={label}>{label}</th>)}</tr></thead>
              <tbody>
                {rows.map((row, i) => {
                  const rowStatus = latencyRowStatus(row, state === "recording");
                  return <tr key={row.id}>
                    <th scope="row" title={[row.asr, row.tts].filter(Boolean).join(" / ")}>
                      {i + 1}{row.usedTool && <small>工具</small>}
                      {rowStatus && <small title={row.failure}>{rowStatus}</small>}
                    </th>
                    {row.phases.map((ms, index) => <td key={columns[index]![0]}>{ms ?? "—"}</td>)}
                  </tr>;
                })}
              </tbody>
              <tfoot>
                {summaries.map((group, i) => (
                  <tr key={i}>
                    <th scope="row">{i === 0 ? "普通轮" : "工具轮"} P50 / P95</th>
                    {group.map(({ p50, p95, count }, index) => (
                      <td key={columns[index]![0]} title={`${count} 个有效测量`}>
                        {count ? `${p50} / ${p95}` : "—"}
                      </td>
                    ))}
                  </tr>
                ))}
              </tfoot>
            </table>
          </div>
          <p className="footnote">每列只统计已测得的耗时。尾音来自最后一帧人声，首音按设备输出估算。内容首音跳过常见独立开场语。</p>
        </section>
      )}
      </>}
    </main>
  );
}

createRoot(document.getElementById("root")!).render(<Recorder />);
