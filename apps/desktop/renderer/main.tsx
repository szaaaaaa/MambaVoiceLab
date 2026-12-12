/// <reference types="vite/client" />
import { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { Bottlenecks, download } from "./bottlenecks";
import { RecordingReview, type Session } from "./interruption-recordings";
import { parseLatencyMark, recordingMarks, type LatencyMark, type RecordingKind } from "./latency";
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

type Capture = { id: string; startedAt: string; marks: LatencyMark[]; dropped: boolean };

function Recorder() {
  const exportDialog = useRef<HTMLDialogElement>(null);
  const [base, setBase] = useState("");
  const [sessions, setSessions] = useState<Session[]>([]);
  const [history, setHistory] = useState<Capture[]>([]);
  const [id, setId] = useState("");
  const [light, setLight] = useState(false);
  const [lightId, setLightId] = useState("");
  const [live, setLive] = useState<Capture>();
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [busy, setBusy] = useState(false);
  const [historyError, setHistoryError] = useState("");
  const full = sessions.find(s => s.state === "recording");
  const active = lightId || full?.session_id;
  const selected = active || id;
  const current = sessions.find(s => s.session_id === selected);
  const snapshot = history.find(s => s.id === selected);
  const preview = live?.id === active ? live : undefined;
  const capture = active ? preview : snapshot;
  const route = "/v1/interruption-recordings";

  async function request(path = "", method?: string, body: object = {}) {
    const res = await fetch(base + route + path, {
      cache: "no-store", ...(method && { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }),
    });
    if (!res.ok) {
      if (res.status === 404 && path === "") {
        throw new Error("当前语音后端未加载完整录制功能。请重启语音后端，再开始记录。");
      }
      if (res.status === 405 && method === "DELETE") {
        throw new Error("当前语音后端未加载删除功能。请重启语音后端，再试一次。");
      }
      const failure = await res.json().catch(() => ({}));
      throw new Error(typeof failure.detail === "string" ? failure.detail : "请确认新版语音后端已启动。");
    }
    return res.json();
  }

  useEffect(() => {
    const config = window.voiceAgentDesktop?.getBackendConfig();
    if (config) void config.then(({ apiBase }) => setBase(apiBase)).catch(() => setError("无法取得语音后端地址。"));
    else setBase(import.meta.env.DEV ? "http://127.0.0.1:8765" : window.location.origin);
  }, []);

  useEffect(() => {
    if (!base || busy || lightId) return;
    let timer: number;
    let cancelled = false;
    const poll = async () => {
      try {
        const list: Session[] = await request();
        if (cancelled) return;
        setHistoryError("");
        setSessions(list);
        setId(previous => list.find(s => s.state === "recording")?.session_id ||
          (previous.startsWith("light-") || list.some(s => s.session_id === previous) ? previous : list[0]?.session_id ?? ""));
      } catch (reason) {
        if (!cancelled) setHistoryError((reason as Error).message);
      }
      if (!cancelled) timer = window.setTimeout(poll, 1200);
    };
    void poll();
    return () => { cancelled = true; window.clearTimeout(timer); };
  }, [base, busy, lightId]);

  function finishLight(result?: Capture) {
    if (result) {
      setHistory(old => [result, ...old]);
      setId(result.id);
    }
    setLightId("");
  }

  useEffect(() => {
    if (!active) return;
    const url = new URL("/ws/v1/latency", base);
    url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(url);
    const turns = new Set<string>();
    let result: Capture | undefined;
    const timer = window.setTimeout(() => ws.close(), 5000);
    ws.onmessage = ({ data }) => {
      let value;
      try { value = JSON.parse(data); } catch { return; }
      if (value?.kind === "ready") {
        window.clearTimeout(timer);
        result = { id: active, startedAt: new Date().toISOString(), marks: [], dropped: false };
      } else if (!result) return;
      else if (value?.kind === "dropped") result = { ...result, dropped: true };
      else {
        const mark = parseLatencyMark(value);
        if (!mark) return;
        if (mark.stage === "speech_end") turns.add(mark.traceId);
        if (!turns.has(mark.traceId)) return;
        result = { ...result, marks: [...result.marks, mark] };
      }
      setLive(result);
    };
    ws.onclose = () => {
      if (lightId) finishLight(result && { ...result, dropped: true });
      setNotice(lightId ? (result ? "实时连接断开，已收到的记录仍可导出。" : "无法建立延迟记录通道。")
        : "实时预览已断开，请停止录制后核对本机会话。");
    };
    return () => {
      window.clearTimeout(timer);
      ws.onmessage = ws.onclose = null;
      ws.close();
      setLive(undefined);
    };
  }, [base, active, lightId]);

  async function act(action: () => Promise<void>) {
    if (busy) return;
    setBusy(true);
    setError("");
    setNotice("");
    try { await action(); } catch (reason) { setError((reason as Error).message); }
    finally { setBusy(false); }
  }

  async function toggle() {
    if (lightId) return finishLight(preview);
    if (full) {
      const saved = await request(`/${full.session_id}/stop`, "POST");
      setSessions(list => list.map(s => s.session_id === full.session_id ? saved : s));
      setId(full.session_id);
      return;
    }
    const res = await fetch(base + "/health", { cache: "no-store", signal: AbortSignal.timeout(3500) });
    if (!res.ok) throw new Error("请确认语音后端已启动。");
    const info = await res.json();
    if (info.latency_trace_version !== 2 || (!light && !info.turn_diagnostics_version))
      throw new Error("当前语音后端不支持此记录模式，请重启新版语音后端。");
    if (light) return setLightId("light-" + Date.now());
    const created: Session = await request("", "POST");
    setSessions(list => [created, ...list.filter(s => s.session_id !== created.session_id)]);
    setId(created.session_id);
  }

  async function exportSession() {
    if (snapshot) {
      const jsonl = [{ kind: "capture", version: 1, recording: "latency", startedAt: snapshot.startedAt, dropped: snapshot.dropped },
        ...recordingMarks(snapshot.marks, "latency")].map(row => JSON.stringify(row)).join("\n") + "\n";
      if (!window.voiceAgentDesktop) return download("voiceagent-latency.jsonl", jsonl, "application/x-ndjson");
      const result = await window.voiceAgentDesktop.exportLogs(jsonl, "latency");
      if (result.saved) setNotice(`已保存到 ${result.path}`);
    } else if (current) {
      const link = document.createElement("a");
      link.href = base + route + `/${selected}/export`;
      link.download = `interruption-${selected}.zip`;
      link.click();
    }
  }

  const state = lightId && !preview ? "connecting" : active ? "recording" : current || snapshot ? "stopped" : "idle";
  const lightweight = active ? !!lightId : light;
  return <main className="recorder">
    <header>
      <div className="heading">
        <svg viewBox="0 0 32 32" aria-hidden="true"><path d="M5 14v4m5-9v14m6-19v24m6-18v12m5-9v6" /></svg>
        <h1>语音会话诊断</h1>
      </div>
      <span className={`status ${state}`} role="status"><i />
        {{idle:"未记录", connecting:"连接中", recording:"记录中", stopped:"已停止"}[state]}
        {full && !lightId && ` · ${((full.duration_ms ?? 0) / 1000).toFixed(1)} 秒`}
      </span>
      <section className="controls" aria-label="录制控制">
      <select aria-label="录制模式" disabled={busy || !!active} value={lightweight ? "light" : "full"} onChange={e => setLight(e.target.value === "light")}>
        <option value="full">完整诊断</option><option value="light">轻量计时</option>
      </select>
      <button className={active ? "primary stop" : "primary start"} disabled={busy || !base} onClick={() => void act(toggle)}>{active ? "停止记录" : "开始记录"}</button>
      {full && !lightId && <button disabled={busy} onClick={() => void act(async () => {
        const marker = await request(`/${full.session_id}/marker`, "POST");
        setNotice(`已标记问题 · ${(marker.at_ms / 1000).toFixed(2)} 秒`);
      })}>标记问题</button>}
      </section>
    </header>
    <div className="session-line">
      <div className="history">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 10a9 9 0 1 1 2 8M3 4v6h6M12 7v5l3 2" /></svg>
      <select aria-label="会话历史" disabled={busy || !!active} value={selected} onChange={e => {setId(e.target.value); setError(""); setNotice("");}}>
        {!selected && <option value="">暂无历史会话</option>}
        {lightId && <option value={lightId}>轻量 · 本次记录</option>}
        {history.map(s => <option key={s.id} value={s.id}>轻量 · {new Date(s.startedAt).toLocaleString()}</option>)}
        {sessions.map(s => <option key={s.session_id} value={s.session_id}>完整 · {new Date(s.started_at).toLocaleString()}{s.state === "incomplete" && " · 不完整"}</option>)}
      </select>
      {!active && (snapshot || current) && <button className="icon danger" title="删除会话" aria-label="删除会话" disabled={busy} onClick={() => {
        if (!window.confirm(snapshot ? "移除此轻量会话？" : "永久删除此会话及其音频、日志和标注？删除后无法恢复。")) return;
        void act(async () => {
          if (snapshot) setHistory(list => list.filter(s => s.id !== selected));
          else {
            await request(`/${selected}`, "DELETE");
            setSessions(list => list.filter(s => s.session_id !== selected));
          }
          setId(history.find(s => s.id !== selected)?.id ?? "");
        });
      }}><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 6h16M9 6V3h6v3M6 6l1 15h10l1-15M10 10v7m4-7v7"/></svg></button>}
      </div>
      <span className="privacy">{lightweight ? "只记录计时和模型标识，关闭前请导出" : "完整诊断会在本机保存三轨音频、转写和事件"}</span>
      {(snapshot || current || capture?.marks.length) && <button className="export" disabled={busy || (!!active && !capture?.marks.length)} onClick={() => exportDialog.current?.showModal()}>
        <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5"/></svg>导出
      </button>}
    </div>
    <dialog className="export-dialog" ref={exportDialog} aria-label="导出会话">
      <div className="line"><h2>导出会话</h2><button className="icon" aria-label="关闭" onClick={() => exportDialog.current?.close()}>×</button></div>
      <form className="export-options" method="dialog">
        <button disabled={busy || !!active || (!snapshot && !current)} onClick={() => void act(exportSession)}>
          {snapshot || lightId ? "导出计时 JSONL" : "导出完整会话 ZIP"}
        </button>
        <div id="report-exports" />
      </form>
      <p className="footnote">{active ? "录制中仅可导出实时预览，停止后可导出会话。" : snapshot ? "轻量计时不含录音和正文。" : "ZIP 包含原始录音、转写和标注，请妥善保管。"}</p>
    </dialog>
    {(error || historyError) && <p className="notice" role="alert">{error || historyError}</p>}
    {notice && <p className="notice" role="status">{notice}</p>}
    {capture?.dropped && <p className="notice" role="alert">部分实时事件传输丢失，统计可能不完整。</p>}
    {current && (current.state === "incomplete" || current.error || current.end_reason === "backend_exit" ||
      !!current.missing_tracks?.length || !!Object.keys(current.dropped).length || !!current.counts.audio_gap ||
      (!active && (!current.counts.mic || !current.counts.output))) && <p className="notice">
      请检查录制完整性
      {!current.counts.mic && " · 无麦克风音频"}{!current.counts.output && " · 无输出音频"}
      {current.state === "incomplete" && " · 录制不完整"}
      {current.end_reason === "backend_exit" && " · 后端异常退出"}
      {current.missing_tracks?.length ? ` · 缺少音轨 ${current.missing_tracks.join(" / ")}` : ""}
      {current.error && ` · 写入失败 ${current.error}`}
      {!!Object.keys(current.dropped).length && ` · 队列丢失 ${JSON.stringify(current.dropped)}`}
      {!!current.counts.audio_gap && ` · ${current.counts.audio_gap} 处音频缺口或设备异常`}
    </p>}
    {active || snapshot ? <>
      {capture?.marks.length ? <Bottlenecks key={selected} marks={capture.marks} recording={!!active} /> :
        <section className="empty"><p>{active ? "等待语音回合" : "未收到语音回合"}</p></section>}
      {active && !lightId && <p className="footnote">实时预览仅显示连接后收到的回合。停止后从本机读取全部事件和音轨。</p>}
    </> : current ? <RecordingReview key={selected} current={current} url={base + route + "/" + selected}
      request={request} act={act} busy={busy} setError={setError} /> :
      <section className="empty">
        <svg viewBox="0 0 160 48" aria-hidden="true"><path d="M0 24h34m5-4v8m6-12v16m6-9v2m6-14v26m6-23v20m6-30v40m6-24v8m6-16v24m6-20v16m6-26v36m6-25v14m6-10v6m6-13v20m6-15v10m6-5h37" /></svg>
        <p>准备记录语音会话</p><span>在 Pi 中对话前点击「开始记录」，回答播完后停止。</span>
      </section>}
  </main>;
}

createRoot(document.getElementById("root")!).render(<Recorder />);
