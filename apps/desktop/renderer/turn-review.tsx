import { useEffect, useMemo, useState, type ReactNode } from "react";
import { computePercentiles } from "@voice-agent/metrics";
import { Bottlenecks, reasons } from "./bottlenecks";
import { parseLatencyMark, type LatencyMark } from "./latency";

const labels = { end: "正常结束", pause: "句中停顿", hesitation: "犹豫", noise: "噪声", feedback: "附和", interrupt: "主动打断" };
type Label = { id?: string; start: number; tail: number; end: number; kind: keyof typeof labels };
type Frame = {
  frame?: number; id?: string; t: number; vad: number; p?: number; silence: number; timeout?: number; reason?: string;
  action?: string; used?: boolean; previous?: number; queueMs?: number; vadMs?: number; db?: number;
  step?: number; floor?: number; feedback?: number; source?: string;
};
type SessionData = {
  frames: Frame[]; epoch: number; marks: LatencyMark[]; labels: Label[]; peaks: number[];
  decodes: { t: number; id: string; text: string; final: boolean; compute: number }[];
};

export function reviewScores(data: Pick<SessionData, "labels" | "marks" | "epoch">) {
  let tp = 0, fp = 0, fn = 0, pauses = 0, cuts = 0, commits = 0, sounds = 0;
  const delays: number[] = [];
  const windows = data.labels.map(label => {
    const inWindow = (t: number) => t >= label.start && t < label.end;
    const hits = data.marks.filter(m => m.stage === "endpoint" && inWindow(m.atMs - data.epoch));
    const pause = label.kind === "pause" || label.kind === "hesitation";
    const expected = label.kind === "end" || label.kind === "interrupt";
    const match = expected && hits.find(m => m.atMs - data.epoch >= label.tail);
    const delay = match ? match.atMs - data.epoch - label.tail : undefined;
    if (delay !== undefined) { tp++; delays.push(delay); }
    else if (expected) fn++;
    fp += hits.length - Number(!!match);
    if (pause) {
      pauses++;
      if (hits.length) cuts++;
      const early = (stage: string) => data.marks.some(m => m.stage === stage && inWindow(m.atMs - data.epoch)
        && hits.some(h => h.traceId === m.traceId));
      if (early("submitted")) commits++;
      if (early("audio_out")) sounds++;
    }
    const tail = match && data.marks.find(m => m.traceId === match.traceId && m.stage === "speech_end");
    const content = match && data.marks.find(m => m.traceId === match.traceId && m.stage === "audio_out" &&
      data.marks.some(s => s.traceId === m.traceId && s.stage === "tts_sent" && s.segment === m.segment && s.introOnly === false));
    return { ...label, hits: hits.length, delay, vadBias: tail ? tail.atMs - data.epoch - label.tail : undefined,
      contentMs: content ? content.atMs - data.epoch - label.tail : undefined };
  });
  return { tp, fp, fn, pauses, cuts, commits, sounds, windows, delay: computePercentiles(delays) };
}

const display = (v?: number | null, digits = 0) => v == null ? "—" : v.toFixed(digits);

const lanes = [
  { name: "ASR", color: "#3264b0", stages: { speech_end: "估算尾音", asr_final: "转写完成", asr_received: "Pi 收到转写" } },
  { name: "LLM", color: "#6547ae", stages: { submitted: "提交", provider_request: "模型请求", provider_headers: "响应头", first_text: "模型首文本", llm_text: "可播文本", message_end: "消息结束" } },
  { name: "TTS", color: "#137552", stages: { tts_sent: "发出分段", tts_started: "开始合成", tts_chunk: "首个音频块", audio_out: "设备首音" } },
  { name: "打断", color: "#b02b28", stages: { barge_start: "重叠开始", barge_stop: "清空播放队列" } },
] as const;

export function turnIndex(data: Pick<SessionData, "marks" | "epoch" | "decodes">) {
  const transcripts = new Map<string, string>();
  const anchors = new Map<string, number>();
  const starts = new Map<string, number>();
  for (const d of data.decodes) if (d.text) transcripts.set(d.id, d.text);
  for (const d of data.decodes) if (d.final) transcripts.set(d.id, d.text);
  for (const mark of data.marks) {
    const t = mark.atMs - data.epoch;
    if (mark.stage === "speech_end" || !anchors.has(mark.traceId)) anchors.set(mark.traceId, t);
    if (mark.stage === "barge_start") starts.set(mark.traceId, t);
  }
  const timeline = Array.from(anchors, ([id, tail]) => ({ id, start: starts.get(id) ?? tail }))
    .sort((a, b) => a.start - b.start);
  return { transcripts, anchors, at: (t: number) => timeline.findLast(row => row.start <= t + 1)?.id ?? timeline[0]?.id };
}

export function TurnReview({ url, duration, seek, cursor, player, attempts, markers }: {
  url: string; duration: number; seek: (n: number) => void; cursor: number; player: ReactNode;
  attempts: { result: string; start_ms: number }[]; markers: number[];
}) {
  const [data, setData] = useState<SessionData>();
  const [error, setError] = useState("");
  const [focus, setFocus] = useState(0);
  const [label, setLabel] = useState<Label>({ start: 0, tail: 0, end: duration, kind: "end" });
  const [saving, setSaving] = useState(false);
  useEffect(() => {
    const abort = new AbortController();
    void fetch(url + "/turns", { signal: abort.signal, cache: "no-store" }).then(async r => {
      if (!r.ok) throw new Error("无法读取逐帧数据，请确认已重启新版后端。");
      const d: SessionData = await r.json();
      d.marks = d.marks.flatMap(m => parseLatencyMark(m) ?? []);
      setData(d);
      const first = d.marks.find(m => m.stage === "speech_end");
      if (first) {
        const t = Math.max(0, Math.min(duration, first.atMs - d.epoch));
        setFocus(t);
        seek(t);
      }
    }).catch(e => { if (!abort.signal.aborted) setError(String(e)); });
    return () => abort.abort();
  }, [url]);
  const scores = useMemo(() => data && reviewScores(data), [data]);
  const index = useMemo(() => data && turnIndex(data), [data]);
  const pausesList = useMemo(() => data?.frames.filter((f,i,frames) => f.action === "wait" && frames[i+1]?.id === f.id &&
    frames[i+1]?.silence === 0 && f.silence >= 100) ?? [], [data]);
  useEffect(() => {
    if (Math.abs(cursor - focus) >= 4900) setFocus(cursor);
  }, [cursor, focus]);
  if (!data || !scores || !index) return <section className="diag"><p role="status">{error || "正在读取录制数据…"}</p><div key="player">{player}</div></section>;
  const { frames, marks, epoch, decodes, peaks } = data;
  const tails = marks.filter(m => m.stage === "speech_end");
  const span = Math.min(10000, Math.max(1, duration));
  const left = Math.max(0, Math.min(focus - span / 2, duration - span));
  const x = (t: number) => (t - left) * 1000 / span;
  const visible = frames.filter(f => f.t >= left && f.t <= left + span);
  const frame = visible.reduce<Frame | undefined>((best,f) => !best || Math.abs(f.t - cursor) < Math.abs(best.t - cursor) ? f : best, undefined);
  const line = (fn: (f: Frame) => number) => visible.map(f => x(f.t) + "," + fn(f)).join(" ");
  const current = decodes.findLast(d => d.t <= cursor && d.id === (frame?.id ?? index.at(cursor)));
  const waveform = peaks.slice(Math.floor(left/10), Math.ceil((left + span)/10));
  const peak = Math.max(1, ...waveform);
  function jump(t: number) {
    const n = Math.min(duration, Math.max(0,t));
    setFocus(n); seek(n);
  }
  async function save(remove = false) {
    setSaving(true);
    try {
      const res = await fetch(url + "/turn-labels", { method: "PUT", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...label, remove }) });
      const next = await res.json();
      if (!res.ok) throw new Error(next.detail ?? "保存失败");
      setData(old => old && { ...old, labels: next });
      setError("");
      setLabel({ start: label.end, tail: label.end, end: duration, kind: "end" });
    } catch (e) { setError(String(e)); }
    finally { setSaving(false); }
  }
  const { tp, fp, fn, pauses, cuts, commits, sounds, delay } = scores;
  const pct = (n: number, d: number) => d ? (100 * n / d).toFixed(1) + "%" : "—";
  const selectedId = index.at(cursor);
  const decided = attempts.filter(a => ["stopped", "continued", "ducked", "resumed"].includes(a.result));
  const events = lanes.map(({ stages }) => marks.flatMap(m => {
    const name = (stages as Record<string, string>)[m.stage];
    return name && m.atMs - epoch >= left && m.atMs - epoch <= left + span
      ? [{ name, t: m.atMs - epoch, id: m.traceId }] : [];
  }));
  return <section className="diag">
    <Bottlenecks marks={marks} review={scores} transcripts={index.transcripts} selectedId={selectedId}
      onSelect={id => { const anchor = index.anchors.get(id); if (anchor != null) jump(anchor); }}
      interruption={`${decided.filter(a => a.result === "stopped").length} / ${decided.length}（共 ${attempts.length}）`}>
    <div key="player">{player}</div>
    {!frames.some(f => f.frame != null) && <p className="notice">缺少新版逐帧数据，不能据此评估漏判。</p>}
    <div className="legend" aria-label="轨迹图例">
      <span style={{color:"#087966"}}>人声概率</span><span style={{color:"#7053b4"}}>完成概率</span>
      <span style={{color:"#3264b0"}}>静音累计</span><span style={{color:"#a05a07"}}>静音阈值</span>
      <span style={{color:"#be4034"}}>正式判停</span>
    </div>
    <div className="plot">
    <div className="axis" aria-hidden="true">
      <span style={{top:"10%"}}>波形</span><span style={{top:"33%"}}>概率</span><span style={{top:"57%"}}>静音</span>
      {lanes.map((lane,i) => <span key={lane.name} style={{top:(256+i*25)/348*100+"%",color:lane.color}}>{lane.name}</span>)}
    </div>
    <svg viewBox="0 0 1000 348" preserveAspectRatio="none" className="trace" role="img" aria-label="点击图中任意位置回听，或用下方滑块定位"
      onClick={e => { const rect = e.currentTarget.getBoundingClientRect(); const v=left+(e.clientX-rect.left)/rect.width*span; seek(v); }}>
      <path d="M0 72H1000M0 158H1000M0 240H1000" stroke="#e1e8e7"/>
      <path d="M100 0V348M200 0V348M300 0V348M400 0V348M500 0V348M600 0V348M700 0V348M800 0V348M900 0V348" stroke="#eef2f2" />
      <path stroke="#276760" d={waveform.map((v,i) => "M"+x((Math.floor(left/10)+i)*10)+" "+(36-v/peak*34)+"v"+v/peak*68).join(" ")}/>
      <g fill="none" strokeWidth="2">
        <polyline stroke="#087966" points={line(f => 154-f.vad*78)} />
        <polyline stroke="#7053b4" points={visible.filter(f=> f.p != null).map(f=> x(f.t)+","+(154-f.p!*78)).join(" ")} />
        <polyline stroke="#3264b0" points={line(f => 238-Math.min(1500,f.silence)/20)} />
        <polyline stroke="#b36800" strokeDasharray="5 3" points={line(f => 238-Math.min(1500,f.timeout ?? 0)/20)} />
      </g>
      {marks.filter(m=>m.stage==="endpoint").map(m=><path key={m.traceId} d={"M"+x(m.atMs-epoch)+" 0v248"} stroke="#be4034" strokeWidth="2" />)}
      {lanes.map((lane, i) => <g key={lane.name} transform={`translate(0 ${256 + i*25})`}>
        <path d="M0 0H1000" stroke="#e1e8df" />
        {events[i]!.map((event, j) => <circle key={j} cx={x(event.t)} cy={0} r={5} fill={lane.color}
          opacity={event.id === selectedId ? 1 : .5}><title>{event.name} · {display(event.t)} ms</title></circle>)}
      </g>)}
      {markers.map((t,i) => <path key={i} d={`M${x(t)} 0v348`} stroke="#bd730d" strokeDasharray="5 3" />)}
      {attempts.map((a,i) => <path key={i} d={`M${x(a.start_ms)} 321v20`} stroke="#b02b28" strokeWidth="2" />)}
      <path stroke="#152820" strokeWidth="2" d={"M"+x(cursor)+" 0v348"}/>
    </svg>
    <input className="scrub" aria-label="回听位置" type="range" min={left} max={left+span} step="1" value={cursor}
      onChange={e=>{ seek(+e.target.value); }}/>
    <div className="table-label"><span>{display(left)} ms</span>{display(cursor)} ms<span>{display(left+span)} ms</span></div>
    </div>
    <details className="disclosure">
      <summary>帧数据与事件定位</summary>
    <div className="diag-line">
      <select aria-label="定位估算尾音" value="" onChange={e => jump(Number(e.target.value))}>
        <option value="" disabled>跳至估算尾音（{tails.length} 轮）</option>
        {tails.map((t,i) => <option key={t.traceId} value={t.atMs - epoch}>第 {i+1} 轮 · {display((t.atMs - epoch)/1000,2)} 秒</option>)}
      </select>
      <select aria-label="定位未判停的静音" value="" onChange={e => jump(Number(e.target.value))}>
        <option value="" disabled>恢复说话前的静音 ≥100 ms（{pausesList.length}）</option>
        {pausesList.map((f,i) => <option key={i} value={f.t}>{display(f.t/1000,2)} 秒 · 静音 {display(f.silence)} ms</option>)}
      </select>
      <button onClick={() => jump(cursor)}>定位到播放头</button>
      <button onClick={() => jump(cursor-5000)}>前移 5 秒</button><button onClick={() => jump(cursor+5000)}>后移 5 秒</button>
    </div>
      <p className="footnote">麦克风波形以录制开始为零点。静音与阈值曲线上限为 1.5 秒。Pi 输出取自设备回调，实际可听时间未测。</p>
    <div className="diag-line events">{events.flat().filter(e => e.id === selectedId).sort((a,b) => a.t-b.t).map((e,i) =>
      <button key={i} onClick={() => jump(e.t)}>{e.name} · {display(e.t)} ms</button>)}</div>
    {frame && <><p>VAD {display(frame.vad,3)} · 本帧完成概率 {display(frame.p,3)} · 静音 {display(frame.silence)} / {display(frame.timeout)} ms · {reasons[frame.reason ?? ""] ?? "无静音决策"} {frame.action === "endpoint" ? "→ 判停" : frame.action === "wait" ? "→ 继续等待" : ""}</p>
      <p>此时转写　{current?.text || "—"}</p>
      <p className="footnote">决策前完成概率 {display(frame.previous,3)} {frame.used == null ? "" : frame.used ? "参与" : "未参与"} · 抢话 {display(frame.floor,3)} · 附和 {display(frame.feedback,3)} · 输入排队 {display(frame.queueMs,2)} ms · VAD {display(frame.vadMs,2)} ms · 轮次预测 {display(frame.step,2)} ms · {frame.source}</p></>}
    <details><summary>当前窗口转写与计算耗时</summary>{decodes.filter(d => d.t >= left && d.t <= left+span).map((d,i) =>
      <p key={i}><button onClick={()=>jump(d.t)}>{display(d.t)} ms</button> {d.final ? "最终" : "临时"} · {display(d.compute,1)} ms　{d.text}</p>)}</details>
    </details>
    </Bottlenecks>
    <details className="panel review"><summary>判停复核 <small>{scores.windows.length} 个已标注窗口</small></summary>
    <p className="footnote">每个窗口只含一次待判断的停顿。正常结束和主动打断期待尾音后判停，句中停顿、犹豫、附和、噪声不期待判停。窗口结束设在恢复说话处或下一轮之前。数值单位为毫秒。</p>
    <div className="diag-line">
      <select aria-label="停顿类别" value={label.kind} onChange={e => setLabel({...label,kind:e.target.value as Label["kind"]})}>
        {Object.entries(labels).map(([k,v])=><option key={k} value={k}>{v}</option>)}
      </select>
      {(["start","tail","end"] as const).map((k,i)=><label key={k}>{["起点","尾音","观察结束"][i]} <input type="number" min={0} max={duration}
        value={label[k]} onChange={e => setLabel({...label,[k]:+e.target.value})}/>
        <button onClick={()=>setLabel({...label,[k]:Math.round(cursor)})}>取光标</button></label>)}
      <button className="primary" disabled={saving || !duration} onClick={()=>void save()}>{label.id ? "更新标注" : "保存标注"}</button>
      {label.id && <button disabled={saving} onClick={()=>void save(true)}>删除此标注</button>}
    </div>
    {error && <p role="alert" className="notice">{error}</p>}
    <p className="footnote">按人工标注窗口计分。尾音前的判停记误报，每个应答窗口最多匹配一次。仅在数据完整时用于比较。</p>
    <p>已标 {scores.windows.length} 个窗口 · EOT 召回 {pct(tp,tp+fn)} · F1 {pct(2*tp,2*tp+fp+fn)} · 判停 P50 / P95　{display(delay.p50)} / {display(delay.p95)} ms</p>
    <p>句中误截断 {cuts}/{pauses}（{pct(cuts,pauses)}） · 提前提交 {commits} · 提前出声 {sounds}</p>
    {scores.windows.map(({id,start,tail,end,kind,hits,delay,vadBias,contentMs})=><p key={id}><button disabled={saving} onClick={()=>{setLabel({id,start,tail,end,kind});jump(tail);}}>编辑 · {labels[kind]} {tail} ms</button> 判停 {hits} 次 · VAD 尾点偏差 {display(vadBias)} ms · 判停延迟 {display(delay)} ms · 内容首音 {display(contentMs)} ms</p>)}
    </details>
  </section>;
}
