import { createPortal } from "react-dom";
import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import type { reviewScores } from "./turn-review";
import { bottlenecks, columns, latencyRows, latencyRowStatus, latencySummaries, type LatencyMark } from "./latency";

export const reasons: Record<string, string> = {
  normal: "正常静音", incomplete: "疑似未完句", no_partial: "暂无转写", after_barge: "提前打断后",
  possible_resume: "检测到疑似续说",
  adapter: "完成概率达标", smart_turn: "Smart Turn", fixed: "固定静音", ptt: "按键松开",
};

export function download(name: string, data: string, type: string) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([data], { type }));
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

function ms(n?: number | null) { return n == null ? "—" : Math.round(n); }

export function Bottlenecks({ marks, recording = false, review, transcripts, onSelect, selectedId, interruption, children }: {
  children?: ReactNode;
  marks: LatencyMark[]; recording?: boolean; review?: ReturnType<typeof reviewScores>;
  transcripts?: Map<string, string>; onSelect?: (id: string) => void; selectedId?: string; interruption?: string;
}) {
  const table = useRef<HTMLDialogElement>(null);
  const ranking = useRef<HTMLDialogElement>(null);
  const breakdown = useRef<HTMLDialogElement>(null);
  const exports = document.getElementById("report-exports");
  const rows = useMemo(() => latencyRows(marks), [marks]);
  const summaries = useMemo(() => latencySummaries(rows), [rows]);
  const [slow, setSlow] = useState(false);
  const [tools, setTools] = useState(() => rows.every(row => row.usedTool));
  const [id, setId] = useState("");
  const group = useMemo(() => rows.filter(row => row.usedTool === tools), [rows, tools]);
  const { complete, count, stages } = useMemo(() => bottlenecks(group, slow), [group, slow]);
  const selected = rows.find(row => row.id === (selectedId || id)) ?? (onSelect ? rows[0] : rows.at(-1));
  const activeTurn = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    const item = activeTurn.current;
    const list = item?.parentElement;
    if (!item || !list) return;
    const rect = item.getBoundingClientRect();
    const bounds = list.getBoundingClientRect();
    list.scrollBy(Math.min(0, rect.left - bounds.left) + Math.max(0, rect.right - bounds.right),
      Math.min(0, rect.top - bounds.top) + Math.max(0, rect.bottom - bounds.bottom));
  }, [selected?.id]);

  function choose(key: string) {
    table.current?.close();
    setId(key);
    onSelect?.(key);
  }
  const f1Denominator = review && 2*review.tp + review.fp + review.fn;
  const overview = <div className="overview">
    <section>
      <div className="line">
        <h2>会话延迟 <small>ms</small></h2>
        <select aria-label="工具调用分组" value={+tools} onChange={e => setTools(e.target.value === "1")}>
          <option value="0">普通轮</option><option value="1">工具轮</option>
        </select>
      </div>
      <div className="metrics">{[0,8,9].map(i => {
        const p = summaries[+tools]![i]!;
        return <div key={i} title={columns[i]![1]}>
          <span>{columns[i]![0]}</span>
          <strong>{ms(p.p50)} <small>P50</small></strong>
          <span>P95　{ms(p.p95)}</span>
        </div>;
      })}</div>
    </section>
    <section>
      <div className="line">
        <h2>内容首音瓶颈 <small>{count} / {group.length} 轮</small></h2>
        <select aria-label="慢轮筛选" value={+slow} onChange={e => setSlow(e.target.value === "1")}>
          <option value="0">全部有效轮</option><option value="1">最慢 5%</option>
        </select>
        <button className="link" onClick={() => ranking.current?.showModal()}>全部阶段</button>
      </div>
      {count ? <div className="leaders">{stages.slice(0,3).map(s => <div key={s.label} title={`P50 / P95　${ms(s.p50)} / ${ms(s.p95)} ms`}>
        <span>{s.label}</span><span className="rail"><i style={{width: s.share * 100 + "%"}} /></span>
        <b>{(s.share * 100).toFixed(1)}%</b>
      </div>)}</div> : <p className="muted">本组暂无完整的内容首音路径。</p>}
    </section>
    <dialog ref={ranking} aria-label="全部阶段排行">
      <div className="line"><h2>全部阶段排行</h2><button className="icon" aria-label="关闭" onClick={() => ranking.current?.close()}>×</button></div>
      <p className="footnote">{tools ? "工具轮" : "普通轮"}共 {group.length} 轮，完整路径 {complete} 轮，本次统计 {count} 轮。按阶段累计耗时占比排序，排除中断、失败、忽略、缺失与时间倒序的路径。</p>
      <div className="rankings">
      <div className="rank"><b>阶段</b><b>占比</b><b>样本</b><b>P50 / P95 · ms</b></div>
      {stages.map(s => <div className="rank" key={s.label}>
        <span>{s.label}</span><span><meter value={s.share} max={1} /> {(s.share * 100).toFixed(1)}%</span>
        <span>{s.count}</span><span>{ms(s.p50)} / {ms(s.p95)}</span>
      </div>)}
    </div>
    </dialog>
  </div>;
  const reviewSummary = review && <div className="review-stats">
    <span>判停 F1 <b>{f1Denominator ? (200*review.tp/f1Denominator).toFixed(1) + "%" : "待标注"}</b></span>
    <span>句中误截断 <b>{review.pauses ? `${review.cuts}/${review.pauses}` : "待标注"}</b></span>
    <span>成功停播 / 已判定 <b>{interruption}</b></span>
  </div>;
  if (!selected) return <section className="panel">{reviewSummary}<p className="notice">没有逐轮计时，仍可回听和补记。</p>{children}</section>;
  const { decision, requests, path } = selected;
  const total = path.reduce((n, part) => n + part.ms, 0);
  function report() {
    return { groups: [false, true].map(usedTool => {
      const set = rows.filter(row => row.usedTool === usedTool);
      return { usedTool, total: set.length, all: bottlenecks(set, false), slowest5: bottlenecks(set, true) };
    }), columns: columns.map(c => c[0]), rows, review };
  }
  function html() {
    const doc = document.implementation.createHTMLDocument("VoiceAgent 延迟分析");
    const heading = doc.createElement("h1");
    heading.textContent = doc.title;
    doc.body.append(heading);
    for (const group of report().groups) {
      if (!group.total) continue;
      for (const [name, result] of [["全部", group.all], ["最慢 5%", group.slowest5]] as const) {
        const h = doc.createElement("h2");
        h.textContent = (group.usedTool ? "工具轮" : "普通轮") + " · " + name + "　" + result.count + " / " + group.total;
        doc.body.append(h);
        const table = doc.createElement("table");
        const cells = [["阶段", "累计占比", "样本", "P50（ms）", "P95（ms）"],
          ...result.stages.map(s => [s.label, (100*s.share).toFixed(1) + "%", s.count, ms(s.p50), ms(s.p95)])];
        for (const values of cells) {
          const row = table.insertRow();
          for (const value of values) row.insertCell().textContent = String(value);
        }
        doc.body.append(table);
      }
    }
    const note = doc.createElement("p");
    note.textContent = "统计从估算尾音到正文设备首音的完整路径，排除失败、取消、忽略和时间倒序。模型首文本等待含网络与服务端耗时。";
    doc.body.append(note);
    const style = doc.createElement("style");
    style.textContent = "body{max-width:900px;margin:40px auto;font:16px/1.7 sans-serif;color:#143c30}table{width:100%;border-collapse:collapse}td{padding:6px;border-bottom:1px solid #ddd}tr:first-child{background:#eff4ee;font-weight:bold}";
    doc.head.append(style);
    download("report.html", "<!doctype html><meta charset=utf-8>" + doc.documentElement.outerHTML, "text/html");
  }
  function csv() {
    const labels = Array.from(new Set(rows.flatMap(r => r.path.map(p => p.label))));
    const data = [["回合", "工具轮", "失败", "中断", "忽略", ...columns.map(c => c[0]), ...labels.map(l => "分解/" + l)],
      ...rows.map((r, i) => [i + 1, +r.usedTool, +!!r.failure, +r.cancelled, +r.ignored, ...r.phases,
        ...labels.map(l => r.path.find(p => p.label === l)?.ms.toFixed(2))])];
    download("turns.csv", "\uFEFF" + data.map(line => line.join(",")).join("\r\n"), "text/csv");
  }
  return <section aria-label="瓶颈分析">
    {rows.at(-1)?.piTraceVersion === 0 && <p className="notice">当前 Pi 语音插件未上报计时，请重新打开新版 Pi 客户端。</p>}
    {exports && createPortal(<>
      <button onClick={html}>导出 HTML</button>
      <button onClick={csv}>导出 CSV</button>
      <button onClick={() => download("summary.json", JSON.stringify(report(), null, 2), "application/json")}>导出分析 JSON</button>
    </>, exports)}
    {overview}
    <div className="workspace">
      <aside>
        <div className="line"><h2>回合 <small>{rows.length}</small></h2>
          <button className="link" onClick={() => table.current?.showModal()}>逐轮耗时表</button>
        </div>
        <div className="turns">
          {rows.map((row, i) => {
            const status = latencyRowStatus(row, recording);
            return <button key={row.id} ref={row === selected ? activeTurn : null} aria-label={`第 ${i + 1} 轮`} aria-pressed={row === selected} onClick={() => choose(row.id)}>
              <span className="number">{String(i+1).padStart(2,"0")}</span>
              <span className="turn-text" title={transcripts?.get(row.id)}>{transcripts?.get(row.id) || `${row.usedTool ? "工具轮" : "普通轮"}`}</span>
              <span className="turn-meta" title={row.failure}>
                {row.interruption && "打断 · "}{row.usedTool && transcripts?.get(row.id) && "工具 · "}
                {status || `内容首音 ${ms(row.phases[9])} ms`}
              </span>
            </button>;
          })}
        </div>
      </aside>
      <section className="inspector">
        <div className="line selected">
          <h2>第 {rows.indexOf(selected)+1} 轮</h2>
          {decision && <span className="decision">{reasons[decision.reason ?? ""] ?? "判停"} · {ms(selected.phases[0])} ms</span>}
          <button className="link" onClick={() => breakdown.current?.showModal()}>耗时明细</button>
        </div>
        {children ?? <div className="live-phases">{columns.map(([label,hint],i) =>
          <div key={label} title={hint}>{label}<strong>{ms(selected.phases[i])} ms</strong></div>)}</div>}
        {reviewSummary}
      </section>
    </div>
    <dialog className="wide" ref={table} aria-label="逐轮耗时表">
      <div className="line"><h2>逐轮耗时表</h2><button className="icon" aria-label="关闭" onClick={() => table.current?.close()}>×</button></div>
          <div className="table-scroll" tabIndex={0} aria-label="延迟数据表">
            <table>
              <thead><tr><th scope="col">回合</th>{columns.map(([label, hint]) =>
                <th scope="col" title={hint} key={label}>{label}</th>)}</tr></thead>
              <tbody>
                {rows.map((row, i) => {
                  const rowStatus = latencyRowStatus(row, recording);
                  return <tr key={row.id} aria-selected={selected === row} onClick={() => choose(row.id)}>
                    <th scope="row" title={[row.asr, row.tts].filter(Boolean).join(" / ")}>
                      <button onClick={e => { e.stopPropagation(); choose(row.id); }} aria-pressed={selected === row}>第 {i + 1} 轮</button>
                      {transcripts?.get(row.id) && <span className="transcript" title={transcripts.get(row.id)}>{transcripts.get(row.id)}</span>}
                      {row.interruption && <small>打断</small>}{row.usedTool && <small>工具</small>}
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
          <p className="footnote">单位为 ms。每列只统计已测得的耗时。尾音来自最后一帧人声，首音按设备输出估算。内容首音跳过常见独立开场语。</p>
    </dialog>
    <dialog ref={breakdown} aria-label="耗时明细">
      <div className="line"><h2>第 {rows.indexOf(selected)+1} 轮 · 耗时明细</h2><button className="icon" aria-label="关闭" onClick={() => breakdown.current?.close()}>×</button></div>
      {transcripts?.get(selected.id) && <p>{transcripts.get(selected.id)}</p>}
      <p>{[selected.asr, selected.tts].filter(Boolean).join(" / ")}</p>
    {decision && <p>判停策略 {decision.strategy ?? "—"} · {reasons[decision.reason ?? ""] ?? "原因未记录"} · 阈值 {ms(decision.timeoutMs)} ms · 静音 {ms(decision.silenceMs)} ms · 完成概率 {decision.completion?.toFixed(2) ?? "—"} {decision.completionUsed != null && (decision.completionUsed ? "参与决策" : "未参与决策")}</p>}
    {!!path.length ? <>
      <div className="waterfall">{path.map((s,i) => <div key={s.label}>
        <span>{s.label}</span><span className="rail"><i style={{left: (path.slice(0,i).reduce((a,b) => a + b.ms,0) / (total || 1)) * 100 + "%", width: s.ms / (total || 1) * 100 + "%"}} /></span>
        <span>{s.ms.toFixed(1)} ms</span></div>)}</div>
    </> : <p className="notice">内容首音路径尚不完整或时间倒序，保留原始时间点。</p>}
    <p className="footnote">ASR {selected.reused == null ? "收尾方式未知" : selected.reused ? "复用临时结果" : "最终解码"} · 正文首段 {selected.chars ?? "—"} 字符 · 合成前排队 {selected.depth ?? "—"} 段 · 时钟往返半程 {selected.clockError?.toFixed(2) ?? "未校准"} ms</p>
    {requests.map(q => <p key={q.id}>模型调用 #{q.id} {q.model}　从请求前回调到响应头 {ms(q.headers == null ? null : q.headers-q.start)} ms，首个文本 {ms(q.first == null ? null : q.first-q.start)} ms，消息结束 {ms(q.end == null ? null : q.end-q.start)} ms</p>)}
    {selected.tools.map(q => <p key={q.id}>工具 #{q.id}　{ms(q.ms)} ms</p>)}
    <p className="footnote">模型等待含网络和服务端等待。工具轮、多次请求或缺少独立事件时合并显示 Pi 至可播文本。等待正文分段可能含开场语及后续文本生成。</p>
    </dialog>
  </section>;
}
