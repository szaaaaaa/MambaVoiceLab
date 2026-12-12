import { TurnReview } from "./turn-review";
import { useEffect, useRef, useState, type FormEvent } from "react";

type Attempt = {
  attempt_id: string; start_ms: number; end_ms: number | null; source: string; result: string;
  transcript?: string; spoken?: string; intent?: string; note?: string; retry_of?: string;
  queue_cleared_ms?: number; attribution_uncertain?: boolean;
};
export type Session = {
  session_id: string; started_at: string; state: string; duration_ms: number | null;
  counts: Record<string, number>; dropped: Record<string, number>; error?: string;
  missing_tracks?: string[]; end_reason?: string; attempts?: Attempt[]; markers?: number[];
  actual_stop_reason: string; config: unknown;
};
const outcomes = {
  review: "待复核", stopped: "成功终止旧回复", continued: "没有停止", ducked: "仅降低音量",
  resumed: "暂停后继续旧回复", insufficient: "证据不足",
};

export function RecordingReview({ current, url, request, act, busy, setError }: {
  current: Session; url: string; request: <T>(path: string, method?: string, body?: object) => Promise<T>;
  act: (action: () => Promise<void>) => Promise<void>; busy: boolean; setError: (message: string) => void;
}) {
  const id = current.session_id;
  const [detail, setDetail] = useState<Session>();
  const [track, setTrack] = useState("mic");
  const [edit, setEdit] = useState<Attempt>();
  const [events, setEvents] = useState<unknown[]>([]);
  const [seek, setSeek] = useState(0);
  const primary = useRef<HTMLAudioElement>(null);
  const secondary = useRef<HTMLAudioElement>(null);
  const attempts = detail?.attempts ?? [];
  const selection = useRef(0);

  useEffect(() => {
    let cancelled = false;
    void request<Session>(`/${id}`).then(value => { if (!cancelled) setDetail(value); })
      .catch(reason => { if (!cancelled) setError(reason.message); });
    return () => { cancelled = true; selection.current++; };
  }, [id]);

  useEffect(() => {
    const players = [primary.current, secondary.current];
    return () => { for (const audio of players) audio?.pause(); };
  }, [id, track]);

  function goTo(ms: number) {
    setSeek(ms);
    for (const audio of [primary.current, secondary.current]) {
      if (audio && Number.isFinite(audio.duration)) audio.currentTime = Math.min(audio.duration, ms / 1000);
    }
  }

  function sound(path: string) { return url + `/audio/${path}`; }

  function selectAttempt(row: Attempt) {
    const token = ++selection.current;
    setEvents([]);
    setEdit(row);
    goTo(row.start_ms);
    void request<unknown[]>(`/${id}/events?start=${Math.max(0, row.start_ms - 1500)}&end=${(row.end_ms ?? row.start_ms) + 3000}`)
      .then(data => { if (selection.current === token) setEvents(data); })
      .catch(reason => { if (selection.current === token) setError(reason.message); });
  }

  function save(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const data = new FormData(event.currentTarget);
    void act(async () => {
      const next = await request<Attempt[]>(`/${id}/attempts`, "PUT", {
        ...Object.fromEntries(data), attempt_id: edit?.attempt_id || undefined,
        start_ms: Number(data.get("start")) * 1000, end_ms: Number(data.get("end")) * 1000,
        attribution_uncertain: data.has("attribution_uncertain"),
      });
      setDetail((old) => old ? { ...old, attempts: next } : old);
      setEdit(undefined);
    });
  }

  const player = <section aria-label="会话回听">
      <div className="diag-line">
      <label><select aria-label="回听音轨" value={track} onChange={(event) => {
        setSeek((primary.current?.currentTime ?? 0) * 1000); setTrack(event.currentTarget.value);
      }}>
        <option value="mic">原始麦克风</option><option value="output">Pi 输出</option>
        <option value="processed">处理后麦克风</option><option value="both">麦克风 + Pi 输出</option>
      </select></label>
      <audio key={`${id}:${track}`} ref={primary} controls src={sound(track === "both" ? "mic" : track)}
        onLoadedMetadata={() => goTo(seek)} onPlay={() => { if (secondary.current && primary.current) {
          secondary.current.currentTime = primary.current.currentTime;
          void secondary.current.play().catch(() => setError("输出音轨无法同步播放。"));
        } }}
        onPause={() => secondary.current?.pause()} onEnded={() => secondary.current?.pause()}
        onRateChange={() => { if (secondary.current && primary.current) secondary.current.playbackRate = primary.current.playbackRate; }}
        onTimeUpdate={e => {
          setSeek(e.currentTarget.currentTime * 1000);
          if (secondary.current && primary.current &&
          Math.abs(secondary.current.currentTime - primary.current.currentTime) > 0.15) {
          secondary.current.currentTime = primary.current.currentTime;
        } }}
        onSeeking={() => { if (secondary.current && primary.current) secondary.current.currentTime = primary.current.currentTime; }} />
      {track === "both" && <audio key={id} ref={secondary} src={sound("output")} />}
      {!!detail?.markers?.length && <select aria-label="问题标记" value="" onChange={e => goTo(+e.target.value)}>
        <option value="" disabled>标记 ({detail.markers.length})</option>
        {detail.markers.map((ms, index) => <option key={index} value={ms}>问题标记 {(ms / 1000).toFixed(2)} 秒</option>)}
      </select>}
      </div>
    </section>;

  return <section className="measurements" aria-label="会话复核">
    <TurnReview url={url} duration={current.duration_ms ?? 0} seek={goTo} cursor={seek} player={player}
      attempts={attempts} markers={detail?.markers ?? []} />
    <details className="panel review">
      <summary>打断复核 <small>{attempts.length} 条记录 · {attempts.filter(a => a.result === "review").length} 条待复核</small></summary>
      <button onClick={() => {
        selection.current++;
        const start_ms = seek;
        setEvents([]);
        setEdit({ attempt_id: "", start_ms, end_ms: Math.min(current.duration_ms ?? Infinity, start_ms + 1000), source: "manual", result: "review" });
      }} disabled={!detail || busy}>补记打断</button>
      {detail && !attempts.length && <p>已保存本次会话，尚无打断条目。可以回听并补记。</p>}
      {!!attempts.length && <div className="table-scroll"><table>
        <thead><tr><th>尝试</th><th>时间（秒）</th><th>用户内容</th><th>结果</th><th>来源</th></tr></thead>
        <tbody>{attempts.map((row, index) => <tr key={row.attempt_id}>
          <th scope="row"><button onClick={() => selectAttempt(row)}>{index + 1} · 详情</button></th>
          <td><button onClick={() => goTo(Math.max(0, row.start_ms - 1500))} title="提前 1.5 秒回听">{(row.start_ms / 1000).toFixed(2)}</button></td><td>{row.spoken || row.transcript || "待复核"}</td>
          <td>{outcomes[row.result as keyof typeof outcomes]}</td>
          <td>{row.source === "both" ? "自动 + 人工" : row.source === "automatic" ? "自动候选" : "人工补记"}</td>
        </tr>)}</tbody>
      </table></div>}
      {edit && <form key={edit.attempt_id || edit.start_ms} onSubmit={save} className="measurements">
        <p>系统转写 {edit.transcript || (current.state === "incomplete" ? "记录不完整，无法确认" : "未观测到")}</p>
        <label>发声开始（秒） <input name="start" type="number" step="0.001" min="0" required defaultValue={(edit.start_ms / 1000).toFixed(3)} /></label>{" "}
        <label>发声结束（秒） <input name="end" type="number" step="0.001" min="0" required defaultValue={((edit.end_ms ?? edit.start_ms + 1000) / 1000).toFixed(3)} /></label>
        <p><label>人工确认原话 <input name="spoken" defaultValue={edit.spoken} /></label>{" "}
          <label>意图 <input name="intent" defaultValue={edit.intent} /></label></p>
        {edit.source === "manual" && attempts.some((r) => r.source === "automatic") && <p>
          <label>关联同一次自动候选 <select name="merge_with"><option value="">不关联</option>
            {attempts.filter((r) => r.source === "automatic").map((r) =>
              <option key={r.attempt_id} value={r.attempt_id}>{(r.start_ms / 1000).toFixed(2)} 秒 {r.transcript}</option>)}
          </select></label>
        </p>}
        <p><label>观察结果 <select name="result" defaultValue={edit.result}>
          {Object.entries(outcomes).map(([value, label]) => <option key={value} value={value}>{label}</option>)}
        </select></label>{" "}
          <label>重试自 <select name="retry_of" defaultValue={edit.retry_of ?? ""}>
            {edit.retry_of && !attempts.some((row) => row.attempt_id === edit.retry_of) &&
              <option value={edit.retry_of}>原尝试已删除</option>}
            <option value="">无</option>{attempts.filter((r) => r.attempt_id !== edit.attempt_id).map((r) =>
              <option key={r.attempt_id} value={r.attempt_id}>{(r.start_ms / 1000).toFixed(2)} 秒 {r.spoken || r.transcript}</option>)}
          </select></label>{" "}<label><input type="checkbox" name="attribution_uncertain" defaultChecked={edit.attribution_uncertain} /> 停播归因不确定</label></p>
        <p><label>备注 <textarea name="note" defaultValue={edit.note} /></label></p>
        <button type="submit" disabled={busy}>保存标注</button>{" "}<button type="button" onClick={() => setEdit(undefined)}>关闭</button>
        {edit.attempt_id && <button type="button" disabled={busy} onClick={() => {
          if (!window.confirm("从列表和导出摘要中删除这条打断记录？")) return;
          void act(async () => {
            const next = await request<Attempt[]>(`/${id}/attempts/${encodeURIComponent(edit.attempt_id)}`, "DELETE");
            setDetail((old) => old ? { ...old, attempts: next } : old);
            setEdit(undefined);
          });
        }}>删除此条</button>}
        <details><summary>观测事件</summary><pre>{JSON.stringify(events, null, 2)}</pre></details>
      </form>}
    </details>
    <details className="panel review"><summary>会话配置与完整性</summary><pre>{JSON.stringify(current, null, 2)}</pre></details>
  </section>;
}
