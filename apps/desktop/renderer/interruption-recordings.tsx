import { useEffect, useRef, useState, type FormEvent } from "react";

type Attempt = {
  attempt_id: string; start_ms: number; end_ms: number | null; source: string; result: string;
  transcript?: string; spoken?: string; intent?: string; note?: string; retry_of?: string;
  queue_cleared_ms?: number; attribution_uncertain?: boolean;
};
type Session = {
  session_id: string; started_at: string; state: string; duration_ms: number | null;
  counts: Record<string, number>; dropped: Record<string, number>; error?: string;
  missing_tracks?: string[]; end_reason?: string; attempts?: Attempt[]; markers?: number[];
  actual_stop_reason: string; config: unknown;
};
const outcomes = {
  review: "待复核", stopped: "成功终止旧回复", continued: "没有停止", ducked: "仅降低音量",
  resumed: "暂停后继续旧回复", insufficient: "证据不足",
};

export function InterruptionRecordings() {
  const [base, setBase] = useState("");
  const [sessions, setSessions] = useState<Session[]>([]);
  const [id, setId] = useState("");
  const [detail, setDetail] = useState<Session>();
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [track, setTrack] = useState("mic");
  const [edit, setEdit] = useState<Attempt>();
  const [events, setEvents] = useState<unknown[]>([]);
  const [seek, setSeek] = useState(0);
  const primary = useRef<HTMLAudioElement>(null);
  const secondary = useRef<HTMLAudioElement>(null);
  const active = sessions.find((s) => s.state === "recording");
  const current = sessions.find((s) => s.session_id === id);
  const attempts = detail?.session_id === id ? detail.attempts ?? [] : [];
  const canReview = current && current.state !== "recording";
  const route = "/v1/interruption-recordings";

  async function request(path = "", method?: string, body: object = {}) {
    const res = await fetch(base + route + path, {
      cache: "no-store", ...(method && { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }),
    });
    if (!res.ok) {
      if (res.status === 404 && path === "") {
        throw new Error("当前语音后端未加载打断录制功能。请重启语音后端，再开始记录。");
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

  async function refresh() {
    const list: Session[] = await request();
    setSessions(list);
    setId((previous) => previous || list.find((s) => s.state === "recording")?.session_id || list[0]?.session_id || "");
  }

  useEffect(() => {
    if (!base) return;
    const poll = () => void refresh().catch((reason) => setError(reason.message));
    poll();
    const timer = window.setInterval(poll, 1200);
    return () => window.clearInterval(timer);
  }, [base]);

  useEffect(() => {
    if (!base || !id || !current) return;
    let cancelled = false;
    void request(`/${id}`).then((value) => { if (!cancelled) setDetail(value); })
      .catch((reason) => { if (!cancelled) setError(reason.message); });
    return () => { cancelled = true; };
  }, [base, id, current?.state]);

  useEffect(() => {
    const players = [primary.current, secondary.current];
    return () => { for (const audio of players) audio?.pause(); };
  }, [id, track, canReview, active?.session_id]);

  async function act(action: () => Promise<void>) {
    if (busy) return;
    setBusy(true);
    setError("");
    try { await action(); } catch (reason) { setError((reason as Error).message); }
    finally { setBusy(false); }
  }

  function goTo(ms: number) {
    setSeek(ms);
    for (const audio of [primary.current, secondary.current]) {
      if (audio && Number.isFinite(audio.duration)) audio.currentTime = Math.min(audio.duration, ms / 1000);
    }
  }

  function sound(path: string) { return base + route + `/${id}/audio/${path}`; }

  function selectAttempt(row: Attempt) {
    setEdit(row);
    goTo(Math.max(0, row.start_ms - 1500));
    void request(`/${id}/events?start=${Math.max(0, row.start_ms - 1500)}&end=${(row.end_ms ?? row.start_ms) + 3000}`)
      .then(setEvents).catch((reason) => setError(reason.message));
  }

  function save(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const data = new FormData(event.currentTarget);
    void act(async () => {
      const next = await request(`/${id}/attempts`, "PUT", {
        ...Object.fromEntries(data), attempt_id: edit?.attempt_id || undefined,
        start_ms: Number(data.get("start")) * 1000, end_ms: Number(data.get("end")) * 1000,
        attribution_uncertain: data.has("attribution_uncertain"),
      });
      setDetail((old) => old ? { ...old, attempts: next } : old);
      setEdit(undefined);
    });
  }

  return <>
    <section className="controls" aria-label="打断录制控制">
      <button className="primary" disabled={busy || !base} onClick={() => void act(async () => {
        if (active) {
          await request(`/${active.session_id}/stop`, "POST");
          setId(active.session_id);
        } else {
          primary.current?.pause();
          const created = await request("", "POST");
          setId(created.session_id);
        }
        await refresh();
      })}>{active ? "停止记录" : "开始记录"}</button>
      {active && <button disabled={busy} onClick={() => void act(async () => {
        await request(`/${active.session_id}/marker`, "POST");
        setId(active.session_id);
        setDetail(await request(`/${active.session_id}`));
      })}>标记可能漏检</button>}
      <button disabled={busy || !!active || !canReview} onClick={() => {
        const link = document.createElement("a");
        link.href = base + route + `/${id}/export`;
        link.download = `interruption-${id}.zip`;
        link.click();
      }}>导出打断记录</button>
      {canReview && <button disabled={busy} onClick={() => {
        if (!window.confirm("永久删除此会话及其音频、日志和标注？删除后无法恢复。")) return;
        void act(async () => {
          await request(`/${id}`, "DELETE");
          setEdit(undefined);
          setDetail(undefined);
          setSeek(0);
          setId("");
          await refresh();
        });
      }}>删除会话</button>}
      <span>{active?.error ? "录制写入失败" : active ? `记录中 ${((active.duration_ms ?? 0) / 1000).toFixed(1)} 秒` : current ? "已结束" : "未记录"} · {attempts.length} 条</span>
    </section>
    {error && <p className="notice" role="alert">{error}</p>}
    {sessions.length > 0 && <label>会话 <select value={id} onChange={(event) => {
      setId(event.currentTarget.value); setEdit(undefined); setSeek(0); setEvents([]);
    }}>{sessions.map((s) => <option key={s.session_id} value={s.session_id}>
      {new Date(s.started_at).toLocaleString()} · {{ recording: "记录中", saved: "已保存", incomplete: "不完整" }[s.state]}
    </option>)}</select></label>}
    {current && <p className="footnote">
      {current.counts.mic ? "麦克风已收到音频" : "尚未收到麦克风音频"} · {current.counts.output ? "已收到设备提交音频" : "尚未收到输出音频"}
      {current.state === "incomplete" && " · 录制不完整"}
      {current.end_reason === "backend_exit" && " · 后端异常退出"}
      {current.missing_tracks?.length ? ` · 缺少音轨 ${current.missing_tracks.join(" / ")}` : ""}
      {current.error && ` · 写入失败 ${current.error}`}
      {!!Object.keys(current.dropped).length && ` · 队列丢失 ${JSON.stringify(current.dropped)}`}
      {!!current.counts.audio_gap && ` · ${current.counts.audio_gap} 处音频缺口或设备异常`}
    </p>}
    {canReview && !active && <section className="measurements" aria-label="会话回听">
      <label>音轨 <select value={track} onChange={(event) => {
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
        onTimeUpdate={() => { if (secondary.current && primary.current &&
          Math.abs(secondary.current.currentTime - primary.current.currentTime) > 0.15) {
          secondary.current.currentTime = primary.current.currentTime;
        } }}
        onSeeking={() => { if (secondary.current && primary.current) secondary.current.currentTime = primary.current.currentTime; }} />
      {track === "both" && <audio key={id} ref={secondary} src={sound("output")} />}
      <p className="footnote">播放器以会话开始为零点。Pi 输出来自设备回调，ADC / DAC 时间为设备估算。实际可听停播时间未测。</p>
      {detail?.markers?.map((ms, index) => <button key={index} onClick={() => goTo(Math.max(0, ms - 1500))}>问题标记 {(ms / 1000).toFixed(2)} 秒</button>)}
      <button onClick={() => {
        const start_ms = (primary.current?.currentTime ?? 0) * 1000;
        setEvents([]);
        setEdit({ attempt_id: "", start_ms, end_ms: Math.min(current.duration_ms ?? Infinity, start_ms + 1000), source: "manual", result: "review" });
      }}>补记打断</button>
      {!attempts.length && <p>已保存本次会话，尚无打断条目。可以回听并补记。</p>}
      {!!attempts.length && <div className="table-scroll"><table>
        <thead><tr><th>尝试</th><th>时间（秒）</th><th>用户内容</th><th>结果</th><th>来源</th></tr></thead>
        <tbody>{attempts.map((row, index) => <tr key={row.attempt_id}>
          <th scope="row"><button onClick={() => selectAttempt(row)}>{index + 1} · 详情</button></th>
          <td>{(row.start_ms / 1000).toFixed(2)}</td><td>{row.spoken || row.transcript || "待复核"}</td>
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
            const next = await request(`/${id}/attempts/${encodeURIComponent(edit.attempt_id)}`, "DELETE");
            setDetail((old) => old ? { ...old, attempts: next } : old);
            setEdit(undefined);
          });
        }}>删除此条</button>}
        <details><summary>观测事件</summary><pre>{JSON.stringify(events, null, 2)}</pre></details>
      </form>}
      <details><summary>会话配置与完整性</summary><pre>{JSON.stringify({ ...current, config: current.config }, null, 2)}</pre></details>
    </section>}
    {!current && <section className="empty"><p>尚未开始录制</p><span>录制期间会在本机保存麦克风、Pi 输出和转写。即使没有自动条目也能回听和补记。</span></section>}
  </>;
}
