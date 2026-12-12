import { computePercentiles } from "@voice-agent/metrics";

const stages = [
  "speech_end", "endpoint", "asr_final", "asr_received", "submitted", "llm_text", "tool",
  "tts_sent", "tts_queued", "tts_started", "tts_chunk", "audio_out", "finished", "ignored", "cancelled", "error",
  "barge_start", "barge_stop", "agent_start", "provider_request", "provider_headers",
  "first_text", "message_end", "tool_start", "audio_queued",
] as const;

type Stage = (typeof stages)[number];

const numericFields = ["requestId", "status", "toolId", "clockErrorMs", "timeoutMs", "silenceMs", "frameMs",
  "queuedMs", "dequeuedMs", "vadMs", "completion", "finalizeMs", "depth", "chars"] as const;

export interface LatencyMark extends Partial<Record<typeof numericFields[number], number>> {
  model?: string;
  reason?: string;
  strategy?: string;
  completionUsed?: boolean;
  reused?: boolean;
  traceId: string;
  stage: Stage;
  atMs: number;
  segment?: number;
  sessionId?: string;
  asr?: string;
  tts?: string;
  introOnly?: boolean;
  code?: string;
  generationId?: string;
  piTraceVersion?: number;
}

export const columns = [
  ["判停", "尾音估算到判停"],
  ["ASR 收尾", "判停到最终转写"],
  ["提交请求", "最终转写到 Pi 语音插件请求提交"],
  ["等待文本", "请求提交到首个可播文本，含 Pi 排队、模型响应和此前的工具操作"],
  ["分句", "首个可播文本到送出该段"],
  ["合成排队", "送出该段到开始合成，含传输"],
  ["合成首块", "开始合成到首个音频块"],
  ["播放", "首个音频块到设备首音估算"],
  ["首音", "尾音估算到首个设备输出"],
  ["内容首音", "尾音估算到首个非已知开场语的设备输出"],
] as const;

export type RecordingKind = "latency" | "interruption";

export function recordingMarks(marks: LatencyMark[], kind: RecordingKind): LatencyMark[] {
  const isBargeMark = (mark: LatencyMark) => mark.stage === "barge_start" || mark.stage === "barge_stop";
  if (kind === "latency") return marks.filter((mark) => !isBargeMark(mark));
  const ids = new Set(marks.filter(isBargeMark).map((mark) => mark.traceId));
  return marks.filter((mark) => ids.has(mark.traceId) &&
    (isBargeMark(mark) || ["speech_end", "asr_final", "submitted", "ignored", "error"].includes(mark.stage)));
}

export function parseLatencyMark(value: unknown): LatencyMark | undefined {
  if (typeof value !== "object" || value === null) return;
  const v = value as Record<string, unknown>;
  if (typeof v.traceId !== "string" || !stages.includes(v.stage as Stage)
      || typeof v.atMs !== "number" || !Number.isFinite(v.atMs)) return;
  return {
    traceId: v.traceId,
    stage: v.stage as Stage,
    atMs: v.atMs,
    ...Object.fromEntries(numericFields.filter((k) => Number.isFinite(v[k])).map((k) => [k, v[k]])),
    ...(typeof v.model === "string" ? { model: v.model } : {}),
    ...(typeof v.reason === "string" ? { reason: v.reason } : {}),
    ...(typeof v.strategy === "string" ? { strategy: v.strategy } : {}),
    ...(typeof v.completionUsed === "boolean" ? { completionUsed: v.completionUsed } : {}),
    ...(typeof v.reused === "boolean" ? { reused: v.reused } : {}),
    ...(typeof v.segment === "number" && Number.isSafeInteger(v.segment) && v.segment >= 0
      ? { segment: v.segment } : {}),
    ...(typeof v.sessionId === "string" ? { sessionId: v.sessionId } : {}),
    ...(typeof v.asr === "string" ? { asr: v.asr } : {}),
    ...(typeof v.tts === "string" ? { tts: v.tts } : {}),
    ...(typeof v.introOnly === "boolean" ? { introOnly: v.introOnly } : {}),
    ...(typeof v.code === "string" ? { code: v.code } : {}),
    ...(typeof v.generationId === "string" ? { generationId: v.generationId } : {}),
    ...(v.piTraceVersion === 0 || v.piTraceVersion === 1 ? { piTraceVersion: v.piTraceVersion } : {}),
  };
}

export function latencyRows(marks: LatencyMark[]) {
  const turns = new Map<string, LatencyMark[]>();
  for (const mark of marks) {
    if (!turns.has(mark.traceId)) turns.set(mark.traceId, []);
    turns.get(mark.traceId)!.push(mark);
  }
  const interval = (start?: number, end?: number) =>
    start !== undefined && end !== undefined && end - start >= -1
      ? Math.max(0, Math.round(end - start)) : undefined;

  return Array.from(turns, ([id, allEvents]) => {
    const cancelAt = allEvents.find((e) => e.stage === "cancelled")?.atMs;
    const events = cancelAt === undefined ? allEvents : allEvents.filter((e) => e.atMs <= cancelAt);
    const at = (stage: Stage, segment?: number) =>
      events.find((e) => e.stage === stage && e.segment === segment)?.atMs;
    const start = at("speech_end");
    const endpoint = at("endpoint");
    const final = at("asr_final");
    const commit = at("submitted");
    const text = at("llm_text");
    const audio = events.filter((e) => e.stage === "audio_out" && e.segment !== undefined)
      .sort((a, b) => a.atMs - b.atMs);
    const content = audio.find((e) => events.some(
      (request) => request.stage === "tts_sent" && request.segment === e.segment && request.introOnly === false,
    ));
    const focus = content?.segment ?? audio[0]?.segment
      ?? events.find((e) => e.stage === "tts_sent" && e.introOnly === false)?.segment;
    const sent = focus === undefined ? undefined : at("tts_sent", focus);
    const synthesis = focus === undefined ? undefined : at("tts_started", focus);
    const chunk = focus === undefined ? undefined : at("tts_chunk", focus);
    const decision = events.find(e => e.stage === "endpoint");
    const asr = events.find(e => e.stage === "asr_final");
    const requests = events.filter(e => e.stage === "provider_request").map(req => {
      const time = (stage: Stage) => events.find(e => e.stage === stage && e.requestId === req.requestId)?.atMs;
      return { id: req.requestId, model: req.model, start: req.atMs, headers: time("provider_headers"), first: time("first_text"),
        end: time("message_end") };
    });
    const tools = events.filter(e => e.stage === "tool_start").map(e => ({
      id: e.toolId, ms: interval(e.atMs, events.find(t => t.stage === "tool" && t.toolId === e.toolId)?.atMs),
    }));
    const path: { label: string; ms: number }[] = [];
    let cursor = start;
    let invalid = false;
    function step(label: string, end?: number) {
      if (end === undefined || cursor === undefined) { invalid = true; return; }
      if (end < cursor - 1) invalid = true;
      path.push({ label, ms: Math.max(0, end - cursor) });
      cursor = Math.max(end, cursor);
    }
    if (decision?.frameMs !== undefined && decision.timeoutMs !== undefined && start !== undefined) {
      step("策略静音", start + decision.timeoutMs);
      step("超出阈值", decision.frameMs);
      if (decision.queuedMs !== undefined) {
        step("输入调度", decision.queuedMs);
        step("输入排队", decision.dequeuedMs);
      }
      step("判停处理", endpoint);
    } else step("判停合计", endpoint);
    if (asr?.finalizeMs !== undefined) step("判停后调度", asr.finalizeMs);
    step("ASR 收尾", final);
    if (at("asr_received") !== undefined) step("ASR 传输", at("asr_received"));
    step("插件提交", commit);
    const req = requests[0];
    if (req && requests.length === 1 && req.first !== undefined && !tools.length && at("tool") === undefined) {
      if (at("agent_start") !== undefined) step("Pi 调度", at("agent_start"));
      step("请求准备", req.start);
      step("模型首文本等待", req.first);
      step("文本清洗", text);
    } else step("Pi 至可播文本合计", text);
    step("等待正文分段", sent);
    const queued = at("tts_queued", focus);
    if (queued !== undefined) step("TTS 传输", queued);
    step(queued === undefined ? "合成排队合计" : "合成排队", synthesis);
    step("合成首块", chunk);
    const audioQueued = at("audio_queued", focus);
    if (audioQueued !== undefined && content && audioQueued <= content.atMs) step("音频入队", audioQueued);
    step("等待播放", content?.atMs);
    const failure = events.find((e) => e.stage === "error")?.code;
    const bargeStart = at("barge_start");
    const bargeStop = events.find((e) => e.stage === "barge_stop");
    return {
      id, decision, requests, tools, path: invalid ? [] : path,
      reused: asr?.reused, clockError: events.find(e => e.clockErrorMs !== undefined)?.clockErrorMs,
      depth: events.find(e => e.stage === "tts_queued" && e.segment === focus)?.depth,
      chars: events.find(e => e.stage === "tts_sent" && e.segment === focus)?.chars,
      asr: events.find((e) => e.asr)?.asr,
      tts: events.find((e) => e.stage === "tts_started" && e.segment === focus)?.tts,
      usedTool: tools.length > 0 || at("tool") !== undefined,
      piTraceVersion: events.find((e) => e.stage === "speech_end")?.piTraceVersion,
      piReceived: at("asr_received") !== undefined,
      submitted: commit !== undefined,
      finished: at("finished") !== undefined,
      ignored: at("ignored") !== undefined,
      failure,
      cancelled: cancelAt !== undefined,
      interruption: bargeStart !== undefined || bargeStop ? {
        stopMs: interval(bargeStart, bargeStop?.atMs),
        trigger: bargeStop?.code,
        generationId: bargeStop?.generationId,
        status: bargeStop
          ? commit !== undefined ? "停播后已提交" : at("ignored") !== undefined ? "停播后未提交" : "已停播"
          : "检测到重叠",
      } : undefined,
      phases: [
        interval(start, endpoint), interval(endpoint, final), interval(final, commit), interval(commit, text),
        interval(text, sent), interval(sent, synthesis), interval(synthesis, chunk),
        focus === undefined ? undefined : interval(chunk, at("audio_out", focus)),
        interval(start, audio[0]?.atMs), interval(start, content?.atMs),
      ],
    };
  });
}

export type TurnRow = ReturnType<typeof latencyRows>[number];

export function bottlenecks(rows: TurnRow[], slowOnly: boolean) {
  const valid = rows.filter(r => r.path.length && !r.failure && !r.cancelled && !r.ignored)
    .sort((a, b) => b.phases[9]! - a.phases[9]!);
  const selected = slowOnly ? valid.slice(0, Math.ceil(valid.length * .05)) : valid;
  const byStage = new Map<string, number[]>();
  let total = 0;
  for (const row of selected) for (const { label, ms } of row.path) {
    if (!byStage.has(label)) byStage.set(label, []);
    byStage.get(label)!.push(ms);
    total += ms;
  }
  const stages = Array.from(byStage, ([label, values]) => ({
    label, ...computePercentiles(values), share: total ? values.reduce((s, n) => s + n, 0) / total : 0,
  })).sort((a, b) => b.share - a.share);
  return { complete: valid.length, count: selected.length, stages };
}

export function latencySummaries(rows: ReturnType<typeof latencyRows>) {
  return [false, true].map((usedTool) =>
    columns.map((_, i) => computePercentiles(rows.flatMap((row) => {
      const ms = row.phases[i];
      return row.usedTool === usedTool && ms !== undefined ? [ms] : [];
    }))),
  );
}

export function latencyRowStatus(row: ReturnType<typeof latencyRows>[number], recording: boolean): string | undefined {
  if (row.failure === "empty_asr") return "ASR 转写为空";
  if (row.failure) return "失败";
  if (row.cancelled) return row.phases[8] === undefined ? "首音前中断" : "首音后中断";
  if (row.ignored) return "未提交";
  if (row.piTraceVersion === 0) return "Pi 插件未上报";
  if (row.phases[9] !== undefined) return;
  if (recording) return row.finished ? "等待播放" : "进行中";
  if (!row.piReceived) return "缺少 Pi 计时";
  if (!row.submitted) return "缺少提交时间";
  return row.phases[8] !== undefined ? "无内容首音" : "缺少播放时间";
}
