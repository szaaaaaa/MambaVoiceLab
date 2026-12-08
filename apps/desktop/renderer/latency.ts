import { computePercentiles } from "@voice-agent/metrics";

const stages = [
  "speech_end", "endpoint", "asr_final", "asr_received", "submitted", "llm_text", "tool",
  "tts_sent", "tts_queued", "tts_started", "tts_chunk", "audio_out", "finished", "ignored", "cancelled", "error",
  "barge_start", "barge_stop",
] as const;

type Stage = (typeof stages)[number];

export interface LatencyMark {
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
    const failure = events.find((e) => e.stage === "error")?.code;
    const bargeStart = at("barge_start");
    const bargeStop = events.find((e) => e.stage === "barge_stop");
    return {
      id,
      asr: events.find((e) => e.asr)?.asr,
      tts: events.find((e) => e.stage === "tts_started" && e.segment === focus)?.tts,
      usedTool: at("tool") !== undefined,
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
