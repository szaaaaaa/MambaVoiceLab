import { expect, it } from "vitest";
import { latencyRows, latencyRowStatus, latencySummaries, parseLatencyMark, recordingMarks, type LatencyMark } from "../../apps/desktop/renderer/latency";

it("pairs the first content segment with its own synthesis stages and excludes text from export", () => {
  const traceId = "turn";
  const marks: LatencyMark[] = [
    { traceId, stage: "speech_end", atMs: 100 },
    { traceId, stage: "endpoint", atMs: 520 },
    { traceId, stage: "asr_final", atMs: 550 },
    { traceId, stage: "submitted", atMs: 555 },
    { traceId, stage: "llm_text", atMs: 755 },
    { traceId, stage: "tts_sent", segment: 0, introOnly: true, atMs: 800 },
    { traceId, stage: "tts_sent", segment: 1, introOnly: false, atMs: 900 },
    { traceId, stage: "tts_started", segment: 1, atMs: 1000 },
    { traceId, stage: "tts_chunk", segment: 1, atMs: 1150 },
    { traceId, stage: "audio_out", segment: 1, atMs: 1250 },
    { traceId, stage: "audio_out", segment: 0, atMs: 950 },
    { traceId: "another-turn", stage: "submitted", atMs: 553 },
  ];
  const [row, unfinished] = latencyRows(marks);
  expect(row?.phases).toEqual([420, 30, 5, 200, 145, 100, 150, 100, 850, 1150]);
  expect(unfinished?.phases[9]).toBeUndefined();
  const decoded = parseLatencyMark({ ...marks[0], text: "private transcript" });
  expect(decoded).toEqual(marks[0]);
});

it("links old playback cancellation to the incoming utterance and its submission", () => {
  const traceId = "interruption";
  const stop = { traceId, stage: "barge_stop", atMs: 460, generationId: "old-gen", code: "partial" } as const;
  expect(parseLatencyMark({ ...stop, text: "private" })).toEqual(stop);
  const marks: LatencyMark[] = [
    { traceId, stage: "speech_end", atMs: 800 },
    { traceId, stage: "barge_start", atMs: 100 },
    stop,
    { traceId, stage: "submitted", atMs: 1500 },
    { traceId: "echo", stage: "barge_start", atMs: 2000 },
    { traceId, stage: "llm_text", atMs: 1600 },
    { traceId: "ordinary", stage: "submitted", atMs: 2100 },
  ];
  const rows = latencyRows(marks);
  expect(rows[0]?.interruption).toMatchObject({ status: "停播后已提交", stopMs: 360, generationId: "old-gen" });
  expect(rows[1]?.interruption?.status).toBe("检测到重叠");
  expect(rows[2]?.interruption).toBeUndefined();
  expect(recordingMarks(marks, "latency").map((mark) => mark.stage)).toEqual([
    "speech_end", "submitted", "llm_text", "submitted",
  ]);
  expect(recordingMarks(marks, "interruption").map((mark) => mark.stage)).toEqual([
    "speech_end", "barge_start", "barge_stop", "submitted", "barge_start",
  ]);
});

it("distinguishes old Pi, suppressed turns, and missing playback measurements", () => {
  const rows = latencyRows([
    { traceId: "old", atMs: 100, stage: "speech_end", piTraceVersion: 0 },
    { traceId: "ignored", atMs: 100, stage: "speech_end", piTraceVersion: 1 },
    { traceId: "ignored", atMs: 500, stage: "ignored" },
    { traceId: "missing", atMs: 100, stage: "speech_end", piTraceVersion: 1 },
    { traceId: "missing", atMs: 500, stage: "asr_received" },
    { traceId: "missing", atMs: 501, stage: "submitted" },
    { traceId: "empty", atMs: 100, stage: "speech_end", piTraceVersion: 0 },
    { traceId: "empty", atMs: 500, stage: "error", code: "empty_asr" },
  ]);
  expect(rows.map((r) => latencyRowStatus(r, false))).toEqual([
    "Pi 插件未上报", "未提交", "缺少播放时间", "ASR 转写为空",
  ]);
});

it("counts observed stages before interruption without treating late audio as a first response", () => {
  const rows = latencyRows([
    { traceId: "played", atMs: 100, stage: "speech_end" },
    { traceId: "played", atMs: 500, stage: "endpoint" },
    { traceId: "played", atMs: 800, stage: "audio_out", segment: 0 },
    { traceId: "played", atMs: 900, stage: "cancelled" },
    { traceId: "stopped", atMs: 100, stage: "speech_end" },
    { traceId: "stopped", atMs: 510, stage: "endpoint" },
    { traceId: "stopped", atMs: 750, stage: "cancelled" },
    { traceId: "stopped", atMs: 800, stage: "audio_out", segment: 0 },
  ]);
  expect(rows.map((row) => latencyRowStatus(row, false))).toEqual(["首音后中断", "首音前中断"]);
  const [ordinary] = latencySummaries(rows);
  expect(ordinary?.[0]).toMatchObject({ count: 2, p50: 400, p95: 410 });
  expect(ordinary?.[8]).toMatchObject({ count: 1, p50: 700, p95: 700 });
});
