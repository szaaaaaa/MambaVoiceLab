import { expect, it } from "vitest";
import { bottlenecks, latencyRows, parseLatencyMark, type LatencyMark } from "../../apps/desktop/renderer/latency";
import { reviewScores, turnIndex } from "../../apps/desktop/renderer/turn-review";

const traceId = "t";
const mark = (stage: LatencyMark["stage"], atMs: number, data: Partial<LatencyMark> = {}): LatencyMark =>
  ({ traceId, stage, atMs, ...data });
const marks = [
  mark("speech_end", 100), mark("endpoint", 735, {timeoutMs:600,frameMs:710,queuedMs:720,dequeuedMs:730}),
  mark("asr_final", 750), mark("asr_received", 755), mark("submitted", 760), mark("agent_start", 770),
  mark("provider_request", 780, { requestId: 1 }), mark("provider_headers", 800, { requestId: 1 }),
  mark("first_text", 970, { requestId: 1 }), mark("llm_text", 980),
  mark("tts_sent", 995, { segment: 1, introOnly: false }), mark("tts_queued", 1000, { segment: 1 }),
  mark("tts_started", 1030, { segment: 1 }), mark("tts_chunk", 1090, { segment: 1 }),
  mark("audio_queued", 1095, { segment: 1 }), mark("audio_out", 1100, { segment: 1 }),
];

it("splits a single critical path and ranks only complete, ordered and uncancelled turns", () => {
  const good = latencyRows(marks)[0]!;
  const bad = latencyRows(marks.map(m => m.stage === "first_text" ? {...m, atMs:999} : m))[0]!;
  expect(bad.path).toEqual([]);
  expect(good.path.reduce((s,p) => s+p.ms,0)).toBe(1000);
  expect(good.path).toContainEqual({label:"模型首文本等待",ms:190});
  expect(good.path).toContainEqual({label:"输入排队",ms:10});
  const ranked = bottlenecks([...Array(20).fill(good), bad, {...good,cancelled:true}], true);
  expect(ranked).toMatchObject({complete:20,count:1});
  expect(ranked.stages[0]).toMatchObject({label:"策略静音",share:.6});
  expect(parseLatencyMark({...marks[1],partial:"secret",requestId:Infinity})).toEqual(marks[1]);
  const multi = latencyRows([...marks,mark("provider_request",1030,{requestId:2})])[0]!;
  expect(multi.path.find(p => p.label === "模型首文本等待")).toBeUndefined();
});

it("counts early endpoints independently from early submission and playback, with half-open windows", () => {
  const scores = reviewScores({epoch:0,marks,labels:[
    {start:0,tail:90,end:760,kind:"pause"}, {start:760,tail:870,end:1100,kind:"end"},
  ]});
  expect(scores).toMatchObject({tp:0,fp:1,fn:1,cuts:1,commits:0,sounds:0});
  const hit = reviewScores({epoch:0,marks,labels:[{start:0,tail:80,end:1100,kind:"end"}]});
  expect(hit.windows[0]).toMatchObject({delay:655,vadBias:20,contentMs:1020});
});

it("links playback, barge-in and final transcripts by trace on the recording clock", () => {
  const index = turnIndex({ epoch: 50, marks: [
    ...marks, mark("speech_end", 2000, {traceId:"next"}), mark("barge_start", 1300, {traceId:"next"}),
    mark("asr_final", 3000, {traceId:"incomplete"}),
  ], decodes: [
    {t:55, id:traceId, text:"第一轮", final:true, compute:0},
    {t:60, id:traceId, text:"临时", final:false, compute:0},
    {t:70, id:"next", text:"第二轮", final:false, compute:0},
  ]});
  expect(index.transcripts.get(traceId)).toBe("第一轮");
  expect(index.transcripts.get("next")).toBe("第二轮");
  expect(index.anchors.get("next")).toBe(1950);
  expect(index.at(1240)).toBe(traceId);
  expect(index.at(1250)).toBe("next");
  expect(index.at(2950)).toBe("incomplete");
  expect(turnIndex({ epoch: 0, marks: [], decodes: [] }).at(0)).toBeUndefined();
});
