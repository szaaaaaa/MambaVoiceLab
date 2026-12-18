import { createRequire } from "node:module";
import { describe, expect, it } from "vitest";

const { parsePlan, streamTokens } = createRequire(import.meta.url)("../../apps/computer-use/vision.cjs");
const locate = { decision: "execute", action: "locate", target: "B3a", value: null };
const ignored = { decision: "ignore", action: null, target: null, value: null };

describe("Vision plan validation", () => {
  it("accepts single executable, clarification and no-op plans", () => {
    expect(parsePlan("B3a")).toEqual(locate);
    expect(parsePlan("忽略")).toEqual(ignored);
    expect(parsePlan("澄清")).toEqual({ ...ignored, decision: "clarify" });
    expect(parsePlan("放大一级")).toEqual({decision:"execute", action:"zoom", target:"map", value:1.25});
  });

  it("rejects truncated, multiple, unknown and inconsistent actions", () => {
    const valid = JSON.stringify(locate);
    const invalid = [
      { ...locate, target: "B5" }, { ...locate, action: "shell" }, { ...locate, value: "null" },
      { ...locate, extra: true }, { ...ignored, action: "stop" }, { ...ignored, decision: "unknown" },
      [locate], null,
    ];
    for (const raw of ["B3", "B5", "放大一级停止", "B3a\n", valid.slice(0, -1), valid + valid, ...invalid.map(p => JSON.stringify(p))]) {
      expect(() => parsePlan(raw)).toThrow(/合法/);
    }
  });
});

const delta = (content: string) => 'data: ' + JSON.stringify({ choices: [{ delta: { content } }] }) + "\r\n\r\n";

describe("Vision SSE stream", () => {
  it("decodes split UTF-8, accumulates partial text and stops at the first [DONE]", async () => {
    const bytes = Buffer.from(": keep-alive\n\n" + delta("门控") + delta("递推") +
      'data: {"timings":{"prompt_ms":12}}\n\ndata: [DONE]\n\n' + delta("忽略"));
    const updates: string[] = [];
    const result = await streamTokens(Array.from(bytes, b => Uint8Array.of(b)), (s: string) => updates.push(s));
    expect(updates).toEqual(["门控", "门控递推"]);
    expect(result).toEqual({ text: "门控递推", first: expect.any(Number), timings: { prompt_ms: 12 } });
  });

  it("rejects even a complete-looking plan when the stream ends without [DONE]", async () => {
    await expect(streamTokens([Buffer.from(delta(JSON.stringify(locate)))])).rejects.toThrow(/中断/);
  });

  it("rejects empty completions and propagates server errors", async () => {
    await expect(streamTokens([Buffer.from("data: [DONE]\n\n")])).rejects.toThrow(/没有返回内容/);
    const error = Buffer.from('data: {"error":{"message":"推理超时"}}\n\n');
    await expect(streamTokens([error])).rejects.toThrow("推理超时");
  });
});
