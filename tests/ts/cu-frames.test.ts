import { createRequire } from "node:module";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const require = createRequire(import.meta.url);
const { createFrames } = require("../../apps/computer-use/frames.cjs");
const tools = require("../../apps/computer-use/tools.cjs");

const frame = (hash: string) => ({ hash, jpeg: Buffer.from(hash), state: { section: hash } });

function pendingInference() {
  let finish!: () => void;
  const promise = new Promise<{ firstMs: number }>(resolve => {
    finish = () => resolve({ firstMs: 30 });
  });
  return { promise, finish };
}

type Result = { firstMs?: number; text?: string; plan?: { action: string; value?: number[] } };
function setup(desktop = false) {
  const grab = vi.fn(async (): Promise<ReturnType<typeof frame> | null> => frame("A1"));
  const inspect = vi.fn(async (_image: Buffer, _signal: AbortSignal): Promise<Result> => ({ firstMs: 5 }));
  const plan = vi.fn(async (_image: Buffer, _command: string, _signal: AbortSignal, _delta: (...args: string[]) => void): Promise<Result> => ({ firstMs: 10 }));
  const send = vi.fn();
  const frames = createFrames(grab, { inspect, plan }, send, () => true, { desktop });
  const logs = () => send.mock.calls.map(([event]) => event).filter(event => event.type === "log");
  return { frames, grab, inspect, plan, send, logs };
}

describe("Live frame scheduling", () => {
  beforeEach(() => { vi.useFakeTimers(); });
  afterEach(() => { vi.clearAllTimers(); vi.useRealTimers(); vi.restoreAllMocks(); });

  it("keeps only the newest pending image and skips repeated hashes", async () => {
    const { frames, grab, inspect, send } = setup();
    const busy = pendingInference();
    inspect.mockReturnValueOnce(busy.promise);
    frames.start();
    await vi.advanceTimersByTimeAsync(0);
    grab.mockResolvedValueOnce(frame("A2")).mockResolvedValue(frame("B3a"));
    await vi.advanceTimersByTimeAsync(400);
    expect(inspect).toHaveBeenCalledTimes(1);
    busy.finish();
    await vi.advanceTimersByTimeAsync(600);
    expect(grab).toHaveBeenCalledTimes(6);
    expect(inspect.mock.calls.map(([jpeg]) => jpeg.toString())).toEqual(["A1", "B3a"]);
    expect(send.mock.calls.map(([event]) => [event.seq, event.hash])).toEqual([[1, "A1"], [2, "B3a"]]);
  });

  it("preempts inspection with a fresh frame and resumes with the latest after planning", async () => {
    const { frames, grab, inspect, plan, send } = setup();
    const background = pendingInference(), foreground = pendingInference();
    inspect.mockReturnValueOnce(background.promise);
    plan.mockReturnValueOnce(foreground.promise);
    frames.start();
    await vi.advanceTimersByTimeAsync(0);
    grab.mockResolvedValueOnce(frame("B1")).mockResolvedValue(frame("C1"));
    const signal = new AbortController().signal;
    const onDelta = vi.fn();
    const result = frames.plan("放大一级", signal, onDelta);
    expect(inspect.mock.calls[0]![1].aborted).toBe(true);
    background.finish();
    await vi.advanceTimersByTimeAsync(400);
    expect(plan).toHaveBeenCalledWith(Buffer.from("B1"), "放大一级", signal, onDelta);
    expect(inspect).toHaveBeenCalledTimes(1);
    expect(send).not.toHaveBeenCalled();
    foreground.finish();
    await expect(result).resolves.toMatchObject({ state: { section: "B1" } });
    await vi.advanceTimersByTimeAsync(0);
    expect(send.mock.calls.map(([event]) => event.hash)).toEqual(["B1", "C1"]);
  });

  it("rejects a cancelled foreground result even if the model finishes normally", async () => {
    const { frames, plan, send } = setup();
    frames.start();
    await vi.advanceTimersByTimeAsync(0);
    const late = pendingInference(), controller = new AbortController();
    plan.mockReturnValueOnce(late.promise);
    const result = frames.plan("复位", controller.signal);
    await vi.advanceTimersByTimeAsync(0);
    expect(plan).toHaveBeenCalledTimes(1);
    controller.abort();
    late.finish();
    await expect(result).rejects.toMatchObject({ name: "AbortError" });
    expect(send).toHaveBeenCalledTimes(1);
  });

  it("aborts active inspection on close and discards pending and late frames", async () => {
    const { frames, grab, inspect, send } = setup();
    const busy = pendingInference();
    inspect.mockReturnValueOnce(busy.promise);
    frames.start();
    await vi.advanceTimersByTimeAsync(0);
    grab.mockResolvedValue(frame("C5"));
    await vi.advanceTimersByTimeAsync(200);
    frames.close();
    expect(inspect.mock.calls[0]![1].aborted).toBe(true);
    busy.finish();
    await vi.advanceTimersByTimeAsync(1000);
    expect(grab).toHaveBeenCalledTimes(2);
    expect(inspect).toHaveBeenCalledTimes(1);
    expect(send).not.toHaveBeenCalled();
  });

  it("pauses all capture and foreground work, then reads the same desktop afresh on resume", async () => {
    const { frames, grab, inspect, plan, send } = setup(true);
    inspect.mockResolvedValue({ text: "记事本", firstMs: 8 });
    frames.start();
    await vi.advanceTimersByTimeAsync(200);
    expect(inspect).toHaveBeenCalledOnce();
    expect(send).toHaveBeenLastCalledWith({ type: "scene", text: "记事本" });
    frames.setEnabled(false);
    await vi.advanceTimersByTimeAsync(1000);
    await expect(frames.plan("打开记事本", new AbortController().signal)).rejects.toThrow("恢复看屏");
    expect(grab).toHaveBeenCalledTimes(2);
    expect(plan).not.toHaveBeenCalled();
    frames.setEnabled(true);
    await vi.advanceTimersByTimeAsync(0);
    expect(inspect).toHaveBeenCalledTimes(2);
    expect(send).toHaveBeenCalledWith(expect.objectContaining({ type: "frame", seq: 2, ms: 8 }));
  });

  it("drops an in-flight capture and aborts late inspection after a target switch", async () => {
    const { frames, grab, inspect, send } = setup(true);
    let finishGrab!: (value: ReturnType<typeof frame>) => void;
    grab.mockReturnValueOnce(new Promise(resolve => { finishGrab = resolve; }));
    frames.start();
    frames.invalidate();
    finishGrab(frame("old"));
    await vi.advanceTimersByTimeAsync(0);
    expect(inspect).not.toHaveBeenCalled();
    const busy = pendingInference();
    inspect.mockReturnValueOnce(busy.promise).mockResolvedValue({ firstMs: 5, text: "新目标" });
    await vi.advanceTimersByTimeAsync(200);
    frames.invalidate();
    expect(inspect.mock.calls[0]![1].aborted).toBe(true);
    grab.mockResolvedValue(frame("new"));
    await vi.advanceTimersByTimeAsync(200);
    busy.finish();
    await vi.advanceTimersByTimeAsync(0);
    expect(send.mock.calls.map(([event]) => event.hash ?? event.text)).toEqual(["new", "新目标"]);
  });

  it.each(["pause", "invalidate"])("rejects stale foreground tokens and results after %s", async action => {
    const { frames, plan, send } = setup(true);
    const late = pendingInference(), delta = vi.fn();
    plan.mockReturnValueOnce(late.promise);
    const result = frames.plan("这是哪个应用", new AbortController().signal, delta);
    await vi.advanceTimersByTimeAsync(0);
    const [, , signal, emit] = plan.mock.calls[0]!;
    emit("记事", "answer");
    if (action === "pause") frames.setEnabled(false);
    else frames.invalidate();
    expect(signal.aborted).toBe(true);
    emit("记事本", "answer");
    late.finish();
    await expect(result).rejects.toMatchObject({ name: "AbortError" });
    expect(delta.mock.calls).toEqual([["记事", "answer"]]);
    expect(send).not.toHaveBeenCalled();
  });

  it("passes desktop state and crops click previews only from the exact planning frame", async () => {
    const { frames, plan, send } = setup(true);
    const patch = vi.spyOn(tools, "clickPatch").mockReturnValue(Buffer.from("patch"));
    plan.mockResolvedValue({ firstMs: 8, plan: { action: "click", value: [400, 600] } });
    const result = await frames.plan("点击搜索", new AbortController().signal, vi.fn());
    expect(plan).toHaveBeenCalledWith(Buffer.from("A1"), "点击搜索", expect.any(AbortSignal), expect.any(Function), result.state);
    expect(patch).toHaveBeenCalledWith(Buffer.from("A1"), [400, 600]);
    expect(result.preview).toBe("data:image/jpeg;base64,cGF0Y2g=");
    expect(send).toHaveBeenCalledWith(expect.objectContaining({ type: "frame", ms: 8 }));
  });

  it("does not treat a direct launch without first-token timing as visual inference", async () => {
    const { frames, inspect, plan, send } = setup(true);
    plan.mockResolvedValue({ plan: { action: "open" } });
    const result = await frames.plan("打开浏览器", new AbortController().signal);
    expect(result).toEqual({ plan: { action: "open" }, state: { section: "A1" } });
    expect(send).not.toHaveBeenCalled();
    expect(inspect).not.toHaveBeenCalled();
  });

  it("retries failed desktop capture and inference without sending action errors", async () => {
    const { frames, grab, inspect, send } = setup(true);
    grab.mockRejectedValueOnce(Error("desktop unavailable"));
    inspect.mockRejectedValueOnce(Error("busy")).mockResolvedValue({ firstMs: 20, text: "浏览器" });
    frames.start();
    await vi.advanceTimersByTimeAsync(400);
    expect(inspect).toHaveBeenCalledTimes(2);
    expect(send.mock.calls.map(([event]) => event.type).filter(type => type !== "log")).toEqual(["scene", "frame", "scene"]);
    expect(send).toHaveBeenLastCalledWith({ type: "scene", text: "浏览器" });
  });

  it("reports each failed desktop stage once, sanitizes errors and recovers once after inspection", async () => {
    const { frames, grab, inspect, logs } = setup(true);
    const secret = "POST http://localhost/ token=SECRET C:\\private 用户口令 data:image/jpeg;base64,PRIVATE";
    grab.mockRejectedValue(Error(secret));
    frames.start();
    await vi.advanceTimersByTimeAsync(0);
    expect(logs()).toEqual([{ type: "log", level: "error", text: "桌面截屏失败，正在重试。" }]);
    await vi.advanceTimersByTimeAsync(600);
    expect(logs()).toHaveLength(1);
    grab.mockResolvedValue(frame("PRIVATE"));
    inspect.mockRejectedValue(Error(secret));
    await vi.advanceTimersByTimeAsync(600);
    expect(logs()[1]).toEqual({ type: "log", level: "error", text: "桌面视觉识别失败，正在重试。" });
    expect(logs()).toHaveLength(2);
    inspect.mockResolvedValue({ firstMs: 9, text: secret });
    await vi.advanceTimersByTimeAsync(800);
    expect(logs()[2]).toEqual({ type: "log", level: "info", text: "桌面画面读取已恢复。" });
    expect(logs()).toHaveLength(3);
    inspect.mockRejectedValue(Error(secret));
    grab.mockResolvedValue(frame("new"));
    await vi.advanceTimersByTimeAsync(400);
    expect(logs().map(e => e.level)).toEqual(["error", "error", "info", "error"]);
  });

  it("does not claim recovery from a stale inspection, a missing target, or a pause", async () => {
    const { frames, grab, inspect, logs } = setup(true);
    const busy = pendingInference();
    inspect.mockReturnValueOnce(busy.promise);
    frames.start();
    await vi.advanceTimersByTimeAsync(0);
    grab.mockRejectedValueOnce(Error("broken")).mockResolvedValue(null);
    await vi.advanceTimersByTimeAsync(200);
    busy.finish();
    await vi.advanceTimersByTimeAsync(600);
    expect(logs().map(e => e.level)).toEqual(["error"]);
    frames.setEnabled(false);
    await vi.advanceTimersByTimeAsync(400);
    frames.setEnabled(true);
    await vi.advanceTimersByTimeAsync(400);
    expect(logs().map(e => e.level)).toEqual(["error"]);
    grab.mockResolvedValue(frame("A1"));
    await vi.advanceTimersByTimeAsync(400);
    expect(logs().map(e => e.level)).toEqual(["error", "info"]);
  });

  it("preserves the operator-map smoke error channel", async () => {
    const { frames, inspect, send } = setup();
    inspect.mockRejectedValue(Error("算子图读取失败"));
    frames.start();
    await vi.advanceTimersByTimeAsync(600);
    expect(send.mock.calls).toEqual([[{ type: "error", text: "算子图读取失败" }]]);
  });
});
