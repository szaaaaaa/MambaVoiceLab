import { createRequire } from "node:module";
import { setImmediate as flush } from "node:timers/promises";
import { describe, expect, it, vi } from "vitest";

const require = createRequire(import.meta.url);
const { createController } = require("../../apps/computer-use/controller.cjs");
const { desktopActions } = require("../../apps/computer-use/windows.cjs");
const map = require("../../apps/computer-use/map.cjs");
const state = { percent: 100, x: 0, y: 0 };
const zoom = { decision: "execute", action: "zoom", target: "map", value: 1.25 };
const answer = { plan: zoom, state, firstMs: 12 };
const pcm = Buffer.alloc(25600);

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>(done => { resolve = done; });
  return { promise, resolve };
}

function setup() {
  const send = vi.fn();
  const active = vi.fn(() => true);
  const transcribe = vi.fn(async (_pcm: Buffer) => "放大一级");
  const plan = vi.fn(async (_text: string, _signal: AbortSignal, _delta: (s: string) => void) => answer);
  const readState = vi.fn(async () => state);
  const execute = vi.fn(async (_wc: object, _plan: typeof zoom, _signal: AbortSignal, _state: typeof state) =>
    ({ ...state, percent: 125 }));
  const controller = createController({
    wc: {}, frames: { plan }, asr: { transcribe }, send, active,
    actions: { ...map, readState, execute },
  });
  const events = (type: string) => send.mock.calls.map(([event]) => event).filter(event => event.type === type);
  return { controller, send, events, active, transcribe, plan, readState, execute };
}

const target = { hwnd: "42", app: "notepad", lastInput: 100, foreground: true, display: { x: 10, y: 20, width: 1001, height: 801 } };
const click = { decision: "execute", action: "click", target: "current", value: [200, 500] };
const preview = "data:image/jpeg;base64,cGF0Y2g=";
type DesktopResult = {
  state: typeof target;
  plan: typeof click | { decision: "answer"; text: string };
  preview?: string;
};

function desktop(automatic = false) {
  const send = vi.fn(), open = vi.fn();
  const request = vi.fn(async (_request: { op: string }) => ({ ...target }));
  const capture = vi.fn(async () => ({ state: target, jpeg: Buffer.from("recheck") }));
  const patch = vi.fn(() => Buffer.from("patch"));
  const actions = desktopActions(request, open, capture, patch);
  const execute = vi.fn((wc: object, action: object, signal: AbortSignal, expected: object, onDispatch?: (s: string) => void): Promise<{message:string}> =>
    actions.execute(wc, action, signal, expected, onDispatch));
  const plan = vi.fn(async (_text: string, _signal: AbortSignal, _emit: (s: string, kind?: string) => void): Promise<DesktopResult> =>
    ({ state: { ...target }, plan: click, preview }));
  const transcribe = vi.fn(async () => "确认");
  const controller = createController({
    wc: {}, frames: { plan }, asr: { transcribe }, send, active: () => true, actions: { ...actions, execute }, automatic,
  });
  const events = (type: string) => send.mock.calls.map(([event]) => event).filter(event => event.type === type);
  return { controller, events, open, request, patch, plan, execute, transcribe };
}

describe("Desktop voice controller", () => {
  it("uses only the corrected operand and rejects an ambiguous revision", async () => {
    const {controller, request, execute} = desktop(true);
    const calc = {...target, app:"calc", hwnd:"81"};
    request.mockResolvedValue(calc);
    execute.mockResolvedValue({message:"10500"});
    await controller.submit("三百五十乘以二十，不，改成三十。");
    await controller.submit("三百五十乘以二十，不，改成那个。");
    expect(execute.mock.calls.map(call => call[1])).toEqual([
      {decision:"execute", action:"calculate", target:"current", value:"350*30"},
    ]);
  });

  it("opens then closes the foreground calculator on final speech without waiting for a frame", async () => {
    const {controller, request, open, events, transcribe, plan} = desktop(true);
    const calc = {...target, app:"calc", hwnd:"81"};
    open.mockImplementation(() => { request.mockResolvedValue(calc); });
    transcribe.mockResolvedValueOnce("打开计算器。").mockResolvedValueOnce("关闭计算器。");
    controller.audio(pcm, true, 1);
    await vi.waitFor(() => expect(events("record").at(-1).row.status).toBe("sent"));
    controller.audio(pcm, true, 2);
    await flush();
    expect(plan).not.toHaveBeenCalled();
    expect(events("record").at(-1).row).toMatchObject({status:"sent", dispatched:"已发送关闭计算器请求"});
    expect(request.mock.calls.filter(([r]) => r.op === "execute")).toEqual([[
      {op:"execute", expected:calc, plan:{decision:"execute", action:"close", target:"current", value:"calculator"}},
    ]]);
  });

  it("previews a calculator close in manual mode, then revokes it on takeover", async () => {
    const {controller, request, execute, events, plan} = desktop();
    request.mockResolvedValue({...target, app:"calculatorapp"});
    await controller.submit("关闭计算器");
    expect(plan).not.toHaveBeenCalled();
    expect(events("plan")[0].plan.action).toBe("close");
    controller.takeover();
    await controller.confirm(events("plan")[0].id);
    expect(execute).not.toHaveBeenCalled();
  });

  it("directly launches a named app without a readable foreground or a confirmation", async () => {
    const {controller, events, request, open, plan} = desktop(true);
    request.mockResolvedValue({...target, hwnd:"0", app:"", foreground:false});
    open.mockImplementation(() => { request.mockResolvedValue({...target, app:"calc"}); });
    await controller.submit("打开计算器。");
    expect(events("record").at(-1).row.status).toBe("sent");
    expect(open).toHaveBeenCalledExactlyOnceWith("calculator");
    expect(events("plan")).toHaveLength(0);
    expect(plan).not.toHaveBeenCalled();
  });

  it("starts a fresh input check per utterance after focus returns from the bar", async () => {
    const {controller, request, transcribe, execute, events} = desktop(true);
    transcribe.mockResolvedValue("放大");
    execute.mockResolvedValue({message:"已发送"});
    for (const id of [1, 2]) {
      request.mockResolvedValueOnce({...target, lastInput:100*id, foreground:false})
        .mockResolvedValue({...target, lastInput:100*id+1, foreground:true});
      controller.startSpeech(id);
      await flush();
      controller.audio(pcm, true, id);
      await flush();
    }
    expect(execute).toHaveBeenCalledTimes(2);
    expect(execute.mock.calls[1]![3]).toMatchObject({lastInput:201, foreground:true});
    expect(events("error")).toHaveLength(0);
    expect(events("plan")).toHaveLength(0);
  });

  it("never rebinds a spoken command to another window before the final audio", async () => {
    const {controller, request, transcribe, execute, events} = desktop(true);
    request.mockResolvedValueOnce(target).mockResolvedValue({...target,hwnd:"93"});
    transcribe.mockResolvedValue("放大");
    controller.startSpeech(1);
    controller.audio(pcm, true, 1);
    await flush();
    expect(execute).not.toHaveBeenCalled();
    expect(events("record").at(-1).row).toMatchObject({status:"cancelled",detail:expect.stringContaining("窗口")});
  });

  it("skips empty live speech and fillers without errors or vision, preserving the next command", async () => {
    const {controller, transcribe, events, execute, plan} = desktop(true);
    for (const [id,text] of ["", "。", "啊！"].entries()) {
      transcribe.mockResolvedValueOnce(text);
      controller.audio(pcm, true, id+1);
      await flush();
      expect(events("record").at(-1).row.status).toBe("skipped");
      expect(events("clear").at(-1)).toMatchObject({busy:false, text:""});
    }
    expect(events("error")).toHaveLength(0);
    expect(events("reset")).toHaveLength(0);
    expect(plan).not.toHaveBeenCalled();
    expect(execute).not.toHaveBeenCalled();
    transcribe.mockResolvedValueOnce("放大");
    controller.audio(pcm, true, 4);
    await flush();
    expect(execute).toHaveBeenCalledOnce();
    transcribe.mockResolvedValueOnce("");
    controller.audio(pcm, true, 5, true);
    await flush();
    expect(events("error")).toHaveLength(1);
  });

  it("sends a known voice action once after final ASR, never on partial or late confirmation", async () => {
    const { controller, events, execute, transcribe, plan } = desktop(true);
    transcribe.mockResolvedValue("向下滚动。");
    execute.mockResolvedValue({ message: "已滚动" });
    controller.startSpeech(1);
    controller.audio(pcm, false, 1);
    await flush();
    expect(events("partial")[0].text).toBe("向下滚动。");
    expect(execute).not.toHaveBeenCalled();
    controller.audio(pcm, true, 1);
    await flush();
    await controller.submit("确认");
    expect(execute).toHaveBeenCalledOnce();
    expect(execute.mock.calls[0]![1]).toMatchObject({action:"scroll",value:1});
    expect(events("plan")).toHaveLength(0);
    expect(plan).not.toHaveBeenCalled();
  });

  it("runs a typed launch directly without a second submission", async () => {
    const { controller, events, execute } = desktop(true);
    execute.mockResolvedValue({message:"已启动"});
    await controller.submit("打开记事本");
    expect(execute).toHaveBeenCalledOnce();
    expect(events("plan")).toHaveLength(0);
  });

  it("executes a validated visual click once and rechecks the original patch without a prompt", async () => {
    const { controller, events, execute, patch } = desktop(true);
    await controller.submit("点击编辑区");
    expect(events("plan")).toHaveLength(0);
    expect(patch).toHaveBeenCalledOnce();
    expect(execute).toHaveBeenCalledOnce();
    expect(events("record").at(-1).row.status).toBe("sent");
    expect(events("record").some(e=>e.row.status === "pending")).toBe(false);
  });

  it("does not send a model action after the user takes over during planning", async () => {
    const {controller, request, events, plan, execute} = desktop(true);
    plan.mockImplementationOnce(async () => {
      request.mockResolvedValue({...target, lastInput:200});
      return {state:target, plan:click, preview};
    });
    await controller.submit("点击编辑区");
    expect(execute).not.toHaveBeenCalled();
    expect(events("record").at(-1).row.status).toBe("cancelled");
    expect(events("plan")).toHaveLength(0);
  });

  it("cancels on same-window input during voice transcription", async () => {
    const { controller, events, execute, request, transcribe } = desktop(true);
    const onset = { ...target, lastInput: 100, foreground: true };
    request.mockResolvedValueOnce(onset).mockResolvedValueOnce(onset).mockResolvedValue({ ...onset, lastInput: 101 });
    transcribe.mockResolvedValue("向上滚动");
    controller.startSpeech(1);
    controller.audio(pcm, true, 1);
    await flush();
    expect(events("record").at(-1).row.status).toBe("cancelled");
    expect(execute).not.toHaveBeenCalled();
    expect(events("plan")).toHaveLength(0);
  });

  it("passes the visible crop through spoken confirmation and rechecks it before one click", async () => {
    const { controller, events, execute, request, patch } = desktop();
    await controller.submit("点击编辑区");
    const proposal = events("plan")[0];
    expect(proposal).toMatchObject({ preview, plan: click, text: expect.stringContaining("指定位置") });
    expect(execute).not.toHaveBeenCalled();
    controller.audio(pcm, true, 1);
    await flush();
    await controller.confirm(proposal.id);
    expect(execute).toHaveBeenCalledOnce();
    expect(execute.mock.calls[0]![3]).toMatchObject({ ...target, preview });
    expect(patch).toHaveBeenCalledWith(Buffer.from("recheck"), click.value);
    expect(request).toHaveBeenLastCalledWith(expect.objectContaining({
      op: "execute", plan: { ...click, value: [210, 420] },
    }));
    expect(events("result")[0].text).toContain("单击");
    expect(controller.executing).toBe(false);
  });

  it("rejects a changed crop after preview without dispatching a Windows action", async () => {
    const { controller, events, patch, request } = desktop();
    await controller.submit("点击编辑区");
    patch.mockReturnValue(Buffer.from("different"));
    await controller.confirm(events("plan")[0].id);
    expect(events("error")[0].text).toContain("点击区域已变化");
    expect(request.mock.calls.every(([req]) => req.op === "state")).toBe(true);
    expect(controller.executing).toBe(false);
  });

  it("previews direct launches without vision and keeps listening after a spoken cancellation", async () => {
    const { controller, events, plan, transcribe, open, execute } = desktop();
    await controller.submit("打开下载文件夹");
    expect(events("plan")[0].plan).toMatchObject({ action: "open", target: "downloads" });
    transcribe.mockResolvedValueOnce("取消。").mockResolvedValueOnce("打开记事本");
    controller.audio(pcm, true, 1);
    await flush();
    await controller.confirm(events("plan")[0].id);
    expect(events("takeover")).toHaveLength(1);
    expect(events("reset")).toHaveLength(0);
    controller.audio(pcm, true, 2);
    await flush();
    expect(events("plan")[1].plan).toMatchObject({ action: "open", target: "notepad" });
    expect(plan).not.toHaveBeenCalled();
    expect(execute).not.toHaveBeenCalled();
    expect(open).not.toHaveBeenCalled();
  });

  it("streams a screen answer without treating command-like text as an instruction", async () => {
    const { controller, events, plan, execute } = desktop();
    plan.mockImplementationOnce(async (_, _signal, emit) => {
      emit("回答");
      emit("打开", "answer");
      emit("打开浏览器", "answer");
      return { state: target, plan: { decision: "answer", text: "打开浏览器" } };
    });
    await controller.submit("窗口里写了什么？");
    expect(events("delta")).toEqual([{ type: "delta", text: "回答" }]);
    expect(events("answer").map(event => event.text)).toEqual(["打开", "打开浏览器"]);
    expect(events("result")).toEqual([{ type: "result", decision: "answer", text: "打开浏览器" }]);
    await controller.submit("确认");
    expect(events("plan")).toHaveLength(0);
    expect(execute).not.toHaveBeenCalled();
  });

  it("drops late screen answers and plans after takeover and ignores redundant notifications", async () => {
    const { controller, events, plan } = desktop();
    const late = deferred<DesktopResult>();
    plan.mockReturnValueOnce(late.promise);
    controller.takeover();
    const pending = controller.submit("读取桌面");
    const [, signal, emit] = plan.mock.calls[0]!;
    controller.takeover("目标已切换");
    controller.takeover();
    expect(signal.aborted).toBe(true);
    emit("旧窗口内容", "answer");
    emit("点击");
    late.resolve({ state: target, plan: click, preview });
    await pending;
    expect(events("takeover")).toEqual([{ type: "takeover", text: "目标已切换" }]);
    for (const type of ["answer", "delta", "plan", "result", "error"]) expect(events(type)).toEqual([]);
  });

  it("does not let a delayed spoken confirmation approve a newer proposal", async () => {
    const { controller, events, execute, transcribe } = desktop();
    const late = deferred<string>();
    transcribe.mockReturnValueOnce(late.promise);
    await controller.submit("打开记事本");
    controller.audio(pcm, true, 1);
    controller.takeover();
    await controller.submit("点击编辑区");
    late.resolve("确认");
    await flush();
    expect(execute).not.toHaveBeenCalled();
    await controller.confirm(events("plan")[1].id);
    expect(execute).toHaveBeenCalledOnce();
  });

  it("aborts an executing desktop action on takeover and suppresses a late success", async () => {
    const { controller, events, execute } = desktop();
    const late = deferred<{ message: string }>();
    execute.mockReturnValueOnce(late.promise);
    await controller.submit("点击编辑区");
    const pending = controller.confirm(events("plan")[0].id);
    expect(controller.executing).toBe(true);
    controller.takeover();
    expect(execute.mock.calls[0]![2].aborted).toBe(true);
    expect(controller.executing).toBe(false);
    late.resolve({ message: "已执行" });
    await pending;
    expect(events("result")).toHaveLength(0);
  });
});

describe("Command history", () => {
  it("times an automatic voice command from final PCM and logs attempted and dispatched actions separately", async () => {
    const { controller, events, transcribe, execute } = desktop(true);
    let now = 100;
    const clock = vi.spyOn(performance, "now").mockImplementation(() => now);
    try {
      transcribe.mockImplementation(async () => { now += 15; return "向下滚动。"; });
      execute.mockImplementation(async (_, __, ___, ____, sent) => {
        now += 3;
        sent?.("已发送第一次滚动");
        now += 5;
        return { message: "已滚动" };
      });
      controller.audio(pcm, false, 1);
      await flush();
      expect(events("record")).toHaveLength(0);
      now = 1200;
      controller.audio(pcm, true, 1);
      await flush();
      const rows = events("record").map(e => e.row);
      expect(rows.map(r => r.status)).toEqual(["recognizing", "planning", "executing", "executing", "sent"]);
      expect(rows[0]).toMatchObject({ source: "voice", at: expect.any(Number), text: "" });
      expect(rows[1].action).toBeUndefined();
      expect(rows[2].action).toContain("滚动");
      expect(rows[2].dispatched).toBeUndefined();
      expect(rows[3].dispatched).toBe("已发送第一次滚动");
      expect(rows[4]).toMatchObject({ id: rows[0].id, at: rows[0].at, text: "向下滚动。", detail: "已滚动",
        asrMs: 15, planMs: 0, latencyMs: 15, executeMs: 8, totalMs: 23, dispatched: "已发送第一次滚动" });
      expect(rows[4].firstMs).toBeUndefined();
      expect(new Set(rows.map(r => r.id)).size).toBe(1);
    } finally { clock.mockRestore(); }
  });

  it("keeps the original history row across typed confirmation and accounts for the wait", async () => {
    const { controller, events, plan } = setup();
    let now = 0;
    const clock = vi.spyOn(performance, "now").mockImplementation(() => now);
    try {
      plan.mockImplementationOnce(async () => { now += 30; return answer; });
      await controller.submit("放大一级");
      const pending = events("record").at(-1)?.row;
      expect(pending).toMatchObject({ status: "pending", planMs: 30, firstMs: 12, proposed: expect.stringContaining("放大") });
      expect(pending.action).toBeUndefined();
      now = 230;
      await controller.submit("确认执行");
      const rows = events("record").map(e => e.row);
      expect(rows.at(-1)).toMatchObject({ id: pending.id, source: "text", text: "放大一级", status: "sent",
        planMs: 30, firstMs: 12, waitMs: 200, latencyMs: 230, totalMs: 230 });
      expect(rows.map(r => r.status)).not.toContain("cancelled");
    } finally { clock.mockRestore(); }
  });

  it("runs an explicitly imported command once without a stale approval or stored frame", async () => {
    const { controller, transcribe, events, execute } = desktop(true);
    transcribe.mockResolvedValueOnce("点击编辑区").mockResolvedValueOnce("确认");
    controller.audio(pcm, true, 1, true);
    await flush();
    const rows = events("record").map(e => e.row);
    expect(rows.at(-1)).toMatchObject({ source:"wav", status:"sent", text:"点击编辑区" });
    expect(rows.some(r => r.status === "pending")).toBe(false);
    expect(JSON.stringify(rows)).not.toMatch(/data:image|"(?:state|title|preview|plan|hwnd|display)":/);
    controller.audio(pcm, true, 2);
    await flush();
    expect(execute).toHaveBeenCalledOnce();
  });

  it("finishes replaced, edited and stopped requests once, discarding late callbacks", async () => {
    const { controller, plan, events, execute } = desktop();
    const delayed = deferred<DesktopResult>();
    plan.mockReturnValueOnce(delayed.promise);
    const first = controller.submit("查看窗口");
    await controller.submit("打开记事本");
    controller.cancel();
    await controller.submit("打开浏览器");
    const late = deferred<{ message: string }>();
    execute.mockReturnValueOnce(late.promise);
    const pending = controller.confirm(events("plan").at(-1).id);
    controller.stop();
    execute.mock.calls[0]![4]?.("迟到的发送");
    late.resolve({ message: "迟到的回执" });
    delayed.resolve({ state: target, plan: click, preview });
    await Promise.all([first, pending]);
    const rows = events("record").map(e => e.row);
    const cancelled = rows.filter(r => r.status === "cancelled");
    expect(cancelled.map(r => r.text)).toEqual(["查看窗口", "打开记事本", "打开浏览器"]);
    expect(new Set(cancelled.map(r => r.id)).size).toBe(3);
    expect(JSON.stringify(rows)).not.toContain("迟到");
    expect(cancelled[2].executeMs).toBeGreaterThanOrEqual(0);
  });

  it("closes failures, answers and confirmations with no candidate without fabricating an action", async () => {
    const { controller, transcribe, events, plan } = desktop();
    transcribe.mockRejectedValueOnce(Error("识别失败"));
    controller.audio(pcm, true, 1);
    await flush();
    expect(events("record").at(-1)?.row).toMatchObject({ status: "failed", detail: "识别失败", source: "voice" });
    plan.mockResolvedValueOnce({ state: target, plan: { decision: "answer", text: "这是记事本" } });
    await controller.submit("这是什么");
    expect(events("record").at(-1)?.row).toMatchObject({ status: "answered", detail: "这是记事本" });
    await controller.submit("确认");
    expect(events("record").at(-1)?.row.status).toBe("skipped");
    expect(events("clear").at(-1).busy).toBe(false);
    expect(events("record").every(e => !e.row.action && !e.row.dispatched)).toBe(true);
  });
});

describe("Computer Use controller", () => {
  it("ignores late tokens and plans from a superseded command, then commits the replacement once", async () => {
    const { controller, plan, events, execute } = setup();
    const old = deferred<typeof answer>();
    plan.mockReturnValueOnce(old.promise);
    const pending = controller.submit("缩小一级");
    const [, signal, delta] = plan.mock.calls[0]!;
    delta("缩");
    await controller.submit("改成放大一级");
    expect(signal.aborted).toBe(true);
    delta("缩小");
    old.resolve({ ...answer, plan: { ...zoom, value: 0.8 } });
    await pending;
    expect(events("delta")).toEqual([{ type: "delta", text: "缩" }]);
    expect(events("plan")).toEqual([expect.objectContaining({ plan: zoom, firstMs: 12 })]);
    const { id } = events("plan")[0];
    await controller.confirm(id + 1);
    expect(execute).not.toHaveBeenCalled();
    await controller.confirm(id);
    await controller.confirm(id);
    expect(execute).toHaveBeenCalledOnce();
    expect(execute).toHaveBeenCalledWith({}, zoom, expect.any(AbortSignal), state);
    expect(events("result")).toHaveLength(1);
  });

  it("discards a canceled proposal even if its final state check completes later", async () => {
    const { controller, readState, events, send } = setup();
    const delayed = deferred<typeof state>();
    readState.mockReturnValueOnce(delayed.promise);
    const pending = controller.submit("放大一级");
    await flush();
    expect(readState).toHaveBeenCalledOnce();
    controller.stop();
    delayed.resolve(state);
    await pending;
    expect(events("plan")).toHaveLength(0);
    expect(send).toHaveBeenLastCalledWith(expect.objectContaining({ type: "reset" }));
  });

  it("rejects a changed viewport and never executes while the user controls the page", async () => {
    const { controller, readState, events, active, execute } = setup();
    readState.mockResolvedValueOnce({ ...state, y: 20 });
    await controller.submit("放大一级");
    expect(events("error")).toHaveLength(1);
    expect(events("plan")).toHaveLength(0);
    await controller.submit("放大一级");
    active.mockReturnValue(false);
    await controller.confirm(events("plan")[0].id);
    await controller.submit("确认");
    controller.audio(pcm, true, 1);
    expect(execute).not.toHaveBeenCalled();
  });

  it("interrupts motion on speech onset and suppresses the late execution result", async () => {
    const { controller, events, execute } = setup();
    const delayed = deferred<typeof state>();
    execute.mockReturnValueOnce(delayed.promise);
    await controller.submit("放大一级");
    const pending = controller.confirm(events("plan")[0].id);
    controller.startSpeech(1);
    expect(execute.mock.calls[0]![2].aborted).toBe(true);
    delayed.resolve({ ...state, percent: 125 });
    await pending;
    expect(events("result")).toHaveLength(0);
  });

  it("accepts a spoken confirmation only on the final transcript of a fresh turn", async () => {
    const { controller, transcribe, events, execute } = setup();
    await controller.submit("放大一级");
    transcribe.mockResolvedValue("确认执行。");
    controller.startSpeech(1);
    controller.audio(pcm, false, 1);
    await flush();
    expect(events("partial")).toHaveLength(1);
    expect(execute).not.toHaveBeenCalled();
    controller.audio(pcm, true, 1);
    controller.audio(pcm, true, 1);
    await flush();
    expect(transcribe).toHaveBeenCalledTimes(2);
    expect(execute).toHaveBeenCalledOnce();
  });

  it("revokes a pending confirmation after a partial stop, then honors a spoken cancel", async () => {
    const { controller, transcribe, execute, events } = setup();
    await controller.submit("放大一级");
    transcribe.mockResolvedValueOnce("请，停止！").mockResolvedValueOnce("确认").mockResolvedValueOnce("取消。");
    controller.audio(pcm, false, 1);
    await flush();
    controller.audio(pcm, true, 1);
    await flush();
    expect(execute).not.toHaveBeenCalled();
    await controller.submit("放大一级");
    controller.audio(pcm, true, 2);
    await flush();
    expect(events("reset")).toHaveLength(1);
    await controller.confirm(events("plan")[1].id);
    expect(execute).not.toHaveBeenCalled();
  });

  it("keeps only the newest queued prefix while recognition is busy and preserves the final audio", async () => {
    const { controller, transcribe, events, plan } = setup();
    const busy = deferred<string>();
    transcribe.mockReturnValueOnce(busy.promise);
    controller.audio(pcm, false, 1);
    controller.audio(Buffer.alloc(51200), false, 1);
    controller.audio(Buffer.alloc(76800), false, 1);
    const final = Buffer.alloc(96000);
    controller.audio(final, true, 1);
    expect(transcribe).toHaveBeenCalledOnce();
    busy.resolve("放大");
    await flush();
    expect(transcribe).toHaveBeenCalledTimes(2);
    expect(transcribe.mock.calls[1]![0]).toBe(final);
    expect(events("asr").map(e => [e.final, e.duration_s])).toEqual([[false, 0.8], [true, 3]]);
    expect(plan).toHaveBeenCalledOnce();
  });

  it("discards late ASR and duplicate audio after stop without blocking the next utterance", async () => {
    const { controller, transcribe, events, plan } = setup();
    const busy = deferred<string>();
    transcribe.mockReturnValueOnce(busy.promise);
    controller.audio(pcm, true, 1);
    controller.stop();
    controller.audio(pcm, true, 1);
    controller.audio(pcm, true, 2);
    busy.resolve("确认");
    await flush();
    expect(transcribe).toHaveBeenCalledTimes(2);
    expect(events("transcript")).toEqual([{ type: "transcript", text: "放大一级" }]);
    expect(plan).toHaveBeenCalledOnce();
  });
});
