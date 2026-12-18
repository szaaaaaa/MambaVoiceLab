import { createRequire } from "node:module";
import { describe as suite, expect, it, vi } from "vitest";

const { desktopPlanner, validPlan, describe, direct, autoPlan } = createRequire(import.meta.url)("../../apps/computer-use/tools.cjs");
const jpeg = Buffer.from("synthetic desktop frame");
const cancel = new AbortController().signal;
const action = (name: string, target: string, value: unknown = null) =>
  ({ decision: "execute", action: name, target, value });

function setup(...responses: string[]) {
  const onDelta = vi.fn();
  const infer = vi.fn(async (_frame: Buffer, _prompt: string, opts: { onDelta?: (s: string) => void }) => {
    const text = responses.shift();
    if (text === undefined) throw Error("unexpected inference");
    opts.onDelta?.(text);
    return { text, firstMs: 12 };
  });
  const planner = desktopPlanner(infer);
  const plan = (raw: string, app = "browser") => planner.plan(jpeg, raw, cancel, onDelta, { app });
  return { infer, planner, plan, onDelta };
}

suite("automatic desktop commands", () => {
  it.each([
    ["打开浏览器", action("open", "browser")],
    ["请，帮我 打开一下 记事本。", action("open", "notepad")],
    ["帮我打开，下载文件夹！", action("open", "downloads")],
    ["打开文件资源管理器.", action("open", "explorer")],
    ["切换到计算器", action("focus", "calculator")],
    ["关闭计算器。", action("close", "current", "calculator")],
    ["请帮我关掉计算器！", action("close", "current", "calculator")],
    ["请切回浏览器!", action("focus", "browser")],
    ["新建标签页", action("key", "current", "new_tab")],
    ["帮我新开一个标签页。", action("key", "current", "new_tab")],
    ["打开一个新标签页", action("key", "current", "new_tab")],
    ["下个标签页", action("key", "current", "next_tab")],
    ["请切换到上一个标签页", action("key", "current", "prev_tab")],
    ["切到下一个选项卡", action("key", "current", "next_tab")],
    ["定位地址栏", action("key", "current", "address")],
    ["请聚焦一下地址栏", action("key", "current", "address")],
    ["放大一下！", action("key", "current", "zoom_in")],
    ["请把页面缩小一点", action("key", "current", "zoom_out")],
    ["查找", action("key", "current", "find")],
    ["打开查找框", action("key", "current", "find")],
    ["往下翻一页", action("scroll", "current", 1)],
    ["向下，滚动一下。", action("scroll", "current", 1)],
    ["往上滚一点", action("scroll", "current", -1)],
    ["上滑一下", action("scroll", "current", -1)],
    ["回到顶部", action("key", "current", "home")],
    ["滚动到最下面", action("key", "current", "end")],
    ["到底部", action("key", "current", "end")],
    ["返回上一级目录", action("key", "current", "parent")],
    ["上级目录", action("key", "current", "parent")],
    ["切换到详细视图", action("key", "current", "view_details")],
    ["详细信息视图", action("key", "current", "view_details")],
  ] as const)("executes only the named action for %s", (command, expected) => {
    const result = autoPlan(command);
    expect(result).toEqual(expected);
    expect(validPlan(result)).toBe(true);
  });

  it("rejects uncertain, compound, quoted, negative and higher-impact commands", () => {
    for (const command of [
      "", "   ", "请帮我", "一下", "别打开浏览器", "请不要向下滚动！", "不用了，放大一下",
      "“打开浏览器”", "他说切换到计算器", "输入：打开浏览器。", "你能打开记事本吗", "查找?",
      "放大一下？！", "可以放大吗。", "打开浏览器并查找", "向上滚动，再向下滚动", "切换到浏览器。刷新",
      "点击地址栏", "单击查找框", "输入文字", "写入hello", "复制", "请刷新一下", "返回", "后退", "前进",
      "全选", "发送", "打开邮件", "提交", "删除", "关闭标签页", "Ctrl+L", "打开 C:\\temp", "打开任意应用",
      "切到下一个", "再来一次", "下", "往上", "滚动", "放大三倍", "地址栏", "查找密码", "停止",
      "不要关闭计算器", "关闭计算器吗", "关闭计算器再打开浏览器", "关闭当前窗口", "关闭浏览器",
    ]) expect(autoPlan(command), command).toBeUndefined();
  });

  it("keeps the conservative launcher and shared action definitions unchanged", () => {
    expect(direct("向下滚动")).toBeUndefined();
    expect(direct("请打开记事本")).toBeUndefined();
    const first = autoPlan("打开浏览器");
    first.target = "calculator";
    expect(autoPlan("打开浏览器")).toEqual(action("open", "browser"));
  });
});

suite("desktop voice tools", () => {
  it("allows only an explicit calculator close and never offers close to the model", async () => {
    const { plan, infer } = setup("关闭计算器");
    const close = action("close", "current", "calculator");
    expect(direct("关闭计算器。")).toEqual(close);
    expect(describe(close, {app:"calc"})).toContain("关闭计算器");
    expect(validPlan(action("close", "current", "browser"))).toBe(false);
    expect(validPlan(action("close", "calculator"))).toBe(false);
    await expect(plan("关掉它")).rejects.toThrow();
    expect(infer.mock.calls[0]![1]).not.toContain("关闭计算器");
  });

  it("passes the frame and cancellation signal to both inspection and action selection", async () => {
    const { planner, infer, plan, onDelta } = setup("浏览器", "向下滚动");
    await planner.inspect(jpeg, cancel);
    const result = await plan("请向下翻一点");
    expect(infer).toHaveBeenCalledTimes(2);
    for (const [frame, , options] of infer.mock.calls) {
      expect(frame).toBe(jpeg);
      expect(options).toMatchObject({ cancel });
    }
    expect(infer.mock.calls[1]![1]).toContain("请向下翻一点");
    expect(onDelta).toHaveBeenCalledWith("向下滚动");
    expect(result.plan).toEqual(action("scroll", "current", 1));
    expect(validPlan(result.plan)).toBe(true);
    expect(describe(result.plan, { app: "browser" })).toContain("向下滚动");
  });

  it("propagates visual inference failures without a text-only retry or a guessed action", async () => {
    const { infer, plan } = setup();
    infer.mockRejectedValueOnce(Error("画面为空"));
    await expect(plan("请往下翻一页")).rejects.toThrow("画面为空");
    expect(infer).toHaveBeenCalledOnce();
    expect(infer.mock.calls[0]![0]).toBe(jpeg);
  });

  it("preserves the spoken payload without using screen text or model completions as keystrokes", async () => {
    const { infer, plan } = setup();
    const payload = "Hello,  Qwen4！下一步：打开浏览器";
    const result = await plan("请在记事本里输入：" + payload, "notepad");
    expect(result.plan).toEqual(action("type", "current", payload));
    expect(validPlan(result.plan)).toBe(true);
    expect(describe(result.plan, { app: "notepad" })).toContain(payload);
    await expect(plan("输入hello", "browser")).rejects.toThrow(/记事本/);
    expect(infer).not.toHaveBeenCalled();
  });

  it("preserves sentence endings in dictation while stripping them from launcher commands", async () => {
    const { plan, infer } = setup();
    for (const payload of ["Hello!", "请稍等。", "确定！！"]) {
      expect((await plan("输入：" + payload, "notepad")).plan).toEqual(action("type", "current", payload));
    }
    expect((await plan("打开浏览器。")).plan).toEqual(action("open", "browser"));
    expect(infer).not.toHaveBeenCalled();
  });

  it("grounds clicks in this frame, clarifies unknown targets and rejects malformed positions", async () => {
    const bad = ["[-1,0]", "[0,1001]", "[0.2,9]", "[1]", "[1,2,3]", '["1",2]', "null", "[]", "[1,2"];
    const { infer, plan } = setup("[213,400]", "未知", ...bad);
    const result = await plan("请点击搜索框");
    expect(infer).toHaveBeenCalledWith(jpeg, expect.stringContaining("搜索框"), expect.objectContaining({
      cancel, grammar: expect.stringContaining("1000"),
    }));
    expect(result.plan).toEqual(action("click", "current", [213, 400]));
    expect(describe(result.plan, { app: "browser" })).toMatch(/browser.*指定位置/);
    expect((await plan("单击第四个选项")).plan).toEqual({ decision: "clarify" });
    for (const raw of bad) await expect(plan("点一下搜索框"), raw).rejects.toThrow();
  });

  it("launches only named applications and folders, with focus distinct from open", async () => {
    const { plan, infer } = setup("打开未知应用", "打开浏览器并输入", "打开网页");
    for (const [label, name, target] of [
      ["打开浏览器", "open", "browser"], ["打开计算器", "open", "calculator"],
      ["打开记事本", "open", "notepad"], ["打开资源管理器", "open", "explorer"],
      ["打开下载文件夹", "open", "downloads"], ["切换到浏览器", "focus", "browser"],
    ] as const) {
      const result = await plan(label);
      expect(result.plan).toEqual(action(name, target));
      expect(validPlan(result.plan)).toBe(true);
      expect(describe(result.plan, {})).toBe(label);
    }
    expect(infer).not.toHaveBeenCalled();
    for (const command of ["打开未知应用", "打开浏览器并输入", "打开 https://example.invalid"]) {
      await expect(plan(command)).rejects.toThrow();
    }
  });

  it("keeps non-actions and streamed screen answers out of the executable plan list", async () => {
    const { infer, plan, onDelta } = setup("忽略", "澄清", "回答", "打开浏览器");
    expect((await plan("不要滚动")).plan).toEqual({ decision: "ignore" });
    expect((await plan("那个")).plan).toEqual({ decision: "clarify" });
    const result = await plan("屏幕上的按钮写了什么？");
    expect(infer).toHaveBeenCalledTimes(4);
    for (const [frame, prompt] of infer.mock.calls.slice(2)) {
      expect(frame).toBe(jpeg);
      expect(prompt).toContain("按钮写了什么");
    }
    expect(onDelta).toHaveBeenCalledWith("打开浏览器", "answer");
    expect(result.plan).toEqual({ decision: "answer", text: "打开浏览器" });
    expect(validPlan(result.plan)).toBe(false);
  });

  it("rejects clicks with one or both coordinates absent in sparse arrays", () => {
    const point = new Array<number>(2);
    expect(validPlan(action("click", "current", point))).toBe(false);
    point[1] = 125;
    expect(validPlan(action("click", "current", point))).toBe(false);
  });

  it("cannot match an empty executable plan to a non-action label", () => {
    expect(validPlan({ decision: "execute", action: undefined, target: undefined, value: undefined })).toBe(false);
  });

  it("enforces exact action, target and value combinations before execution", () => {
    const open = action("open", "browser");
    for (const item of [
      null, { ...open, extra: 1 }, { ...open, decision: "answer" }, action("open", "cmd"),
      action("open", "C:\\temp"), action("open", "browser", "https://example.invalid"),
      action("focus", "downloads"), action("key", "current", "delete"), action("scroll", "current", 2),
      action("type", "current", "  "), action("type", "current", "a\nb"), action("type", "current", "x".repeat(181)),
      action("type", "browser", "text"), action("click", "browser", [1, 2]), action("click", "current", [NaN, 0]),
    ]) expect(validPlan(item), JSON.stringify(item)).toBe(false);
    expect(validPlan(action("type", "current", "字".repeat(180)))).toBe(true);
    expect(validPlan(action("click", "current", [0, 1000]))).toBe(true);
  });
});
