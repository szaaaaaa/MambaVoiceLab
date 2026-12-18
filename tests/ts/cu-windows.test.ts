import { createRequire } from "node:module";
import { setImmediate as flush } from "node:timers/promises";
import { describe, expect, it, vi } from "vitest";

const { desktopActions } = createRequire(import.meta.url)("../../apps/computer-use/windows.cjs");
const current = {
  hwnd: "42", pid: 17, app: "msedge", title: "Example", left: -1700, top: 10, right: -100, bottom: 900,
  foreground: true, desktop: false, lastInput: 30,
};
const display = { id: 3, x: -1920, y: 0, width: 1920, height: 1080 };
const jpeg = Buffer.from("mock screenshot");
const crop = Buffer.from("mock click preview");
const proposal = { ...current, lastInput: 10, foreground: false, display, preview: "data:image/jpeg;base64," + crop.toString("base64") };
const click = { decision: "execute", action: "click", target: "current", value: [500, 500] };
const scroll = { ...click, action: "scroll", value: 1 };
const launch = { ...click, action: "open", target: "notepad", value: null };

function setup() {
  const request = vi.fn(async (_data: { op: string, expected?: typeof current }) => current);
  const open = vi.fn(async (_target: string) => {});
  const capture = vi.fn(async (state: typeof current) => ({ jpeg, state: { ...state, display } }));
  const patch = vi.fn(() => crop);
  const actions = desktopActions(request, open, capture, patch);
  const cancel = new AbortController();
  const onDispatch = vi.fn();
  const execute = (plan: object, state: object = proposal) => actions.execute(null, plan, cancel.signal, state, onDispatch);
  return { actions, request, open, capture, patch, cancel, execute, onDispatch };
}

describe("Windows desktop actions", () => {
  it("never closes the wrong window or logs a refused close as sent", async () => {
    const { execute, request, onDispatch } = setup();
    const close = { ...click, action:"close", value:"calculator" };
    await expect(execute(close, current)).rejects.toThrow(/计算器/);
    expect(request.mock.calls.every(([data]) => data.op === "state")).toBe(true);
    const calc = {...current, app:"calculatorapp"};
    request.mockResolvedValueOnce(calc).mockRejectedValueOnce(Error("拒绝关闭"));
    await expect(execute(close, calc)).rejects.toThrow(/拒绝关闭/);
    expect(onDispatch).not.toHaveBeenCalled();
  });

  it("revalidates automatic actions against the original user input, even on the same window", async () => {
    const { execute, request, open } = setup();
    for (const change of [{ lastInput: 32 }, { foreground: false }]) {
      request.mockResolvedValueOnce({ ...current, ...change });
      await expect(execute(launch, { ...current, automatic: true })).rejects.toThrow(/手动操作/);
    }
    const blocked = { ...current, hwnd: "0", foreground: false };
    request.mockResolvedValueOnce(blocked);
    await expect(execute(scroll, { ...blocked, automatic: true })).rejects.toThrow(/普通应用/);
    expect(open).not.toHaveBeenCalled();
  });

  it("hands focus back after confirmation and rejects user input or a different window", async () => {
    const { request, capture, patch, open, cancel } = setup();
    const blur = vi.fn();
    const actions = desktopActions(request, open, capture, patch, blur);
    const start = { ...current, foreground: false };
    for (const change of [{ hwnd: "43" }, { lastInput: 40 }]) {
      request.mockResolvedValueOnce(start).mockResolvedValueOnce({ ...current, ...change });
      await expect(actions.execute(null, click, cancel.signal, proposal)).rejects.toThrow(/交还焦点/);
    }
    expect(capture).not.toHaveBeenCalled();
    request.mockResolvedValueOnce(start).mockResolvedValueOnce(current);
    await actions.execute(null, click, cancel.signal, proposal);
    expect(blur).toHaveBeenCalledTimes(3);
    expect(request.mock.calls.at(-1)?.[0].expected).toStrictEqual(current);
  });

  it("captures a verified desktop but excludes blocked windows and frames taken during a switch", async () => {
    const { actions, request, capture } = setup();
    const hidden = { ...current, hwnd: "0", foreground: false };
    request.mockResolvedValueOnce(hidden);
    await expect(actions.grab()).resolves.toBeNull();
    expect(capture).not.toHaveBeenCalled();
    const desktop = { ...hidden, desktop: true };
    request.mockResolvedValueOnce(desktop).mockResolvedValueOnce(desktop);
    expect((await actions.grab()).state.desktop).toBe(true);
    expect(capture).toHaveBeenCalledWith(desktop);
    request.mockResolvedValueOnce(current).mockResolvedValueOnce({ ...current, hwnd: "99" });
    await expect(actions.grab()).resolves.toBeNull();
  });

  it("rejects a changed window, process, location or desktop before any action", async () => {
    const { request, execute, capture, open } = setup();
    for (const change of [{ hwnd: "7" }, { pid: 5 }, { app: "notepad" }, { title: "other" }, { top: 3 }, { desktop: true }]) {
      await expect(execute(click, { ...proposal, ...change })).rejects.toThrow(/目标已变化/);
    }
    await expect(execute(launch, { ...proposal, hwnd: "8" })).rejects.toThrow(/目标已变化/);
    expect(request.mock.calls.every(([data]) => data.op === "state")).toBe(true);
    expect(capture).not.toHaveBeenCalled();
    expect(open).not.toHaveBeenCalled();
  });

  it("rechecks the crop and sends absolute pixels with only the latest raw Windows state", async () => {
    const { execute, request, capture, patch, onDispatch } = setup();
    await execute(click);
    expect(capture).toHaveBeenCalledWith(current);
    expect(patch).toHaveBeenCalledWith(jpeg, [500, 500]);
    expect(request.mock.calls).toStrictEqual([
      [{ op: "state" }],
      [{ op: "execute", expected: current, plan: { ...click, value: [-960, 540] } }],
    ]);
    expect(click.value).toEqual([500, 500]);
    expect(onDispatch).toHaveBeenCalledExactlyOnceWith("msedge · 已发送单击（-960, 540）");
  });

  it("reports the target and named shortcut after native acceptance, even when the reply names another app", async () => {
    const { execute, request, onDispatch } = setup();
    const key = { ...click, action: "key", value: "new_tab" };
    request.mockResolvedValueOnce(current).mockRejectedValueOnce(Error("输入被拒绝"));
    await expect(execute(key)).rejects.toThrow(/拒绝/);
    expect(onDispatch).not.toHaveBeenCalled();
    request.mockResolvedValueOnce(current).mockImplementationOnce(async () => {
      expect(onDispatch).not.toHaveBeenCalled();
      return { ...current, app: "other" };
    });
    await execute(key);
    expect(onDispatch).toHaveBeenCalledExactlyOnceWith("msedge · 新建标签页 · 已发送快捷键");
  });

  it("counts Unicode characters without logging the title, path or dictated text", async () => {
    const { execute, request, onDispatch } = setup();
    const note = { ...current, app: "notepad", title: "D:\\private\\日记.txt" };
    request.mockResolvedValue(note);
    await execute({ ...click, action: "type", value: "星空🌙" }, note);
    expect(onDispatch).toHaveBeenCalledExactlyOnceWith("notepad · 已发送 3 个字符");
  });

  it("rejects stale previews and changed monitor identity or geometry even at the same window handle", async () => {
    const { execute, request, patch } = setup();
    for (const change of [
      { preview: undefined }, { preview: "data:image/jpeg;base64,YQ==" },
      { display: { ...display, id: 9 } }, { display: { ...display, x: 0 } },
    ]) await expect(execute(click, { ...proposal, ...change })).rejects.toThrow(/点击区域已变化/);
    expect(patch).toHaveBeenCalledOnce();
    expect(request.mock.calls.every(([data]) => data.op === "state")).toBe(true);
  });

  it("uses the preceding native response as the next expected state for all five scroll steps", async () => {
    const { execute, request, onDispatch } = setup();
    request.mockImplementation(async ({ expected }) => expected ? { ...expected, lastInput: expected.lastInput + 1 } : current);
    await execute(scroll);
    expect(request).toHaveBeenCalledTimes(6);
    for (let i = 0; i < 5; i++) {
      expect(onDispatch).toHaveBeenNthCalledWith(i + 1, `msedge · 向下滚动 · 已发送 ${i + 1}/5 步`);
      expect(request.mock.calls[i + 1]![0]).toStrictEqual({
        op: "execute", expected: { ...current, lastInput: current.lastInput + i }, plan: scroll,
      });
    }
  });

  it("cancels a scroll during the pause after the first step", async () => {
    const { execute, request, cancel } = setup();
    const pending = execute(scroll);
    await flush();
    cancel.abort();
    await expect(pending).rejects.toHaveProperty("name", "AbortError");
    expect(request.mock.calls.map(([r]) => r.op)).toEqual(["state", "execute"]);
  });

  it("stops immediately after a scroll moves focus away from the verified window", async () => {
    for (const change of [{ foreground: false }, { hwnd: "70" }]) {
      const { execute, request, onDispatch } = setup();
      request.mockResolvedValueOnce(current).mockResolvedValueOnce({ ...current, ...change });
      await expect(execute(scroll)).rejects.toThrow(/滚动已停止/);
      expect(request).toHaveBeenCalledTimes(2);
      expect(onDispatch).toHaveBeenCalledExactlyOnceWith("msedge · 向下滚动 · 已发送 1/5 步");
    }
  });

  it("opens only named targets and waits for a matching foreground app before reporting success", async () => {
    const { execute, open, request } = setup();
    const next = { ...current, app: "notepad", hwnd: "76" };
    request.mockResolvedValueOnce(current).mockResolvedValueOnce(current)
      .mockResolvedValueOnce({ ...next, foreground: false }).mockResolvedValueOnce(next);
    expect((await execute(launch)).message).toContain("notepad");
    expect(open).toHaveBeenCalledExactlyOnceWith("notepad");
    expect(request.mock.calls.map(([r]) => r.op)).toEqual(["state", "state", "state", "state"]);
    await expect(execute({ ...launch, target: "unknown.exe" })).rejects.toThrow(/不支持/);
    expect(open).toHaveBeenCalledOnce();
  });

  it("reports missing foreground confirmation if opening succeeds but focus never changes", async () => {
    const { execute, request, open, onDispatch } = setup();
    const clock = vi.spyOn(Date, "now").mockReturnValue(0);
    try {
      request.mockResolvedValueOnce(current).mockImplementationOnce(async () => {
        clock.mockReturnValue(5001);
        return current;
      });
      await expect(execute(launch)).rejects.toThrow(/未检测到对应的前台窗口/);
      expect(open).toHaveBeenCalledOnce();
      expect(request).toHaveBeenCalledTimes(2);
      expect(onDispatch).toHaveBeenCalledExactlyOnceWith("已提交打开记事本请求");
    } finally {
      clock.mockRestore();
    }
  });

  it("reports the native focus result without launching a new application", async () => {
    const { execute, request, open, onDispatch } = setup();
    const focus = { ...launch, action: "focus" };
    request.mockResolvedValueOnce(current).mockResolvedValueOnce({ ...current, app: "notepad", hwnd: "72" });
    expect((await execute(focus)).message).toContain("notepad");
    expect(request).toHaveBeenLastCalledWith({ op: "execute", expected: current, plan: focus });
    expect(open).not.toHaveBeenCalled();
    expect(onDispatch).toHaveBeenCalledExactlyOnceWith("已切换到 notepad");
  });
});
