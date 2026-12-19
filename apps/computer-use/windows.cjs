const {spawn, execFile} = require("node:child_process");
const {existsSync, mkdtempSync, unlinkSync, rmdirSync} = require("node:fs");
const {join} = require("node:path");
const {createInterface} = require("node:readline");
const {setTimeout: delay} = require("node:timers/promises");
const {isDeepStrictEqual, promisify} = require("node:util");
const run = promisify(execFile);
const {captureDesktop, toPixels} = require("./desktop.cjs");
const {describe, validPlan, clickPatch, direct, autoPlan} = require("./tools.cjs");

function startWindows(root, win, fail) {
  const buf = win.getNativeWindowHandle();
  const hwnd = buf.length === 8 ? buf.readBigUInt64LE() : buf.readUInt32LE();
  const child = spawn(join(root, ".venv/Scripts/python.exe"),
    ["-I", "-u", join(__dirname, "windows.py"), String(hwnd)],
    {cwd:root, windowsHide:true, stdio:["pipe", "pipe", "ignore"]});
  let closed = false;
  const pending = [];
  function close(error) {
    if (closed) return;
    closed = true;
    if (child.exitCode === null) child.kill();
    for (const p of pending.splice(0)) {
      clearTimeout(p.timer);
      p.reject(error ?? Error("窗口控制已关闭"));
    }
    if (error) fail(error);
  }
  const disconnected = () => close(Error("Windows 控制进程已断开，请重启助手"));
  child.on("error", disconnected).on("close", disconnected);
  child.stdin.on("error", disconnected);
  const lines = createInterface({input:child.stdout});
  lines.on("error", disconnected);
  lines.on("line", line => {
    if (closed) return;
    const p = pending.shift();
    if (!p) return disconnected();
    clearTimeout(p.timer);
    try {
      const result = JSON.parse(line);
      if (result.ok && result.state) p.resolve(result.state);
      else p.reject(Error(result.error || "Windows 操作未完成"));
    } catch {
      p.reject(Error("Windows 响应格式错误"));
      disconnected();
    }
  });
  function request(data) {
    if (closed) return Promise.reject(Error("窗口控制已关闭"));
    const p = Promise.withResolvers();
    p.timer = setTimeout(() => close(Error("Windows 窗口响应超时，请重启助手")), 4500);
    pending.push(p);
    child.stdin.write(JSON.stringify(data) + "\n");
    return p.promise;
  }
  return {...desktopActions(request, launch, captureDesktop, clickPatch, () => {
    if (win.isFocused()) win.blur();
  }), close};
}

function sameState(a, b) {
  return ["hwnd","pid","app","title","left","top","right","bottom","desktop"].every(k=>a[k] === b[k]);
}

function sameInput(a, b) {
  return sameState(a,b) && a.lastInput === b.lastInput && a.foreground === b.foreground;
}

const folders = ["downloads", "documents", "desktop", "pictures"];
const calculatorApps = ["calculator","calc","calculatorapp"];
let reader;
async function buildReader() {
  const dir = mkdtempSync(join(require("node:os").tmpdir(), "mamba-calc-"));
  const exe = join(dir, "CalculatorDisplay.exe");
  const framework = join(process.env.SystemRoot, "Microsoft.NET/Framework64/v4.0.30319");
  process.once("exit", () => {
    try { unlinkSync(exe); rmdirSync(dir); } catch {}
  });
  await run(join(framework,"csc.exe"), ["/nologo", "/out:"+exe,
    ...["UIAutomationClient","UIAutomationTypes","WindowsBase"].map(lib=>"/r:"+join(framework,"WPF",lib+".dll")),
    join(__dirname,"CalculatorDisplay.cs")], {windowsHide:true,timeout:8000});
  return exe;
}
async function calculatorDisplay(state) {
  if (!calculatorApps.includes(state.app)) throw Error("请先切到计算器");
  reader ??= buildReader();
  try {
    const {stdout} = await run(await reader, [state.hwnd,String(state.pid)], {windowsHide:true,timeout:2500});
    return stdout.trim();
  } catch {
    throw Error("未能读取计算器显示，请检查是否在标准计算模式");
  }
}
async function launch(target) {
  if (folders.includes(target)) {
    const {app, shell} = require("electron");
    const error = await shell.openPath(app.getPath(target));
    if (error) throw Error("无法打开指定文件夹");
    return;
  }
  const dir = process.env.SystemRoot;
  const files = {
    notepad:join(dir, "System32/notepad.exe"), calculator:join(dir, "System32/calc.exe"),
    explorer:join(dir, "explorer.exe"),
    browser:["C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
      "C:/Program Files/Google/Chrome/Application/chrome.exe"].find(existsSync),
  };
  const file = files[target];
  if (!file || !existsSync(file)) throw Error("未找到本机应用，请手动打开");
  await new Promise((resolve, reject) => {
    const proc = spawn(file, target === "browser" ? ["--new-window","about:blank"] : [], {stdio:"ignore"});
    proc.once("error", () => reject(Error("应用启动失败")));
    proc.once("spawn", () => { proc.unref(); resolve(); });
  });
}

function desktopActions(request, open = launch, capture = captureDesktop, patch = clickPatch, releaseFocus) {
  const readState = () => request({op:"state"});
  async function grab() {
    const state = await readState();
    if (state.hwnd === "0" && !state.desktop) return null;
    const frame = await capture(state);
    return sameState(state, await readState()) ? frame : null;
  }
  async function execute(_, plan, signal, state, onDispatch = () => {}) {
    if (!validPlan(plan) || plan.action === "stop") throw Error("不支持的操作");
    let current = await readState();
    signal.throwIfAborted();
    if (!sameState(state, current)) throw Error("目标已变化，旧操作已取消");
    if (state.automatic && !sameInput(state, current)) throw Error("已交还手动操作");
    if (plan.action === "close" && !calculatorApps.includes(current.app)) {
      throw Error("请先切到要关闭的计算器窗口");
    }
    if (plan.action !== "open" && current.hwnd === "0" && !current.desktop) {
      throw Error("请先切到普通应用窗口");
    }
    if (plan.action === "open") {
      await open(plan.target);
      onDispatch("已提交" + describe(plan, state) + "请求");
      const until = Date.now() + 5000;
      while (Date.now() < until) {
        await delay(150, null, {signal});
        const next = await readState();
        const expected = {browser:["msedge","chrome"], calculator:calculatorApps,
          notepad:["notepad"]}[plan.target] ?? ["explorer"];
        if (next.foreground && expected.includes(next.app)) {
          return {message:describe(plan,state) + " · 已检测到前台窗口 " + next.app, state:next};
        }
      }
      throw Error("已发送打开请求，未检测到对应的前台窗口，请手动核对");
    }
    // Submitting from the bar can leave it focused. Restore only the bound window.
    if (!current.foreground && plan.target === "current" && releaseFocus) {
      releaseFocus();
      await delay(80, null, {signal});
      const next = await readState();
      signal.throwIfAborted();
      if (!sameState(current,next) || next.lastInput !== current.lastInput || (state.automatic && !next.foreground)) {
        throw Error("交还焦点时检测到切窗或输入，操作已取消");
      }
      current = next;
    }
    if (plan.action === "click") {
      const frame = await capture(current);
      signal.throwIfAborted();
      if (!isDeepStrictEqual(frame.state.display, state.display) || !state.preview ||
          state.preview !== "data:image/jpeg;base64," + patch(frame.jpeg, plan.value).toString("base64")) {
        throw Error("点击区域已变化，已取消，请重新指定位置");
      }
      plan = {...plan, value:toPixels(state.display,plan.value)};
    }
    if (plan.action === "calculate") {
      const displayed = await calculatorDisplay(current);
      signal.throwIfAborted();
      if (!calculatorApps.includes(current.app) || !current.foreground) throw Error("请先切到计算器");
      if (state.replaceResult != null && displayed !== state.replaceResult) {
        throw Error("计算器内容已改变。请说“继续，乘三十”或重新说完整算式。");
      }
    }
    let expected = current;
    const steps = plan.action === "scroll" ? 5 : 1;
    for (let i = 0; i < steps; i++) {
      if (i) await delay(140, null, {signal});
      signal.throwIfAborted();
      const next = await request({op:"execute", expected, plan});
      // Record the completed step even if its readback ends a scroll.
      switch (plan.action) {
        case "calculate": {
          onDispatch("计算器 · 已输入 " + plan.value);
          await delay(140, null, {signal});
          const display = await calculatorDisplay(current);
          const actual = await readState();
          if (!sameInput(next,actual) || !sameState(current,actual)) throw Error("计算时窗口或输入发生变化");
          const message = "计算器 · " + plan.value + " · 显示 " + display;
          onDispatch(message);
          return {message, state:actual, display};
        }
        case "close": {
          const message = "已发送关闭计算器请求";
          onDispatch(message);
          return {message};
        }
        case "focus": onDispatch("已切换到 " + next.app); break;
        case "key": onDispatch(describe(plan, current) + " · 已发送快捷键"); break;
        case "scroll": onDispatch(describe(plan, current) + ` · 已发送 ${i + 1}/${steps} 步`); break;
        case "click": onDispatch(current.app + " · 已发送单击（" + plan.value.join(", ") + "）"); break;
        case "type": onDispatch(current.app + ` · 已发送 ${[...plan.value].length} 个字符`); break;
      }
      if (i + 1 < steps && (!sameState(next,current) || !next.foreground)) {
        throw Error("窗口已变化，滚动已停止");
      }
      expected = next;
    }
    return {state:expected, message:plan.action === "focus" ? "已切换到 " + expected.app :
      "已向 " + current.app + " 发送" + ({click:"单击", type:"文字", scroll:"滚动", key:"快捷键"})[plan.action]};
  }
  return {readState, sameState, sameInput, grab, execute, direct, autoPlan, describe, validPlan, calculatorDisplay};
}

module.exports = {startWindows, desktopActions};
