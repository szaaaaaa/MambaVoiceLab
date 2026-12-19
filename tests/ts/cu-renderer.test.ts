import { readFileSync } from "node:fs";
import { runInNewContext } from "node:vm";
import { describe, expect, it, vi } from "vitest";

const dir = new URL("../../apps/computer-use/", import.meta.url);
const read = (name: string) => readFileSync(new URL(name, dir), "utf8");

class Entry {
  id = "";
  textContent = "";
  children: Entry[] = [];
  parent?: Entry;
  get childElementCount() { return this.children.length; }
  get lastElementChild() { return this.children.at(-1); }
  get innerText(): string { return this.textContent + this.children.map(c => c.innerText).join(" "); }
  append(...children: Entry[]) { this.children.push(...children); }
  prepend(child: Entry) { child.parent = this; this.children.unshift(child); }
  replaceWith(next: Entry) {
    next.parent = this.parent;
    this.parent!.children[this.parent!.children.indexOf(this)] = next;
  }
  remove() { this.parent!.children.splice(this.parent!.children.indexOf(this), 1); }
}

// Exercise the actual worklet and renderer while replacing Electron and the microphone.
function sidebar() {
  const elements = Object.fromEntries([...read("index.html").matchAll(/id="(\w+)"([^>]*)/g)].map(m => [m[1], Object.assign(new Entry(), {
    onclick() {}, oninput() {}, onsubmit(_event: { preventDefault(): void }) {},
    oncontextmenu(_event: { preventDefault(): void }) {},
    click: vi.fn(), select: vi.fn(), focus: vi.fn(), setAttribute: vi.fn(), classList: { toggle: vi.fn() },
    offsetHeight: 60, scrollLeft: 0, scrollWidth: 320,
    src: "", removeAttribute(key: string) { if (key === "src") this.src = ""; },
    async onchange(_event: { target: { files: File[]; value: string } }) {},
    hidden: m[2]!.includes("hidden"), disabled: m[2]!.includes("disabled"), textContent: "", value: "", placeholder: "", title: "",
  })] as const));
  const stop = vi.fn(), submit = vi.fn(), edit = vi.fn(), menu = vi.fn(), resize = vi.fn(), startSpeech = vi.fn();
  const restart = vi.fn(async () => {});
  const track = { stop: vi.fn() }, stopAction = vi.fn();
  const getUserMedia = vi.fn(async () => ({ getTracks: () => [track], getAudioTracks: () => [track] }));
  const sendAudio = vi.fn((_pcm: ArrayBuffer, _final: boolean, _id: number, _imported?: boolean) => {});
  const decode = vi.fn(async () => ({
    length: 2, duration: 2 / 16000, numberOfChannels: 2,
    getChannelData: (c: number) => new Float32Array([c, c - 1]),
  }));
  let update!: (event: {
    type: string; ready?: boolean; failed?: boolean; enabled?: boolean; id?: number; text?: string;
    preview?: string; decision?: string; ms?: number; seq?: number; busy?: boolean;
    row?: Record<string,unknown>; level?: string;
  }) => void;
  const port = {
    onmessage(_event: { data: Float32Array }) {},
    postMessage(data: Float32Array) { this.onmessage({ data }); },
  };
  let worklet!: { process(inputs: Float32Array[][]): boolean };
  runInNewContext(read("audio.js"), {
    AudioWorkletProcessor: class { port = port; },
    registerProcessor(_: string, Processor: new () => typeof worklet) { worklet = new Processor(); },
  });
  const keys = new Map<string, (e: object) => void>();
  runInNewContext(read("activity.js") + "\n" + read("renderer.js"), {
    document: { createElement: () => new Entry(), activeElement: elements.command,
      getElementById: (id: string) => elements[id] ?? elements.records!.children.find((child: Entry) => child.id === id) },
    window: { addEventListener: (key: string, fn: (event: object) => void) => keys.set(key, fn), cu: {
      stop, stopAction, edit, menu, resize, submit, restart, sendAudio, startSpeech,
      onUpdate: (fn: typeof update) => { update = fn; },
    } },
    ResizeObserver: class {
      constructor(private notify: () => void) {}
      observe() { this.notify(); }
    },
    navigator: { mediaDevices: { getUserMedia } },
    AudioContext: class {
      audioWorklet = { addModule() {} };
      createMediaStreamSource() { return { connect() {} }; }
      resume() {}
      close() {}
    },
    AudioWorkletNode: class { port = port; connect() {} },
    OfflineAudioContext: class { decodeAudioData = decode; },
  });
  function feed(blocks: number, level: number) {
    const quantum = new Float32Array(128).fill(level);
    for (let i = 0; i < blocks * 4; i++) worklet.process([[quantum]]);
  }
  update({ type: "status", ready: true });
  const upload = (header: string) => elements.wav!.onchange({
    target: { files: [new File([header], "voice.wav")], value: "voice.wav" },
  });
  function type(text: string) {
    elements.command!.value = text;
    elements.command!.oninput();
  }
  function enter() {
    const preventDefault = vi.fn();
    elements.form!.onsubmit({ preventDefault });
    expect(preventDefault).toHaveBeenCalledOnce();
  }
  return { elements, getUserMedia, toggle: elements.mic!.onclick, track, feed, update, sendAudio, stop, stopAction,
    restart, decode, upload, edit, menu, resize, submit, startSpeech, type, enter, keys };
}

describe("Mamba Voice desktop", () => {
  it("has no desktop confirmation controls, menu toggle or approval IPC", () => {
    expect(read("index.html")).not.toMatch(/id="(?:confirm|cancel|preview)"/);
    expect(read("main.cjs")).not.toMatch(/setAutomatic|明确口令直接执行/);
    expect(read("preload.cjs")).not.toContain("cu:confirm");
  });

  it("continues listening without an empty notice or unread error after skipped speech", async () => {
    const { toggle, track, update, elements } = sidebar();
    await toggle();
    update({ type:"clear", text:"正在识别语音…" });
    update({ type:"clear", busy:false, text:"" });
    expect(elements.response!.hidden).toBe(true);
    expect(elements.unread!.hidden).toBe(true);
    expect(track.stop).not.toHaveBeenCalled();
  });

  it("opens records with the ellipsis, updates a turn in place and keeps attempts distinct from receipts", () => {
    const { elements, update, menu } = sidebar();
    const base = { id: 1, text: "往下翻", source: "voice", at: Date.now(), asrMs: 42, planMs: 10 };
    update({ type: "record", row: { ...base, status: "executing", action: "向下滚动" } });
    expect(elements.board!.hidden).toBe(true);
    elements.menu!.onclick();
    expect(elements.board!.hidden).toBe(false);
    expect(menu).not.toHaveBeenCalled();
    expect(elements.records!.innerText).toContain("尝试");
    expect(elements.records!.innerText).not.toContain("已发送");
    update({type:"record",row:{ ...base, status:"cancelled",dispatched:"滚动 2/5 步",detail:"已叫停",
      latencyMs:253,executeMs:145,totalMs:398 }});
    expect(elements.records!.childElementCount).toBe(1);
    for (const text of ["往下翻","已取消","滚动 2/5 步","转写 42 ms","规划 10 ms","响应 253 ms","执行 145 ms","总计 398 ms"]) {
      expect(elements.records!.innerText).toContain(text);
    }
    elements.menu!.onclick();
    expect(elements.board!.hidden).toBe(true);
    expect(elements.records!.childElementCount).toBe(1);
    elements.menu!.oncontextmenu({preventDefault:vi.fn()});
    expect(menu).toHaveBeenCalledOnce();
  });

  it("shows unread errors, keeps logs live and limits session history", () => {
    const { elements, update } = sidebar();
    update({type:"log",level:"error",text:"看屏异常"});
    expect(elements.unread!.hidden).toBe(false);
    elements.menu!.onclick();
    elements.logTab!.onclick();
    expect(elements.unread!.hidden).toBe(true);
    expect(elements.logs!.innerText).toContain("看屏异常");
    update({type:"error",text:"窗口已变化"});
    expect(elements.logs!.innerText).toContain("窗口已变化");
    expect(elements.unread!.hidden).toBe(true);
    update({type:"clear",text:"没有待确认的操作。",busy:false});
    expect(elements.stop!.hidden).toBe(true);
    for (let id=1; id<=110; id++) {
      update({type:"record",row:{id,at:Date.now(),source:"text",text:"指令"+id,status:"sent",dispatched:"已发送",totalMs:1}});
    }
    expect(elements.records!.childElementCount).toBe(50);
    expect(elements.records!.children[0]!.innerText).toContain("指令110");
    expect(elements.logs!.childElementCount).toBe(100);
  });

  it("writes speech into the editable field and keeps it visible through direct execution", async () => {
    const { update, elements, submit, toggle, feed, enter, startSpeech } = sidebar();
    await toggle();
    feed(25, 0.1);
    expect(startSpeech).toHaveBeenCalledWith(1);
    update({ type: "partial", text: "打开" });
    expect(elements.command!.value).toBe("打开");
    enter();
    feed(15, 0);
    update({ type: "transcript", text: "打开记事本" });
    expect(elements.command!.value).toBe("打开记事本");
    expect(elements.submit!.hidden).toBe(true);
    update({ type: "clear", text: "正在执行 · 打开记事本" });
    expect(elements.command!.value).toBe("打开记事本");
    update({ type: "result", text: "已打开记事本" });
    expect(elements.command!.value).toBe("打开记事本");
    expect(elements.done!.hidden).toBe(false);
    expect(elements.command!.select).toHaveBeenCalledOnce();
    expect(submit).not.toHaveBeenCalled();
  });

  it.each(["delta", "clear"])("cancels a pending %s on typing and protects the draft from late updates", async phase => {
    const { toggle, update, elements, feed, sendAudio, edit, type, enter, submit } = sidebar();
    await toggle();
    feed(10, 0.2);
    update({ type: "partial", text: "打开" });
    update({ type: phase, id: 5, text: "打开浏览器" });
    type("新");
    type("新指令");
    expect(edit).toHaveBeenCalledOnce();
    feed(35, 0.2);
    feed(15, 0);
    expect(sendAudio).not.toHaveBeenCalled();
    for (const kind of ["partial", "transcript", "clear", "delta", "plan", "answer", "result", "error", "takeover", "reset"]) {
      update({ type: kind, id: 5, text: "迟到的结果" });
      expect(elements.command!.value).toBe("新指令");
      expect(elements.response!.hidden).toBe(true);
      expect(elements.submit!.hidden).toBe(false);
    }
    enter();
    expect(submit.mock.calls).toEqual([["新指令"]]);
  });

  it("uses native form submission for Enter and ignores empty or repeated submissions", () => {
    const { type, enter, elements, submit, edit } = sidebar();
    expect(read("index.html")).toMatch(/<form id="form"[^>]*>[\s\S]*?<input id="command"[^>]*>[\s\S]*?<button type="submit" id="submit"/);
    type("  ");
    enter();
    expect(submit).not.toHaveBeenCalled();
    type("  打开下载文件夹  ");
    enter();
    enter();
    expect(submit.mock.calls).toEqual([["打开下载文件夹"]]);
    expect(elements.command!.value).toBe("打开下载文件夹");
    expect(elements.submit!.hidden).toBe(true);
    expect(elements.stop!.hidden).toBe(false);
    expect(edit).not.toHaveBeenCalled();
  });

  it("hides old and late frame descriptions in the menu tooltip when vision is paused", () => {
    const { update, elements } = sidebar();
    update({ type: "target", text: "记事本" });
    update({ type: "scene", text: "正在编辑文档" });
    update({ type: "frame", seq: 9, ms: 82.6 });
    expect(elements.menu!.title).toContain("记事本");
    expect(elements.menu!.title).toContain("正在编辑文档");
    expect(elements.menu!.title).toContain("83 ms");
    update({ type: "vision", enabled: false });
    update({ type: "scene", text: "迟到的画面" });
    update({ type: "frame", seq: 10, ms: 205 });
    expect(elements.menu!.title).toContain("已暂停看屏");
    expect(elements.menu!.title).not.toMatch(/编辑文档|迟到的画面|视觉首字/);
    update({ type: "vision", enabled: true });
    expect(elements.menu!.title).not.toMatch(/暂停|编辑文档|迟到的画面|视觉首字/);
    update({ type: "scene", text: "编辑区" });
    update({ type: "target", text: "浏览器" });
    expect(elements.menu!.title).not.toMatch(/编辑区|记事本/);
  });

  it("expands streaming answers without replacing the spoken question", () => {
    const { update, elements } = sidebar();
    update({ type: "transcript", text: "这是什么？" });
    update({ type: "answer", text: "这里是" });
    expect(elements.response!.hidden).toBe(false);
    expect(elements.detail!.textContent).toBe("这里是");
    update({ type: "result", decision: "answer", text: "这里是记事本。" });
    expect(elements.detail!.textContent).toBe("这里是记事本。");
    expect(elements.command!.value).toBe("这是什么？");
    expect(elements.confirm).toBeUndefined();
  });

  it("keeps the command editable without showing a confirmation or a captured frame", () => {
    const { update, elements, type, enter, stop, stopAction } = sidebar();
    type("点击搜索框");
    enter();
    update({ type: "plan", id: 1, preview: "data:image/jpeg;base64,/9j/2Q==" });
    expect(elements.command!.value).toBe("点击搜索框");
    expect(elements.response!.hidden).toBe(true);
    expect(elements.preview).toBeUndefined();
    expect(elements.stop!.hidden).toBe(false);
    elements.stop!.onclick();
    expect(stopAction).toHaveBeenCalledOnce();
    expect(stop).not.toHaveBeenCalled();
  });

  it("drops buffered speech and stale approvals on manual takeover without closing the microphone", async () => {
    const { toggle, track, feed, update, elements, sendAudio } = sidebar();
    await toggle();
    feed(10, 0.1);
    update({ type: "plan", id: 1, text: "打开记事本" });
    update({ type: "takeover", text: "已取消" });
    expect(elements.detail!.textContent).toBe("已取消");
    feed(20, 0);
    expect(sendAudio).not.toHaveBeenCalled();
    expect(track.stop).not.toHaveBeenCalled();
    feed(3, 0.1);
    feed(15, 0);
    expect(sendAudio.mock.calls[0]!.slice(1)).toEqual([true, 2]);
  });
});

describe("Mamba Voice startup", () => {
  it("focuses the compact command bar and describes the local fallback when the system shortcut fails", () => {
    const { elements, update, resize } = sidebar();
    expect(elements.command!.focus).toHaveBeenCalledOnce();
    expect(resize).toHaveBeenCalledWith(elements.bar!.offsetHeight + 24);
    update({ type: "shortcut", enabled: false });
    expect(elements.response!.hidden).toBe(false);
    expect(elements.detail!.textContent).toContain("Esc");
    expect(elements.menu!.title).toContain("Esc");
    expect(elements.menu!.title).not.toContain("Ctrl + Alt + Space");
  });

  it("keeps input disabled while loading, offers one restart on failure, then shows live action text", async () => {
    const { elements, update, restart, getUserMedia, toggle } = sidebar();
    update({ type: "status", ready: false, text: "正在加载视觉模型…" });
    expect(elements.command!.placeholder).toBe("正在加载视觉模型…");
    expect(elements.mic!.disabled).toBe(true);
    expect(elements.restart!.hidden).toBe(true);
    await toggle();
    expect(getUserMedia).not.toHaveBeenCalled();
    update({ type: "status", ready: false, failed: true, text: "未找到模型文件" });
    expect(elements.detail!.textContent).toBe("未找到模型文件");
    expect(elements.restart!.hidden).toBe(false);
    elements.restart!.onclick();
    elements.restart!.onclick();
    expect(restart).toHaveBeenCalledOnce();
    expect(elements.command!.disabled).toBe(true);
    update({ type: "status", ready: true, text: "模型就绪" });
    expect(elements.command!.disabled).toBe(false);
    expect(elements.restart!.hidden).toBe(true);
    update({ type: "delta", text: "向下滚动" });
    expect(elements.micHelp!.textContent).toBe("向下滚动");
    expect(elements.response!.hidden).toBe(true);
  });

  it("releases the microphone and rejects stale plans after failure, including a failed restart", async () => {
    const { elements, update, restart, toggle, track } = sidebar();
    await toggle();
    update({ type: "plan", id: 1, text: "打开记事本" });
    update({ type: "status", failed: true, text: "本地模型意外退出" });
    expect(track.stop).toHaveBeenCalledOnce();
    update({ type: "plan", id: 2, text: "打开浏览器" });
    expect(elements.confirm).toBeUndefined();
    restart.mockRejectedValueOnce(new Error("无法重新启动"));
    await elements.restart!.onclick();
    expect(elements.detail!.textContent).toBe("无法重新启动");
    expect(elements.restart!.disabled).toBe(false);
  });
});

describe("Computer Use microphone", () => {
  it("revokes any in-flight speech when the microphone is turned off", async () => {
    const { toggle, feed, track, stop, sendAudio } = sidebar();
    await toggle();
    feed(25, 0.1);
    await toggle();
    expect(sendAudio).toHaveBeenCalledOnce();
    expect(track.stop).toHaveBeenCalledOnce();
    expect(stop).toHaveBeenCalledOnce();
  });

  it("keeps pre-roll, emits cumulative 800 ms updates, then finalizes after 480 ms of silence", async () => {
    const { feed, toggle, getUserMedia, sendAudio } = sidebar();
    expect(getUserMedia).not.toHaveBeenCalled();
    await toggle();
    feed(100, 0.001);
    feed(1, 1);
    feed(30, 0);
    expect(sendAudio).not.toHaveBeenCalled();
    feed(44, -1);
    feed(14, 0);
    expect(sendAudio).toHaveBeenCalledTimes(2);
    feed(1, 0);
    feed(3, 1);
    feed(15, 0);
    expect(sendAudio.mock.calls.map(([pcm, final, id]) => [pcm.byteLength / 1024, final, id]))
      .toEqual([[25, false, 1], [50, false, 1], [65, true, 1], [18, true, 2]]);
    const samples = new Int16Array(sendAudio.mock.calls[0]![0]);
    expect(samples[6 * 512 - 1]).toBe(0);
    expect(samples[6 * 512]).toBe(-32768);
    expect(new Int16Array(sendAudio.mock.calls[3]![0])[0]).toBe(32767);
  });

  it("bounds audio below 10 seconds and drops the interrupted segment while continuing to listen", async () => {
    const { feed, toggle, sendAudio, elements, track, stopAction, startSpeech } = sidebar();
    await toggle();
    feed(310, 0.1);
    elements.stop!.onclick();
    feed(30, 0);
    expect(track.stop).not.toHaveBeenCalled();
    expect(stopAction).toHaveBeenCalledOnce();
    expect(sendAudio).toHaveBeenCalledTimes(12);
    expect(sendAudio.mock.calls.at(-1)![0].byteLength).toBe(300 * 1024);
    expect(sendAudio.mock.calls.at(-1)!.slice(1)).toEqual([true, 1]);
    feed(5, 0.1);
    expect(startSpeech).toHaveBeenLastCalledWith(3);
  });

  it("releases a microphone granted after stop and reports permission errors", async () => {
    const { toggle, elements, track, getUserMedia } = sidebar();
    const pending = toggle();
    await toggle();
    await pending;
    expect(track.stop).toHaveBeenCalledOnce();
    getUserMedia.mockRejectedValueOnce(new Error("拒绝访问"));
    await toggle();
    expect(elements.micHelp!.textContent).toContain("拒绝访问");
  });

  it("continues listening after an action, but reset closes the microphone", async () => {
    const { toggle, elements, track, update, feed, startSpeech } = sidebar();
    await toggle();
    update({ type:"clear", text:"正在执行" });
    update({ type:"result", text:"已打开记事本" });
    expect(elements.response!.hidden).toBe(true);
    expect(track.stop).not.toHaveBeenCalled();
    feed(5, 0.1);
    expect(startSpeech).toHaveBeenCalledOnce();
    update({ type:"reset" });
    expect(track.stop).toHaveBeenCalledOnce();
  });

  it("downmixes imported WAV channels, validates the header and suppresses canceled imports", async () => {
    const { upload, elements, decode, sendAudio, keys } = sidebar();
    keys.get("keydown")!({ctrlKey:true,code:"KeyO",preventDefault:vi.fn()});
    expect(elements.wav!.click).toHaveBeenCalledOnce();
    await upload("wrong");
    expect(decode).not.toHaveBeenCalled();
    expect(elements.detail!.textContent).toContain("导入失败");
    const abandoned = upload("RIFF0000WAVE");
    elements.stop!.onclick();
    await abandoned;
    expect(sendAudio).not.toHaveBeenCalled();
    await upload("RIFF0000WAVE");
    expect(sendAudio).toHaveBeenCalledOnce();
    const [pcm, final, id, imported] = sendAudio.mock.calls[0]!;
    expect([...new Int16Array(pcm)]).toEqual([16384, -16384]);
    expect([final, id, imported]).toEqual([true, 1, true]);
  });
});
