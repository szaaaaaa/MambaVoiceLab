"use strict";
const el = id => document.getElementById(id);
const api = window.cu;
const activity = createActivity(el);
const input = el("command");
const sampleRate = 16000;
let ready = false, dirty = false, busy = false, visionEnabled = true;
let utterance = 0, capture = null, revision = 0;
let target = "", scene = "", frame = "", emergency = "Ctrl + Alt + Space";

// At 150% scale Chromium rounds two 1px borders down to one CSS pixel.
new ResizeObserver(() => api.resize(Math.max(84, el("bar").offsetHeight + 24))).observe(el("bar"));

function controls() {
  el("submit").hidden = !ready || !dirty || !input.value.trim();
  el("stop").hidden = !ready || dirty || (!busy && !capture);
  el("menu").title = ["操作记录与日志 · 右键控制", target, visionEnabled ? scene : "已暂停看屏", frame, "急停 " + emergency].filter(Boolean).join("\n");
  if (ready) input.placeholder = capture ? "正在聆听…" : "点击麦克风说话，或输入指令";
}

function transcript(text) {
  dirty = false;
  input.value = text;
  input.scrollLeft = input.scrollWidth;
  controls();
}

function show(kind, text = "") {
  if (kind === "error") activity.log(text,"error");
  busy = kind === "busy";
  el("done").hidden = kind !== "done";
  el("done").title = text;
  el("micHelp").textContent = text;
  const expand = ["answer", "error", "notice"].includes(kind);
  el("response").hidden = !expand;
  el("detail").textContent = expand ? text : "";
  el("detail").classList.toggle("error", kind === "error");
  if (kind === "done" && document.activeElement === input) input.select();
  controls();
}

async function send(call) {
  try { await call(); }
  catch (error) { show("error", error.message); }
}

function modelStatus(online, failed, text) {
  if (!failed) activity.log(text);
  ready = online && !failed;
  el("restart").hidden = el("restart").disabled = !failed;
  el("mic").disabled = input.disabled = !ready;
  if (!ready) {
    cancelInputs();
    transcript("");
    input.placeholder = failed ? "启动失败" : text;
  }
  show(failed ? "error" : "idle", text);
  if (ready) input.focus();
}
el("restart").onclick = async () => {
  if (el("restart").disabled || el("restart").hidden) return;
  modelStatus(false, false, "正在重新启动…");
  try { await api.restart(); }
  catch (error) { if (!ready) modelStatus(false, true, error.message); }
};

api.onUpdate(({type,text,ready:online,failed,enabled,ms,seq,decision,row,level,busy:working}) => {
  if (type === "record") return activity.record(row);
  if (type === "log") return activity.log(text,level);
  if (type === "status") return modelStatus(online === true, failed === true, text);
  if (!ready) return;
  switch (type) {
    case "shortcut":
      activity.log("全局快捷键被占用，请在本窗口按 Esc 急停。","error");
      emergency = "Esc（仅限本窗口）";
      el("stop").title = "停止动作，保持监听 · 急停 " + emergency;
      return show("notice", "全局快捷键被占用，请在本窗口按 Esc 急停。");
    case "vision":
      activity.log(enabled ? "已恢复看屏" : "已暂停看屏");
      visionEnabled = enabled;
      frame = scene = "";
      el("menu").classList.toggle("paused", !enabled);
      break;
    case "target":
      target = text;
      frame = scene = "";
      break;
    case "scene":
      if (visionEnabled) scene = text;
      break;
    case "frame":
      if (visionEnabled) frame = "帧 " + seq + " · 视觉首字 " + Math.round(ms) + " ms";
      break;
    case "partial":
    case "transcript":
      if (!dirty) transcript(text);
      break;
    case "answer": if (!dirty) show("answer", text); break;
    case "result":
      if (!dirty) show(decision ? "answer" : "done", text);
      break;
    case "error": if (dirty) activity.log(text,"error"); else show("error", text); break;
    case "delta":
    case "clear":
      if (!dirty) show(working !== false ? "busy" : text ? "notice" : "idle", text);
      break;
    case "takeover":
      revision++;
      capture?.reset?.();
      if (!dirty) { transcript(""); show("notice", text); }
      break;
    case "reset":
      activity.log(text);
      cancelInputs();
      if (!dirty) transcript("");
      show("idle", text);
      break;
  }
  controls();
});

el("menu").oncontextmenu = event => {
  event.preventDefault();
  send(() => api.menu());
};
window.addEventListener("keydown", event => {
  if (ready && event.ctrlKey && event.code === "KeyO" && !event.repeat) {
    event.preventDefault();
    el("wav").click();
  }
});
input.oninput = () => {
  revision++;
  capture?.reset?.();
  if (busy) send(() => api.edit());
  dirty = !!input.value;
  show("idle");
};
el("form").onsubmit = event => {
  event.preventDefault();
  if (!ready || busy || !dirty || !input.value.trim()) return;
  revision++;
  capture?.reset?.();
  const text = input.value.trim();
  transcript(text);
  show("busy", "正在理解指令…");
  send(() => api.submit(text));
};

function micState(pressed, label) {
  el("mic").setAttribute("aria-pressed", String(pressed));
  el("mic").setAttribute("aria-label", label);
  el("mic").title = label;
  el("mic").classList.toggle("speaking", false);
  controls();
}
function cancelInputs() {
  revision++;
  const current = capture;
  capture = null;
  current?.stream?.getTracks().forEach(track => track.stop());
  current?.context?.close();
  micState(false, "开启麦克风");
}
function stop() {
  if (!ready) return;
  cancelInputs();
  show("idle", "已停止");
  send(() => api.stop());
}
el("stop").onclick = () => {
  revision++;
  capture?.reset?.();
  show("idle", "已停止动作");
  send(() => api.stopAction());
};
window.addEventListener("pagehide", cancelInputs);

function pcm16(samples) {
  return Int16Array.from(samples, value => {
    const v = Math.max(-1, Math.min(1, value));
    return Math.round(v * (v < 0 ? 32768 : 32767));
  });
}

// 32 ms blocks. Keep 192 ms of pre-roll, end after 480 ms of silence.
function segmentAudio(session) {
  const pcm = new Int16Array(300 * 512);
  let count = 0, voiced = 0, quiet = 0, id = null;
  session.reset = () => {
    count = voiced = quiet = 0;
    id = null;
    el("mic").classList.toggle("speaking", false);
  };
  session.reset();
  return ({ data }) => {
    if (capture !== session || dirty) return;
    const rms = Math.sqrt(data.reduce((sum, v) => sum + v * v, 0) / data.length);
    el("mic").classList.toggle("speaking", rms >= 0.01);
    if (id === null && count === 8) {
      pcm.copyWithin(0, data.length, count * data.length);
      count--;
    }
    pcm.set(pcm16(data), count++ * data.length);
    if (id === null) {
      voiced = rms >= 0.01 ? voiced + 1 : 0;
      if (voiced < 2) return;
      revision++;
      id = ++utterance;
      transcript("");
      show("busy", "正在识别…");
      send(() => api.startSpeech(id));
      el("micHelp").textContent = "正在接收语音…";
    }
    quiet = rms < 0.006 ? quiet + 1 : 0;
    const final = quiet >= 15 || count === 300;
    if (final || count % 25 === 0) {
      const audio = pcm.slice(0, count * data.length).buffer;
      send(() => api.sendAudio(audio, final, id));
      if (final) session.reset();
    }
  };
}

el("mic").onclick = async () => {
  if (capture) return stop();
  if (!ready) return;
  revision++;
  const session = capture = {};
  transcript("");
  micState(false, "取消开启");
  el("micHelp").textContent = "正在请求麦克风权限…";
  function fail(message) {
    if (session !== capture) return;
    cancelInputs();
    show("error", message);
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1 } });
    if (session !== capture) return stream.getTracks().forEach(track => track.stop());
    session.stream = stream;
    stream.getAudioTracks()[0].onended = () => fail("麦克风已断开");
    const context = session.context = new AudioContext({ sampleRate });
    await context.audioWorklet.addModule("./audio.js");
    if (session !== capture) return;
    await context.resume();
    if (session !== capture) return;
    const node = session.node = new AudioWorkletNode(context, "mic-input", {
      channelCount: 1, channelCountMode: "explicit", outputChannelCount: [1],
    });
    node.onprocessorerror = () => fail("音频采集失败，请重新开启麦克风");
    node.port.onmessage = segmentAudio(session);
    session.source = context.createMediaStreamSource(stream);
    session.source.connect(node);
    node.connect(context.destination);
    micState(true, "关闭麦克风");
    activity.log("麦克风已开启");
  } catch (error) {
    fail("无法开启麦克风 · " + error.message);
  }
};

el("wav").onchange = async event => {
  const [file] = event.target.files;
  event.target.value = "";
  if (!file || !ready) return;
  const current = ++revision;
  capture?.reset?.();
  try {
    if (!/\.wav$/i.test(file.name) || file.size > 8 * 1024 * 1024) {
      throw new Error("请选择 8 MB 以内的 WAV 文件。");
    }
    const bytes = await file.arrayBuffer();
    if (current !== revision) return;
    const header = new DataView(bytes);
    if (bytes.byteLength < 12 || header.getUint32(0) !== 0x52494646 || header.getUint32(8) !== 0x57415645) {
      throw new Error("文件缺少 WAV 头。");
    }
    const audio = await new OfflineAudioContext(1, 1, sampleRate).decodeAudioData(bytes);
    if (current !== revision) return;
    if (!audio.length || audio.duration > 10) throw new Error("语音长度须在 10 秒以内。");
    const mono = new Float32Array(audio.length);
    for (let c = 0; c < audio.numberOfChannels; c++) {
      const channel = audio.getChannelData(c);
      for (let i = 0; i < mono.length; i++) mono[i] += channel[i] / audio.numberOfChannels;
    }
    transcript("");
    show("busy", "正在识别 WAV…");
    await api.sendAudio(pcm16(mono).buffer, true, ++utterance, true);
  } catch (error) {
    if (current === revision) show("error", "导入失败 · " + error.message);
  }
};
