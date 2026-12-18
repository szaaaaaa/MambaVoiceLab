// Opt-in desktop check. Never submit Windows actions, save screen data or open a microphone.
const {app, BrowserWindow} = require("electron");
const {readFileSync, mkdirSync, writeFileSync} = require("node:fs");
const {resolve, join} = require("node:path");
const {setTimeout: delay} = require("node:timers/promises");
const {startWindows} = require("../../apps/computer-use/windows.cjs");
const {startASR} = require("../../apps/computer-use/asr.cjs");
const {startVision} = require("../../apps/computer-use/vision.cjs");
const {createFrames} = require("../../apps/computer-use/frames.cjs");
const {createController} = require("../../apps/computer-use/controller.cjs");

const root = resolve(__dirname, "../..");
const id = "CU10-v1-" + new Date().toISOString().replace(/[-:]/g, "").split(".")[0] + "Z";
const dir = join(root, "outputs/research/CU10", id);
const metrics = {id, ok:false, frames:0, deltas:0, dispatches:0};
const life = new AbortController();
let windows, asr, frames, controller;
app.disableHardwareAcceleration();
app.setPath("userData", join(app.getPath("appData"), "Mamba Voice Test"));
app.on("before-quit", close);
function close() {
  life.abort();
  controller?.cancel();
  frames?.close();
  windows?.close();
  asr?.close();
}
function pcm(name) {
  const wav = readFileSync(join(root, "data/eval_sets/computer_use/mvp", name + ".wav"));
  const i = wav.indexOf("data");
  if (i < 36 || wav.readUInt32LE(24) !== 16000 || wav.readUInt16LE(22) !== 1 ||
      wav.readUInt16LE(34) !== 16) throw Error("invalid test audio");
  return wav.subarray(i+8, i+8+wav.readUInt32LE(i+4));
}

async function run() {
  mkdirSync(dir, {recursive:true});
  const fail = () => life.abort();
  const active = () => !life.signal.aborted;
  const wait = async valid => {
    const until = Date.now() + 100000;
    while (!valid()) {
      if (!active() || Date.now() >= until) throw Error("check stopped");
      await delay(25);
    }
  };
  metrics.stage = "workers";
  const win = new BrowserWindow({show:false, focusable:false, skipTaskbar:true});
  windows = startWindows(root, win, fail);
  asr = startASR(root, fail);
  await asr.ready;
  const vision = await startVision(root, fail, life.signal, undefined, true);
  const actions = {...windows, execute:async () => {
    metrics.dispatches++;
    throw Error("disabled");
  }};
  let preview, start;
  function send(e) {
    if (e.type === "frame") {
      metrics.frames++;
      metrics.firstFrameMs ??= Math.round(e.ms);
    }
    if (e.type === "asr") {
      if (!e.final) metrics.partial = !!e.text;
      else if (preview) metrics.confirmASR = /确认/.test(e.text);
      else metrics.zoomASR = /放大/.test(e.text);
    }
    if (e.type === "delta") metrics.deltas++;
    if (e.type === "plan") {
      preview = e.id;
      metrics.plan = e.plan.value === "zoom_in" && e.plan.action === "key";
      metrics.voiceToPlanMs = Math.round(performance.now() - start);
    }
    if (e.type === "clear" && e.text === "没有待确认的操作。") metrics.revoked = true;
    if (e.type === "error" || e.type === "result") fail();
  }
  frames = createFrames(actions.grab, vision, send, active, {desktop:true});
  controller = createController({frames, asr, send, active, actions, automatic:false});
  metrics.stage = "real desktop";
  frames.start();
  await wait(() => metrics.frames);
  metrics.stage = "voice preview";
  const zoom = pcm("zoom");
  start = performance.now();
  controller.audio(zoom.subarray(0,25600), false, 1);
  await wait(() => metrics.partial !== undefined);
  controller.audio(zoom,true,1);
  await wait(() => preview);
  metrics.stage = "stop and stale confirmation";
  controller.stop();
  await controller.confirm(preview);
  controller.audio(pcm("confirm"),true,2);
  await wait(() => metrics.revoked);
  metrics.ok = metrics.partial && metrics.zoomASR && metrics.plan && metrics.confirmASR &&
    metrics.revoked && metrics.deltas > 0 && metrics.dispatches === 0;
  metrics.stage = "complete";
}
app.whenReady().then(run).catch(() => { metrics.ok = false; }).finally(() => {
  close();
  const summary = JSON.stringify(metrics, null, 2);
  console.log(summary);
  writeFileSync(join(dir,"summary.json"), summary + "\n");
  app.exit(metrics.ok ? 0 : 1);
});
