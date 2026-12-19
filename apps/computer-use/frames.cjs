const { createHash } = require("node:crypto");
const { readState, sameState } = require("./map.cjs");

async function capture(wc) {
  const state = await readState(wc);
  if (state.modal || state.dragging) return null;
  const image = await wc.capturePage();
  if (image.isEmpty()) throw new Error("算子图截帧失败");
  if (!sameState(state, await readState(wc))) return null;
  const {width, height} = image.getSize();
  const scale = Math.min(1, 768 / width, 640 / height);
  const jpeg = image.resize({width: Math.round(width * scale), height: Math.round(height * scale)}).toJPEG(84);
  return {jpeg, state, hash: createHash("sha256").update(jpeg).digest("hex")};
}

// One frame in inference, one replaceable latest frame. A foreground command
// always takes a fresh screenshot and interrupts speculative vision work.
function createFrames(grab, vision, send, active, {desktop = false} = {}) {
  let latest, lastHash, sceneHash, running, foreground, timer, grabbing;
  let failedStage, captureFailed = false;
  let count = 0, frames = 0, enabled = true, closed = false;
  const live = () => enabled && !closed && active();
  function invalidate() {
    // Native capture has no AbortSignal. Forget its token as well as the JPEG.
    grabbing = latest = lastHash = null;
    running?.abort();
    foreground?.abort();
    running = foreground = null;
    if (desktop && sceneHash && !closed) send({type:"scene", text:""});
    sceneHash = null;
  }
  function report(frame, result) {
    if (!Number.isFinite(result.firstMs) || lastHash === frame.hash) return;
    lastHash = frame.hash;
    send({type:"frame", seq: ++frames, ms:result.firstMs, samples:count, hash:frame.hash});
  }
  function backgroundError(error, stage) {
    if (!desktop) return send({type:"error", text:error.message});
    // Never forward exception data from desktop capture or the local model.
    if (stage === "capture") captureFailed = true;
    if (failedStage !== stage) {
      failedStage = stage;
      send({type:"log", level:"error", text:stage === "capture" ? "桌面截屏失败，正在重试。" : "桌面视觉识别失败，正在重试。"});
    }
    // Background status must never dismiss a foreground command.
    if (sceneHash !== false) send({type:"scene", text:"暂时无法读取画面，正在重试…"});
    sceneHash = false;
  }
  function recovered() {
    // An older inference may finish while capture is still unavailable.
    if (!failedStage || captureFailed) return;
    failedStage = null;
    send({type:"log", level:"info", text:"桌面画面读取已恢复。"});
  }
  async function consume() {
    if (!latest || running || foreground || !live()) return;
    const frame = latest;
    latest = null;
    if (frame.hash === (desktop ? sceneHash : lastHash)) return recovered();
    const job = running = new AbortController();
    try {
      const result = await vision.inspect(frame.jpeg, job.signal);
      if (job.signal.aborted || !live()) return;
      report(frame, result);
      if (desktop) {
        recovered();
        sceneHash = frame.hash;
        if (result.text) send({type:"scene", text:result.text});
      }
    } catch (e) {
      if (!job.signal.aborted && live()) {
        latest = null;
        backgroundError(e, "vision");
        if (!desktop) clearInterval(timer);
      }
    } finally {
      if (running === job) {
        running = null;
        if (latest) consume();
      }
    }
  }
  async function tick() {
    if (grabbing || !live()) return;
    const token = grabbing = {};
    try {
      const frame = await grab();
      if (grabbing === token && frame && live()) {
        captureFailed = false;
        count++;
        latest = frame;
        consume();
      }
    } catch (e) {
      if (grabbing === token && live()) backgroundError(e, "capture");
    } finally {
      if (grabbing === token) grabbing = null;
    }
  }
  return {
    invalidate,
    setEnabled(value) {
      if (closed || enabled === value) return;
      enabled = value;
      if (!enabled) invalidate();
      else if (timer) tick();
    },
    start() {
      if (timer || closed) return;
      timer = setInterval(tick, 200);
      tick();
    },
    close() {
      closed = true;
      clearInterval(timer);
      invalidate();
    },
    async plan(command, cancel, onDelta, context) {
      if (!enabled) throw new Error("看屏已暂停，请先恢复看屏");
      if (!live()) throw new Error("当前无法读取画面");
      cancel.throwIfAborted();
      grabbing = latest = null;
      running?.abort();
      foreground?.abort();
      const job = foreground = new AbortController();
      const signal = desktop ? AbortSignal.any([cancel, job.signal]) : cancel;
      function check() {
        signal.throwIfAborted();
        job.signal.throwIfAborted();
        if (!live()) throw new Error("当前无法读取画面");
      }
      try {
        const frame = await grab();
        check();
        if (!frame) throw new Error("页面正在变化，请稍后重试");
        const result = desktop
          ? await vision.plan(frame.jpeg, command, signal, (...args) => {
            if (foreground === job && !signal.aborted && live()) onDelta?.(...args);
          }, frame.state, ...(context ? [context] : []))
          : await vision.plan(frame.jpeg, command, signal, onDelta);
        check();
        report(frame, result);
        const response = {...result, state:frame.state};
        if (desktop && result.plan?.action === "click") {
          const patch = require("./tools.cjs").clickPatch(frame.jpeg, result.plan.value);
          response.preview = "data:image/jpeg;base64," + patch.toString("base64");
        }
        return response;
      } finally {
        if (foreground === job) {
          foreground = null;
          consume();
        }
      }
    },
  };
}

module.exports = {capture, createFrames};
