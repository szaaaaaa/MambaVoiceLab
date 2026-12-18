const subprocess = require("node:child_process");
const path = require("node:path");
const { createInterface } = require("node:readline");

function startASR(root, onError = () => {}) {
  const child = subprocess.spawn(path.join(root, ".venv", "Scripts", "python.exe"), [
    "-u", path.join(__dirname, "asr.py"),
  ], {
    cwd: root, windowsHide: true, stdio: ["pipe", "pipe", "ignore"],
    env: { ...process.env, PYTHONPATH: root, PYTHONUTF8: "1", HF_HUB_OFFLINE: "1", TRANSFORMERS_OFFLINE: "1" },
  });
  const startup = Promise.withResolvers();
  // Shutdown can happen before the first caller awaits readiness.
  startup.promise.catch(() => {});
  let started = false;
  let closed = false;
  let pending;
  let timer = setTimeout(() => stop(new Error("Qwen3-ASR 启动超时")), 140_000);

  function killTree() {
    if (!child.pid || child.exitCode !== null || child.signalCode !== null) return;
    const result = subprocess.spawnSync("taskkill.exe", ["/PID", String(child.pid), "/T", "/F"], {
      windowsHide: true, stdio: "ignore", timeout: 3000,
    });
    if (result.status !== 0) child.kill();
  }

  function stop(error) {
    if (closed) return;
    closed = true;
    clearTimeout(timer);
    const reason = error || new Error("Qwen3-ASR 已关闭");
    startup.reject(reason);
    pending?.reject(reason);
    if (error || !started || pending) {
      killTree();
    } else {
      child.stdin.end();
      timer = setTimeout(killTree, 3000);
    }
    if (error) onError(error);
  }

  child.on("error", stop);
  child.stdin.on("error", stop);
  child.stdout.on("error", stop);
  child.on("close", (code) => {
    clearTimeout(timer);
    stop(new Error(`Qwen3-ASR 意外退出（${code}）`));
  });
  const lines = createInterface({ input: child.stdout });
  lines.on("error", stop);
  lines.on("line", (line) => {
    if (closed) return;
    clearTimeout(timer);
    try {
      const msg = JSON.parse(line);
      if (msg.error) throw new Error(msg.error);
      if (!started && msg.ready === true) {
        started = true;
        startup.resolve();
      } else if (pending && typeof msg.text === "string") {
        pending.resolve(msg.text);
        pending = undefined;
      } else {
        throw new Error("Qwen3-ASR 响应格式错误");
      }
    } catch (error) {
      stop(error);
    }
  });

  async function transcribe(pcm) {
    if (!Buffer.isBuffer(pcm) || !pcm.length || pcm.length % 2 || pcm.length > 16000 * 2 * 10) {
      throw new Error("需要 10 秒以内的单声道 16 kHz PCM16 音频");
    }
    await startup.promise;
    if (closed) throw new Error("Qwen3-ASR 已关闭");
    if (pending) throw new Error("Qwen3-ASR 正在识别");
    pending = Promise.withResolvers();
    timer = setTimeout(() => stop(new Error("Qwen3-ASR 识别超时")), 20_000);
    child.stdin.write(pcm.toString("base64") + "\n");
    return pending.promise;
  }

  return { ready: startup.promise, transcribe, close: () => stop() };
}

module.exports = { startASR };
