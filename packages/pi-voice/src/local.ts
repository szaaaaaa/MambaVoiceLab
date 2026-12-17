import { execFile, spawn, spawnSync, type ChildProcess } from "node:child_process";
import { randomUUID } from "node:crypto";
import { existsSync } from "node:fs";
import { createServer } from "node:net";
import { freemem } from "node:os";
import { delimiter, join } from "node:path";
import { createInterface } from "node:readline";
import { setTimeout as delay } from "node:timers/promises";
import { promisify } from "node:util";
import { llamaCompletion, localDialogue, localModels, warmDialogue, type LocalArchitecture } from "./local-dialogue.js";
import type { PiVoiceControllerOptions } from "./voice-session.js";

interface LocalVoiceOptions {
  root: string;
  python: string;
  sessionId: string;
  inputDevice?: number;
  outputDevice?: number;
  compute?: "auto" | "low" | "cpu";
  localArchitecture?: LocalArchitecture | "rush-text" | "rush";
  localTts?: "melo" | "qwen3_trt";
  signal: AbortSignal;
  status: (text: string) => void;
  onTranscript?: PiVoiceControllerOptions["onTranscript"];
}

// Conservative startup budgets for this 4B Q4 model. Never evict other applications.
export function gpuLayers(mode: LocalVoiceOptions["compute"], freeMiB: number, utilization: number) {
  if (mode === "cpu" || !(freeMiB >= 2300) || !(utilization < 70)) return 0;
  return mode === "low" || freeMiB < 4300 || utilization >= 45 ? 8 : 99;
}

export function localCompute(mode: LocalVoiceOptions["compute"], free: number, utilization: number,
                             tts: LocalVoiceOptions["localTts"] = "melo",
                             architecture: LocalArchitecture = "standard") {
  if (architecture === "ling" || architecture === "qwen4") {
    if (mode && mode !== "auto") throw new Error("MoE 对话请选自动分配，需要 NVIDIA 独显");
    const minimum = architecture === "ling" ? 4800 : 6000;
    if (!(free >= minimum) || !(utilization < 70)) {
      throw new Error(localModels[architecture] + " 需要至少 " + minimum + " MiB 空闲显存且独显负载低于 70%");
    }
    return { layers: architecture === "ling" ? 99 : 40, gpuSpeech: true };
  }
  if (tts === "qwen3_trt" || architecture === "qwen") {
    if (mode === "cpu") throw new Error("Qwen3-TTS 需要独显，请选择自动分配或使用 MeloTTS");
    if (!(free >= 4800) || !(utilization < 70)) {
      throw new Error("Qwen3-TTS 需要至少 4800 MiB 空闲显存且独显负载低于 70%，请释放独显或选 MeloTTS");
    }
    // The all-Qwen path shares the TensorRT Talker and also runs a Vulkan ASR worker.
    if (mode === "low" || free < 5600 || utilization >= 45) return { layers: 8, gpuSpeech: true };
    if (architecture === "qwen") return { layers: free < 6200 ? 20 : 24, gpuSpeech: true };
    return { layers: free < 6450 ? 20 : 32, gpuSpeech: true };
  }
  const layers = gpuLayers(mode, free, utilization);
  return { layers, gpuSpeech: layers === 99 && free >= 5300 };
}

async function chooseCompute(mode: LocalVoiceOptions["compute"], tts: LocalVoiceOptions["localTts"],
                             architecture: LocalArchitecture) {
  if (mode === "cpu") return localCompute(mode, 0, 0, tts, architecture);
  let stats: string;
  try {
    const { stdout } = await promisify(execFile)("nvidia-smi.exe", [
      "--id=0", "--query-gpu=memory.free,utilization.gpu", "--format=csv,noheader,nounits",
    ], { windowsHide: true, timeout: 2000 });
    stats = stdout;
  } catch {
    if (tts === "qwen3_trt") throw new Error("无法读取 NVIDIA 独显状态，请检查驱动或使用 MeloTTS");
    return localCompute(mode, 0, 0);
  }
  const [free, utilization] = stats.trim().split(",");
  return localCompute(mode, Number(free), Number(utilization), tts, architecture);
}

function freePort() {
  return new Promise<number>((resolve, reject) => {
    const server = createServer();
    server.on("error", reject);
    server.listen(0, "127.0.0.1", () => {
      const address = server.address();
      server.close(() => {
        if (address && typeof address !== "string") resolve(address.port);
        else reject(new Error("无法分配本地语音端口"));
      });
    });
  });
}

function terminate(child: ChildProcess) {
  if (!child.pid || child.exitCode !== null || child.signalCode !== null) return;
  if (process.platform === "win32" && spawnSync("taskkill.exe", ["/PID", String(child.pid), "/T", "/F"],
    { windowsHide: true, timeout: 3000, stdio: "ignore" }).status === 0) return;
  child.kill();
}

async function health(port: number, signal: AbortSignal, capture = false) {
  const deadline = Date.now() + (capture ? 10000 : 90000);
  while (Date.now() < deadline) {
    signal.throwIfAborted();
    try {
      const res = await fetch("http://127.0.0.1:" + port + "/health",
        { redirect: "error", signal: AbortSignal.any([signal, AbortSignal.timeout(1500)]) });
      const data = await res.json();
      if (res.ok && data.status === "ok" && (!capture || data.audio_capture_active)) return data;
    } catch {
      // Both services may refuse connections while loading.
    }
    await delay(150, undefined, { signal });
  }
  throw new Error(capture ? "麦克风未启动，请检查输入设备" : "本地模型启动超时，请检查权重和显存");
}

// Keep MoE weights on CPU. Only Qwen4 has the large SSD-backed n-gram table.
export function localModelConfig(dir: string, architecture: LocalArchitecture) {
  const ling = architecture === "ling";
  const qwen4 = architecture === "qwen4";
  const name = localModels[architecture];
  const folder = join(dir, name + "-GGUF");
  const shard = join(folder, "UD-IQ2_XXS", name + "-UD-IQ2_XXS-0000");
  const model = qwen4 ? shard + "1-of-00002.gguf"
    : join(ling ? folder : dir, name + "-Q4_K_M.gguf");
  const required = qwen4 ? [model, shard + "2-of-00002.gguf"] : [model];
  const cuda = join(dir, ling || qwen4 ? "llama-b13171" : "cuda13", "llama-server.exe");
  const args = ling || qwen4 ? ["--cpu-moe", "--no-repack", "--fit", "off", "--cache-ram", "0", "--reasoning", "off"] : [];
  if (qwen4) args.push("--load-mode", "mmap", "--lazy-mode", "on", "-ot", "per_layer_token_embd=CPU");
  if (qwen4 || architecture === "qwen") args.push("-ub", "128", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0");
  return { name, model, required, cuda, args };
}

// Both E02 inputs use the same isolated environment and local audio controller.
async function runExperiment(opts: LocalVoiceOptions, model: "rush-text" | "rush") {
  const { root, signal, inputDevice, outputDevice } = opts;
  signal.throwIfAborted();
  if (opts.compute && opts.compute !== "auto") throw new Error("E02 需要选择自动分配");
  const name = model === "rush-text" ? "E02 · 文字对照" : "E02 · Rush";
  const python = join(root, ".venv-rush", "Scripts", "python.exe");
  if (!existsSync(python)) throw new Error(name + " 缺少运行环境，请按 docs/live/research/E01_E02.md 准备");
  const args = ["-u", "-m", "inference.experiments.live", model];
  if (inputDevice !== undefined) args.push("--input", String(inputDevice));
  if (outputDevice !== undefined) args.push("--output", String(outputDevice));
  opts.status(name + " · 正在加载模型，再点一次可取消");
  const child = spawn(python, args, {
    cwd: root, windowsHide: true, stdio: ["pipe", "pipe", "ignore"],
    env: { ...process.env, PYTHONUTF8: "1", HF_HUB_OFFLINE: "1", TRANSFORMERS_OFFLINE: "1",
      HF_HOME: join(root, "models", "hf_cache"), HF_HUB_DISABLE_IMPLICIT_TOKEN: "1" },
  });
  const lines = createInterface({ input: child.stdout });
  const stop = () => terminate(child);
  process.once("exit", stop);
  signal.addEventListener("abort", stop, { once: true });
  try {
    await new Promise<void>((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error(name + " 加载超时，请检查权重和独显")), 120000);
      child.once("error", reject);
      child.once("close", code => {
        clearTimeout(timer);
        if (signal.aborted) resolve();
        else reject(new Error(name + " 已退出 (" + code + ")，请检查模型和设备"));
      });
      lines.on("line", line => {
        if (signal.aborted) return;
        try {
          const event = JSON.parse(line);
          if (typeof event.error === "string") return reject(new Error(name + " · " + event.error));
          if (typeof event.status === "string") {
            if (event.ready === true) clearTimeout(timer);
            opts.status(name + " · " + event.status);
          } else if (typeof event.id === "string" && typeof event.user === "string" &&
                     typeof event.assistant === "string" && typeof event.interrupted === "boolean") {
            opts.onTranscript?.(event);
          } else throw new Error("未知事件");
        } catch {
          reject(new Error(name + " 返回无效的通话事件"));
        }
      });
    });
  } finally {
    lines.close();
    signal.removeEventListener("abort", stop);
    process.off("exit", stop);
    stop();
  }
}

// Own both services for the lifetime of this call. No Pi provider or external URL is accepted.
export async function runLocalVoice(opts: LocalVoiceOptions) {
  const { root, python, signal, status } = opts;
  const dir = join(root, "models", "local-voice");
  const architecture = opts.localArchitecture ?? "standard";
  if (architecture === "rush-text" || architecture === "rush") return runExperiment(opts, architecture);
  const moe = architecture === "ling" || architecture === "qwen4";
  const { name, model, required, cuda, args } = localModelConfig(dir, architecture);
  for (const file of [...required, python]) {
    if (!existsSync(file)) throw new Error("本地对话缺少文件 " + file);
  }
  if (moe) {
    const minRam = architecture === "ling" ? 9 : 14;
    if (freemem() < minRam * 2 ** 30) throw new Error(name + " 建议至少留出 " + minRam + " GiB 空闲内存，请释放内存或选 4B");
  }
  const qwenSpeech = architecture !== "standard";
  const asrEngine = qwenSpeech ? "qwen3_gguf" : "sensevoice";
  if (qwenSpeech) {
    for (const file of [cuda, join(root, "models", "haru", "speech-0.12.0", "speech.exe"),
      join(root, "models", "asr", "speech-cpp", "Qwen3-ASR-0.6B-Q4_K.gguf")]) {
      if (!existsSync(file)) throw new Error(name + " 语音链路缺少文件 " + file);
    }
  }
  const localTts = qwenSpeech ? "qwen3_trt" : opts.localTts ?? "melo";
  const trt = localTts === "qwen3_trt";
  const [llm, speech, { layers, gpuSpeech }] = await Promise.all([
    freePort(), freePort(), chooseCompute(opts.compute, localTts, architecture),
  ]);
  const useCuda = layers > 0 && existsSync(cuda);
  const server = useCuda ? cuda : join(dir, "llama", "llama-server.exe");
  if (!existsSync(server)) throw new Error("本地对话缺少文件 " + server);
  const asrDevice = layers > 8 ? "Vulkan0" : "cpu";
  // With ASR on Vulkan the CPU can spend more threads on the LLM's remaining layers.
  const gpuAsr = qwenSpeech && asrDevice === "Vulkan0";
  const labelForDevice = moe ? name + " · CPU 专家 · GPU 识别与合成" : qwenSpeech ? `全 Qwen · 识别 ${asrDevice === "cpu" ? "CPU" : "GPU"} · 对话 ${layers} 层上卡`
    : trt ? `CPU + GPU（${layers} 层） · Qwen3-TTS`
    : layers === 0 ? "CPU" : layers === 8 ? "CPU + GPU 省显存" : "GPU";
  signal.throwIfAborted();
  const key = randomUUID();
  const lifetime = new AbortController();
  const running = AbortSignal.any([signal, lifetime.signal]);
  const fail = (error: Error) => lifetime.abort(error);
  const children: ChildProcess[] = [];
  let chat: ReturnType<typeof localDialogue> | undefined;
  function launch(name: string, file: string, args: string[], env = process.env) {
    const child = spawn(file, args, { cwd: root, env, windowsHide: true, stdio: "ignore" });
    children.push(child);
    child.once("error", fail);
    child.once("exit", (code) => {
      if (!running.aborted) fail(new Error(name + " 已退出，退出码 " + code + "，请检查模型文件和设备"));
    });
  }
  const cleanup = () => {
    chat?.stop();
    for (const child of children.splice(0)) terminate(child);
  };
  process.once("exit", cleanup);
  running.addEventListener("abort", cleanup, { once: true });
  try {
    launch(name, server, ["-m", model, "--host", "127.0.0.1", "--port", String(llm), "--api-key", key,
      "--no-webui", "--no-warmup", "--poll", "0", "-np", "1", "-c", "4096",
      "-t", gpuAsr ? "6" : "4", "-tb", gpuAsr ? "8" : "4", "-ngl", String(layers),
      ...args,
      "--device", layers ? process.env.VOICE_AGENT_LLAMA_DEVICE || (useCuda ? "CUDA0" : "Vulkan0") : "none"],
      moe ? { ...process.env, PATH: join(dir, "cuda13") + delimiter + (process.env.PATH ?? "") } : process.env);
    launch("VoiceAgent", python, ["-m", "uvicorn", "inference.server:app", "--host", "127.0.0.1",
      "--port", String(speech), "--no-access-log"], {
      ...process.env, HF_HOME: join(root, "models", "hf_cache"), HF_HUB_OFFLINE: "1",
      VOICE_AGENT_DISABLE_PI_CLI: "1", VOICE_AGENT_LOAD_HEAVY_MODELS: "1", VOICE_AGENT_PRELOAD_HEAVY_MODELS: "0",
      VOICE_AGENT_LOCAL_MELO_CUDA: !trt && useCuda && gpuSpeech ? "1" : "0",
      VOICE_AGENT_LOCAL_QWEN_TTS: trt ? "1" : "0",
      VOICE_AGENT_SHARED_TALKER: qwenSpeech ? "1" : "0",
      VOICE_AGENT_TRIM_FOLLOWUP: architecture === "qwen4" ? "1" : "0",
      VOICE_AGENT_SHARED_TAIL: architecture === "qwen4" && process.env.VOICE_AGENT_SHARED_TAIL === "1" ? "1" : "0",
      VOICE_AGENT_QWEN4_FAST_START: architecture === "qwen4" && process.env.VOICE_AGENT_QWEN4_FAST_START === "1" ? "1" : "0",
      ...(qwenSpeech && { VOICE_AGENT_QWEN_ASR_DEVICE: asrDevice }),
      VOICE_AGENT_SENSEVOICE_INT8: "1", VOICE_AGENT_ASR_ENGINE: asrEngine, VOICE_AGENT_DEFAULT_TTS_ENGINE: localTts,
    });
    const complete = llamaCompletion(llm, key, architecture);
    const [, info] = await Promise.all([
      health(llm, running).then(() => warmDialogue(complete, running, architecture)), health(speech, running),
    ]);
    const asr = info.models?.asr;
    if (asr?.engine !== asrEngine || (qwenSpeech ? asr.backend !== "speech.cpp:q4_k_" + asrDevice.toLowerCase()
      : !asr.backend?.startsWith("sherpa-onnx:"))) {
      throw new Error(qwenSpeech ? "Qwen3-ASR 加载失败，请检查 Q4_K 权重和推理设备" : "本地 SenseVoice 加载失败，请检查 ONNX 权重");
    }
    if (info.models?.tts?.backend !== (trt ? "qwen3-tts-tensorrt" : "sherpa-onnx-melo")
      || (qwenSpeech && info.models.tts.shared_talker !== true)) {
      throw new Error(trt ? "Qwen3-TTS 加载失败，请检查 TensorRT 引擎与显存，或选 MeloTTS" : "MeloTTS 加载失败，请检查 ONNX 权重");
    }
    const base = "127.0.0.1:" + speech;
    let ready = false;
    let label = "正在倾听";
    running.throwIfAborted();
    chat = localDialogue({ sessionId: opts.sessionId, inputDevice: opts.inputDevice, outputDevice: opts.outputDevice, asrEngine, ttsEngine: localTts,
      onTranscript: opts.onTranscript, apiBase: "http://" + base, wsUrl: "ws://" + base + "/ws/v1/voice" }, complete,
      (text) => {
        if (label === text) return;
        label = text;
        if (ready) status(labelForDevice + " · " + text);
      }, fail, architecture);
    if (!(await chat.start())) throw new Error("本地语音连接失败");
    await health(speech, running, true);
    running.throwIfAborted();
    ready = true;
    status(labelForDevice + " · " + label);
    if (!running.aborted) await new Promise<void>((resolve) => running.addEventListener("abort", () => resolve(), { once: true }));
    running.throwIfAborted();
  } catch (error) {
    if (signal.aborted) return;
    const cause = running.aborted ? running.reason : error;
    if (cause instanceof Error && cause.name === "TimeoutError") {
      throw new Error("本地对话推理超时，请检查电脑负载或切换本地推理模式");
    }
    throw cause;
  } finally {
    process.off("exit", cleanup);
    lifetime.abort();
  }
}
