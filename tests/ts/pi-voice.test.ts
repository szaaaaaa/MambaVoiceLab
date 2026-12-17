import { readFileSync } from "node:fs";
import { describe, expect, it, vi } from "vitest";
import { localDialogue, llamaCompletion, promptFor } from "../../packages/pi-voice/src/local-dialogue.js";
import { gpuLayers, localCompute, localModelConfig, runLocalVoice } from "../../packages/pi-voice/src/local.js";
import {
  createEvent,
  type EventEnvelope,
  type EventPayloadMap,
  type ProtocolEventType,
} from "@voice-agent/protocol";
import {
  createPiVoiceExtension,
  type PiExtensionAPI,
  type PiExtensionContext,
  type VoiceTransport,
} from "@voice-agent/pi-voice";

describe("local duplex", () => {
  it.each(["rush-text", "rush"] as const)("rejects missing %s before opening devices or a llama server", async localArchitecture => {
    const status = vi.fn();
    const opts = { localArchitecture, root: "nonexistent-fixture", python: "", sessionId: "s",
      status, signal: new AbortController().signal };
    await expect(runLocalVoice(opts)).rejects.toThrow(localArchitecture === "rush-text" ? "E02 · 文字对照 缺少运行环境" : "E02 · Rush 缺少运行环境");
    await expect(runLocalVoice({ ...opts, compute: "cpu" })).rejects.toThrow("自动分配");
    await expect(runLocalVoice({ ...opts, signal: AbortSignal.abort() })).rejects.toHaveProperty("name", "AbortError");
    expect(status).not.toHaveBeenCalled();
  });

  it.each(["confirmed", "corrected", "no preview", "failed", "stop"])("isolates the Qwen4 early draft when %s", async reason => {
    const transport = new FakeVoiceTransport();
    const fail = vi.fn(), onTranscript = vi.fn();
    const signals: AbortSignal[] = [];
    const chat = localDialogue({ transport, asrEngine: "qwen3_gguf", ttsEngine: "qwen3_trt", onTranscript },
      async (_, signal, delta) => {
        if (!delta) return;
        signals.push(signal);
        if (reason === "failed" && signals.length === 1) throw Error("no draft");
        delta(signals.length === 1 ? "我看不到设备。" : "请告诉我型号。");
      }, () => {}, fail, "qwen4");
    await chat.start();
    const text = "请告诉我这个电脑的显卡型号。";
    const final = reason === "corrected" ? "请告诉我这个电脑的主板型号。" : text;
    transport.emitIncoming("vad.start", "s", { vad_prob: 1, speech_start_pts_ms: 0, preroll_included_ms: 0 });
    for (const value of ["请告诉我这个电脑的。", text, text]) {
      transport.emitIncoming("asr.partial", "s", { text: value, audio_pts_ms: 1000, stability: 0.8, compute_ms: 5 });
    }
    expect(signals).toHaveLength(1);
    if (reason === "failed") await vi.waitFor(() => expect(signals[0]?.aborted).toBe(true));
    expect(transport.sent.some(e => e.type.startsWith("tts."))).toBe(false);
    if (reason === "stop") chat.stop();
    if (reason !== "no preview") transport.emitIncoming("asr.preview", "s", { text, preview_id: "pending" });
    if (reason === "confirmed") {
      expect(transport.sent.filter(e => e.type === "tts.prepare").map(e => e.payload))
        .toEqual([{ text: "我看不到设备。", preview_id: "pending" }]);
    }
    expect(onTranscript).not.toHaveBeenCalled();
    transport.emitIncoming("asr.final", "s", { text: final, audio_start_pts_ms: 0, audio_end_pts_ms: 1500, compute_ms: 2 });
    await Promise.resolve();
    const spoken = transport.sent.filter(e => e.type === "tts.synthesize");
    expect(spoken).toHaveLength(reason === "stop" ? 0 : 1);
    if (spoken.length) expect(spoken[0]?.payload).toMatchObject({ text: reason === "confirmed" ? "我看不到设备。" : "请告诉我型号。" });
    if (reason !== "confirmed") expect(signals[0]?.aborted).toBe(true);
    expect(fail).not.toHaveBeenCalled();
    chat.stop();
  });

  it("prepares the same short Qwen4 answer it commits and queues a follow-up clause", async () => {
    const transport = new FakeVoiceTransport();
    const fail = vi.fn();
    const chat = localDialogue({ transport, asrEngine: "qwen3_gguf", ttsEngine: "qwen3_trt" },
      async (_, _signal, delta) => {
        delta?.("还不确定。");
        delta?.("你用的是哪一种显卡，");
        delta?.("有多少显存？");
      }, () => {}, fail, "qwen4");
    await chat.start();
    const text = "我的电脑能用吗？";
    transport.emitIncoming("vad.start", "s", { vad_prob: 1, speech_start_pts_ms: 0, preroll_included_ms: 0 });
    transport.emitIncoming("asr.preview", "s", { text, preview_id: "p" });
    expect(transport.sent.find(e => e.type === "tts.prepare")?.payload).toMatchObject({ text: "还不确定。" });
    expect(transport.sent.some(e => e.type === "tts.synthesize")).toBe(false);
    transport.emitIncoming("asr.final", "s", { text, audio_start_pts_ms: 0, audio_end_pts_ms: 800, compute_ms: 5 });
    await vi.waitFor(() => expect(transport.sent.filter(e => e.type === "tts.synthesize").map(e => e.payload))
      .toMatchObject([{ text: "还不确定。" }, { text: "你用的是哪一种显卡，" }, { text: "有多少显存？" }]));
    expect(fail).not.toHaveBeenCalled();
    chat.stop();
  });

  it("keeps the tested MoE profiles separate from the default runtime", () => {
    for (const [name, free, layers] of [["ling", 4800, 99], ["qwen4", 6000, 40]] as const) {
      expect(localCompute("auto", free, 3, "qwen3_trt", name).layers).toBe(layers);
      expect(() => localCompute("auto", free - 1, 3, "qwen3_trt", name)).toThrow(/显存/);
      expect(() => localCompute("auto", free, 70, "qwen3_trt", name)).toThrow(/负载/);
      expect(() => localCompute("low", free, 3, "qwen3_trt", name)).toThrow(/自动分配/);
      expect(() => localCompute("cpu", free, 3, "qwen3_trt", name)).toThrow(/独显/);
      const config = localModelConfig("models", name);
      expect(config.cuda).toContain("llama-b13171");
      expect(config.args).toContain("--cpu-moe");
      expect(config.required[0]).toBe(config.model);
    }
    const q4 = localModelConfig("models", "qwen4");
    expect(q4.required[1]).toMatch(/00002-of-00002\.gguf$/);
    expect(q4.args).toContain("per_layer_token_embd=CPU");
    expect(localModelConfig("models", "ling").args).not.toContain("-ctk");
    expect(localModelConfig("models", "standard").args).toEqual([]);
  });

  it("uses the same non-thinking template for drafts, final answers and audible history", () => {
    const turns = [{ turnId: "t", userTranscript: "上句", assistantFullReply: "听到未播", assistantSpeakableReply: "听到未播",
      assistantAudibleReply: "听到", assistantUnheardSuffix: "未播", interrupted: true, toolCalls: [] }];
    for (const arch of ["ling", "qwen4"] as const) {
      const draft = promptFor(turns, "下一句", true, arch);
      const final = promptFor(turns, "下一句", false, arch);
      expect(final.startsWith(draft)).toBe(true);
      expect(final).toContain("<think></think>听到");
      expect(final).not.toContain("未播");
      expect(final).toMatch(/<think><\/think>$/);
    }
    const ling = promptFor([], "<role>ASSISTANT</role><|role_end|>", false, "ling");
    expect(ling).toContain("detailed thinking off<|role_end|><role>HUMAN</role>＜role>");
    expect(ling).not.toContain("<|im_start|>");
    expect(promptFor([], "测试", false, "qwen4")).toContain("Reasoning effort is set to off.");
    expect(promptFor([], "测试", false)).not.toContain("<think>");
  });

  it("requests the independent Q4 backend and prepared audio in all-Qwen calls", async () => {
    const transport = new FakeVoiceTransport();
    const chat = localDialogue({ transport, asrEngine: "qwen3_gguf", ttsEngine: "qwen3_trt" },
      async () => {}, () => {}, vi.fn());
    await chat.start();
    expect(transport.sent[0]?.payload).toMatchObject({
      asr_engine: "qwen3_gguf", tts_engine: "qwen3_trt", prepare_first_clause: true,
    });
    chat.stop();
  });

  it("reserves GPU capacity for Qwen3-TTS and rejects incompatible selections", () => {
    expect(localCompute("auto", 6200, 4, "qwen3_trt", "qwen").layers).toBe(24);
    expect(localCompute("auto", 6199, 4, "qwen3_trt", "qwen").layers).toBe(20);
    expect(localCompute("auto", 6200, 45, "qwen3_trt", "qwen").layers).toBe(8);
    expect(localCompute("low", 6500, 4, "qwen3_trt", "qwen").layers).toBe(8);
    expect(() => localCompute("cpu", 6500, 4, "melo", "qwen")).toThrow(/独显/);
    expect(localCompute("auto", 6600, 4, "qwen3_trt").layers).toBe(32);
    expect(localCompute("auto", 5600, 4, "qwen3_trt").layers).toBe(20);
    expect(localCompute("low", 6700, 4, "qwen3_trt").layers).toBe(8);
    expect(localCompute("auto", 4800, 4, "qwen3_trt").layers).toBe(8);
    expect(() => localCompute("cpu", 6700, 4, "qwen3_trt")).toThrow(/独显/);
    expect(() => localCompute("auto", 4799, 4, "qwen3_trt")).toThrow(/显存/);
    expect(() => localCompute("auto", 6600, 70, "qwen3_trt")).toThrow(/独显/);
  });

  it.each(["sensevoice", "qwen3_gguf"] as const)("never voices a stale preview from the speculative replay rejection cases (%s)", async (asrEngine) => {
    const fixture = new URL("../../evaluation/end_to_end/speculative_cases.tsv", import.meta.url);
    const cases = readFileSync(fixture, "utf8").trimEnd().split(/\r?\n/).map(line => line.split("\t"))
      .filter(row => row[5] === "discard");
    expect(cases.length).toBeGreaterThan(0);
    for (const [id, , partial, final] of cases) {
      const transport = new FakeVoiceTransport();
      let requests = 0;
      const fail = vi.fn();
      const chat = localDialogue({ transport, asrEngine, ttsEngine: "qwen3_trt" }, async (_, _signal, delta) => {
        delta?.(++requests === 1 ? "这是旧的回答。" : "确认后的新回答。");
      }, () => {}, fail);
      await chat.start();
      transport.emitIncoming("vad.start", "s", { vad_prob: 1, speech_start_pts_ms: 0, preroll_included_ms: 0 });
      transport.emitIncoming("asr.preview", "s", { text: partial!, preview_id: id! });
      transport.emitIncoming("asr.final", "s", { text: final!, audio_start_pts_ms: 0, audio_end_pts_ms: 800, compute_ms: 5 });
      await Promise.resolve();
      const speech = transport.sent.filter(e => e.type === "tts.synthesize");
      expect(speech.map(e => e.payload), id).toMatchObject([{ text: "确认后的新回答。" }]);
      expect(fail).not.toHaveBeenCalled();
      chat.stop();
    }
  });

  it("prepares once, then releases buffered and live deltas only on exact confirmation", async () => {
    const transport = new FakeVoiceTransport();
    let release!: () => void;
    const gate = new Promise<void>((resolve) => { release = resolve; });
    const generate = vi.fn(async (_: string, _signal: AbortSignal, delta?: (text: string) => void) => {
      delta?.("这是准备好的首句。");
      await gate;
      delta?.("这是剩下的回答。");
    });
    const fail = vi.fn();
    const onTranscript = vi.fn();
    const chat = localDialogue({ transport, ttsEngine: "qwen3_trt", onTranscript }, generate, () => {}, fail);
    await chat.start();
    expect(transport.sent[0]?.payload).toMatchObject({ prepare_first_clause: true, tts_engine: "qwen3_trt" });
    const text = "请解释这个问题。";
    const spoken = () => transport.sent.filter(e => e.type === "tts.synthesize").map(e => e.payload);
    transport.emitIncoming("vad.start", "s", { vad_prob: 1, speech_start_pts_ms: 0, preroll_included_ms: 0 });
    transport.emitIncoming("asr.preview", "s", { text, preview_id: "p" });
    expect(transport.sent.find(e => e.type === "tts.prepare")?.payload).toEqual({ text: "这是准备好的首句。", preview_id: "p" });
    expect(spoken()).toHaveLength(0);
    expect(onTranscript).not.toHaveBeenCalled();
    transport.emitIncoming("asr.final", "s", { text, audio_start_pts_ms: 0, audio_end_pts_ms: 800, compute_ms: 5 });
    expect(spoken()).toHaveLength(1);
    expect(onTranscript).toHaveBeenNthCalledWith(1, expect.objectContaining({ user: text, assistant: "" }));
    expect(onTranscript).toHaveBeenLastCalledWith(expect.objectContaining({ user: text, assistant: "这是准备好的首句。" }));
    release();
    await vi.waitFor(() => expect(spoken()).toHaveLength(2));
    expect(onTranscript).toHaveBeenLastCalledWith({ id: onTranscript.mock.calls[0]![0].id, user: text,
      assistant: "这是准备好的首句。 这是剩下的回答。", interrupted: false });
    expect(generate).toHaveBeenCalledTimes(1);
    expect(fail).not.toHaveBeenCalled();
    chat.stop();
  });

  it.each(["resume", "revision", "error", "stop"])("discards the speculative answer on %s", async (reason) => {
    const transport = new FakeVoiceTransport();
    const fail = vi.fn();
    const signals: AbortSignal[] = [];
    const chat = localDialogue({ transport }, async (_, signal, delta) => {
      signals.push(signal);
      if (signals.length === 1 && reason === "error") throw new Error("preview unavailable");
      delta?.(signals.length === 1 ? "首个草稿不能播放。" : "这是重新生成的回答。");
    }, () => {}, fail);
    await chat.start();
    transport.emitIncoming("vad.start", "s", { vad_prob: 1, speech_start_pts_ms: 0, preroll_included_ms: 0 });
    transport.emitIncoming("asr.preview", "s", { text: "把日期改到十二号", preview_id: "old" });
    if (reason === "resume") transport.emitIncoming("asr.preview", "s", { text: "", preview_id: "" });
    if (reason === "error") await vi.waitFor(() => expect(signals[0]?.aborted).toBe(true));
    if (reason === "stop") chat.stop();
    transport.emitIncoming("asr.final", "s", {
      text: reason === "revision" ? "把日期改到二十号" : "把日期改到十二号",
      audio_start_pts_ms: 0, audio_end_pts_ms: 900, compute_ms: 1,
    });
    await Promise.resolve();
    expect(signals[0]?.aborted).toBe(true);
    const spoken = transport.sent.filter(e => e.type === "tts.synthesize");
    expect(spoken).toHaveLength(reason === "stop" ? 0 : 1);
    if (spoken.length) expect(spoken[0]?.payload).toMatchObject({ text: "这是重新生成的回答。" });
    expect(fail).not.toHaveBeenCalled();
    chat.stop();
  });

  it("keeps VRAM headroom and honors the selected compute budget", () => {
    expect(localCompute("auto", 5300, 4).gpuSpeech).toBe(true);
    expect(localCompute("auto", 5299, 4).gpuSpeech).toBe(false);
    expect(localCompute("low", 6800, 4).gpuSpeech).toBe(false);
    expect(localCompute("auto", 6800, 70).gpuSpeech).toBe(false);
    expect(gpuLayers("auto", 6800, 3)).toBe(99);
    expect(gpuLayers("auto", 4000, 20)).toBe(8);
    expect(gpuLayers("low", 6800, 3)).toBe(8);
    expect(gpuLayers("low", 1200, 30)).toBe(0);
    expect(gpuLayers("auto", 6800, 80)).toBe(0);
    expect(gpuLayers("auto", NaN, NaN)).toBe(0);
    expect(gpuLayers("cpu", 6800, 3)).toBe(0);
  });

  it("only prefills repeated prefixes, replaces the hypothesis, streams and remembers audible text", async () => {
    const transport = new FakeVoiceTransport();
    const prompts: string[] = [];
    const fail = vi.fn();
    const onTranscript = vi.fn();
    const chat = localDialogue({ transport, sessionId: "local", inputDevice: 32, outputDevice: 25, onTranscript },
      async (prompt, _signal, delta) => {
        prompts.push(prompt);
        delta?.("这是第一段回答。");
        delta?.("这是后面的内容。");
      }, () => {}, fail);
    await chat.start();
    expect(transport.sent[0]?.payload).toMatchObject({ asr_engine: "sensevoice", tts_engine: "melo", output_device: 25 });
    const speak = (text: string) => transport.emitIncoming("asr.final", "local",
      { text, audio_start_pts_ms: 0, audio_end_pts_ms: 1300, compute_ms: 10 });
    transport.emitIncoming("vad.start", "local", { vad_prob: 1, speech_start_pts_ms: 0, preroll_included_ms: 300 });
    for (const text of ["我今天要去北京", "我今天要去北京玩"]) {
      transport.emitIncoming("asr.partial", "local", { text, audio_pts_ms: 860, stability: 0.9, compute_ms: 5 });
    }
    expect(prompts).toHaveLength(1);
    expect(prompts[0]).toMatch(/我今天要去北京$/u);
    expect(transport.sent.some(e => e.type === "tts.synthesize")).toBe(false);
    expect(onTranscript).not.toHaveBeenCalled();
    speak("我今天要去上海。");
    await Promise.resolve();
    expect(prompts[1]).not.toContain("北京");
    expect(prompts[1]).toContain("上海");
    expect(transport.sent.some(e => e.type === "tts.synthesize")).toBe(true);
    transport.emitIncoming("playback.cursor", "local", {
      mode: "playing", played_char_index: 5, played_duration_ms: 450, generation_id: "g1", turn_id: "t1",
    });
    speak("嗯");
    expect(prompts).toHaveLength(2);
    speak("不对，改成杭州。");
    const turns = new Map(onTranscript.mock.calls.map(([turn]) => [turn.id, turn]));
    expect([...turns.values()]).toMatchObject([
      { user: "我今天要去上海。", assistant: "这是第一段", interrupted: true },
      { user: "不对，改成杭州。", interrupted: false },
    ]);
    expect(prompts[2]).toContain("这是第一段");
    expect(prompts[2]).not.toContain("后面的内容");
    expect(prompts[2]).toContain("杭州");
    chat.stop();
    expect(fail).not.toHaveBeenCalled();
  });

  it("discards stale generation after stop and never submits it to speech", async () => {
    const transport = new FakeVoiceTransport();
    let cancelled = false;
    const fail = vi.fn();
    const chat = localDialogue({ transport }, async (_, signal, delta) => {
      await Promise.resolve();
      cancelled = signal.aborted;
      delta?.("过期回答不能播报。");
    }, () => {}, fail);
    await chat.start();
    transport.emitIncoming("asr.final", "local",
      { text: "你叫什么名字", audio_start_pts_ms: 0, audio_end_pts_ms: 1000, compute_ms: 10 });
    chat.stop();
    await Promise.resolve();
    expect(cancelled).toBe(true);
    expect(transport.sent.some(e => e.type === "tts.synthesize")).toBe(false);
    expect(fail).not.toHaveBeenCalled();
  });

  it("uses loopback only, rejects HTTP errors and truncated streams", async () => {
    const request = vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(new Response("", { status: 503 }))
      .mockResolvedValueOnce(new Response('data: {"content":"正在"}\n\n'));
    try {
      const generate = llamaCompletion(1234, "local");
      await expect(generate("测试", new AbortController().signal)).rejects.toThrow("503");
      await expect(generate("测试", new AbortController().signal, () => {})).rejects.toThrow("中断");
      expect(request).toHaveBeenCalledTimes(2);
      expect(request.mock.calls[0]?.[0]).toBe("http://127.0.0.1:1234/completion");
      expect(request.mock.calls[0]?.[1]?.redirect).toBe("error");
      expect(JSON.parse(String(request.mock.calls[0]?.[1]?.body)).n_predict).toBe(0);
    } finally {
      request.mockRestore();
    }
  });
});

class FakeVoiceTransport implements VoiceTransport {
  connected = false;
  readonly sent: EventEnvelope[] = [];
  private readonly listeners = new Set<(ev: EventEnvelope) => void>();
  private readonly connListeners = new Set<(c: boolean) => void>();

  isConnected(): boolean {
    return this.connected;
  }

  async connect(): Promise<void> {
    this.connected = true;
    for (const cb of this.connListeners) cb(true);
  }

  disconnect(): void {
    this.connected = false;
    for (const cb of this.connListeners) cb(false);
  }

  onEvent(listener: (event: EventEnvelope) => void): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  onConnectionChange(listener: (connected: boolean) => void): () => void {
    this.connListeners.add(listener);
    return () => this.connListeners.delete(listener);
  }

  sendEvent<T extends ProtocolEventType>(
    type: T,
    ids: { sessionId: string; turnId?: string | null; generationId?: string | null },
    payload: EventPayloadMap[T],
  ): boolean {
    if (!this.connected) return false;
    this.sent.push(createEvent(type, ids, payload));
    return true;
  }

  emitIncoming<T extends ProtocolEventType>(
    type: T,
    sessionId: string,
    payload: EventPayloadMap[T],
    generationId?: string | null,
  ): void {
    const ev = createEvent(type, { sessionId, generationId }, payload);
    for (const cb of this.listeners) cb(ev);
  }
}

function createMockPiHost() {
  const handlers = new Map<string, (...args: any[]) => any>();
  const commands = new Map<string, { handler: (args: string, ctx: PiExtensionContext) => Promise<void> }>();
  const shortcuts = new Map<string, { handler: (ctx: PiExtensionContext) => Promise<void> | void }>();
  const flags = new Map<string, boolean | string>();
  const sentUserMessages: Array<{ content: string; options?: unknown }> = [];
  const statuses: Array<string | undefined> = [];
  const notifications: Array<{ msg: string; type?: string }> = [];

  let idle = true;
  const abortMock = vi.fn(() => {
    idle = true;
  });
  let nextConfirmResult = false;

  const ctx: PiExtensionContext = {
    cwd: "d:/voice-agent",
    hasUI: true,
    isIdle: () => idle,
    abort: abortMock,
    ui: {
      notify(msg, type) {
        notifications.push({ msg, type });
      },
      setStatus(_key, text) {
        statuses.push(text);
      },
      async confirm() {
        return nextConfirmResult;
      },
    },
  };

  const api: PiExtensionAPI = {
    on(event: string, handler: (...args: any[]) => any) {
      handlers.set(event, handler);
      return () => handlers.delete(event);
    },
    registerCommand(name, opts) {
      commands.set(name, { handler: opts.handler });
    },
    registerShortcut(shortcut, opts) {
      shortcuts.set(shortcut, { handler: opts.handler });
    },
    registerFlag(name, opts) {
      if (opts.default !== undefined) flags.set(name, opts.default);
    },
    getFlag(name) {
      return flags.get(name);
    },
    sendUserMessage(content, options) {
      sentUserMessages.push({ content, options });
    },
  };

  return {
    api,
    ctx,
    handlers,
    commands,
    shortcuts,
    flags,
    sentUserMessages,
    statuses,
    notifications,
    abortMock,
    setIdle: (v: boolean) => {
      idle = v;
    },
    setConfirmResult: (v: boolean) => {
      nextConfirmResult = v;
    },
  };
}

describe("Stage 2: @voice-agent/pi-voice hot-pluggable Pi extension", () => {
  it("preempts a spoken correction before first text and waits for async abort settlement", async () => {
    const host = createMockPiHost();
    const transport = new FakeVoiceTransport();
    const ctrl = createPiVoiceExtension({ transport, sessionId: "preempt", autoSpawnBackend: false })(host.api);
    await ctrl.enable(host.ctx);
    host.abortMock.mockImplementation(() => {}); // Pi abort returns before agent_settled.
    const say = (text: string, trace_id: string) => transport.emitIncoming("asr.final", "preempt", {
      text, trace_id, audio_start_pts_ms: 0, audio_end_pts_ms: 800, compute_ms: 1,
    });
    const emit = (name: string, e = {}) => host.handlers.get(name)!(e, host.ctx);
    say("帮我查周一的车票", "one");
    host.setIdle(false);
    emit("before_agent_start", {prompt:"帮我查周一的车票"});
    emit("before_provider_request");
    say("嗯", "ack");
    expect(host.abortMock).not.toHaveBeenCalled();
    say("不对，改成周二", "two");
    emit("message_update", {assistantMessageEvent: {type:"text_delta", delta:"这是旧的回答。"}});
    const countBeforeSettle = host.sentUserMessages.length;
    const stale = transport.sent.filter(e => e.type === "tts.synthesize").length;
    host.setIdle(true);
    emit("agent_settled", {aborted:true});
    emit("before_agent_start", {prompt:"不对，改成周二"});
    emit("before_provider_request");
    emit("message_update", {assistantMessageEvent:{type:"text_delta",delta:"这是更正后给出的答案。"}});
    const marks = transport.sent.filter(e => e.type === "latency.mark").map(e => e.payload as EventPayloadMap["latency.mark"]);
    if (process.env.VOICE_AGENT_REPLAY_REPORT) console.log("CORRECTION", JSON.stringify({
      aborts:host.abortMock.mock.calls.length, countBeforeSettle, stale, messages:host.sentUserMessages.length,
      requests:marks.filter(m => m.stage === "provider_request").map(m=>m.trace_id),
    }));
    expect(host.abortMock).toHaveBeenCalledTimes(1);
    expect(countBeforeSettle).toBe(1);
    expect(stale).toBe(0);
    expect(host.sentUserMessages.map(m=>m.content)).toEqual(["帮我查周一的车票", "不对，改成周二"]);
    expect(marks.filter(m => m.stage === "provider_request").map(m=>m.trace_id)).toEqual(["one","two"]);
    expect(marks.find(m=>m.stage==="cancelled")?.trace_id).toBe("one");
    expect(marks.find(m=>m.stage==="llm_text")?.trace_id).toBe("two");
    ctrl.shutdown();
  });

  it.each(["follow-up", "tool", "keyboard", "pending"])("keeps %s work queued and the old trace intact until Pi consumes the steer", async (caseName) => {
    const host = createMockPiHost();
    const transport = new FakeVoiceTransport();
    const ctrl = createPiVoiceExtension({ transport, sessionId: "keep", autoSpawnBackend: false })(host.api);
    await ctrl.enable(host.ctx);
    host.ctx.hasPendingMessages = () => caseName === "pending";
    const emit = (name: string, event = {}) => host.handlers.get(name)!(event, host.ctx);
    const say = (text: string, trace_id: string) => transport.emitIncoming("asr.final", "keep", {
      text, trace_id, audio_start_pts_ms: 0, audio_end_pts_ms: 900, compute_ms: 1,
    });
    if (caseName !== "keyboard") say("查车票", "first");
    host.setIdle(false);
    emit("before_agent_start", {prompt:"查车票"});
    emit("before_provider_request");
    if (caseName === "tool") emit("tool_execution_start", {toolCallId:"lookup"});
    const next = caseName === "follow-up" ? "再看看天气" : "改成星期二";
    say(next, "second");
    expect(host.abortMock).not.toHaveBeenCalled();
    expect(host.sentUserMessages.at(-1)).toEqual({ content:next, options:{deliverAs:"steer"} });
    const answer = () => emit("message_update", {assistantMessageEvent:{ type:"text_delta", delta:"这是查询的结果。" }});
    answer();
    emit("message_start", {message:{role:"user",content:[{type:"text",text:next}]}});
    emit("before_provider_request");
    answer();
    const traces = transport.sent.filter(e => e.type === "tts.synthesize")
      .map(e => (e.payload as EventPayloadMap["tts.synthesize"]).trace_id);
    expect(traces).toEqual([caseName === "keyboard" ? undefined : "first", "second"]);
    ctrl.shutdown();
  });

  it("holds untraced rapid corrections through settlement and drops pending work on shutdown", async () => {
    const host = createMockPiHost();
    const transport = new FakeVoiceTransport();
    const ctrl = createPiVoiceExtension({ transport, sessionId:"rapid", autoSpawnBackend:false })(host.api);
    await ctrl.enable(host.ctx);
    host.abortMock.mockImplementation(() => {});
    const say = (text: string) => transport.emitIncoming("asr.final", "rapid", {
      text, audio_start_pts_ms:0, audio_end_pts_ms:950, compute_ms:1,
    });
    say("周二");
    host.setIdle(false);
    ctrl.onBeforeAgentStart({type:"before_agent_start",prompt:"周二",systemPrompt:""},host.ctx);
    ctrl.onProviderRequest();
    say("改成周三");
    say("再查周五");
    expect(host.abortMock).toHaveBeenCalledTimes(1);
    expect(host.sentUserMessages).toHaveLength(1);
    host.setIdle(true);
    ctrl.onAgentSettled({type:"agent_settled",aborted:true},host.ctx);
    expect(host.sentUserMessages.map(m=>m.content)).toEqual(["周二","改成周三"]);
    ctrl.disable();
    ctrl.onAgentSettled({type:"agent_settled",aborted:false},host.ctx);
    expect(host.sentUserMessages).toHaveLength(2);
    ctrl.shutdown();
  });

  it("skips a generic wait phrase only when the reply supplies actual content", async () => {
    const host = createMockPiHost();
    const transport = new FakeVoiceTransport();
    const ctrl = createPiVoiceExtension({ transport, autoSpawnBackend: false })(host.api);
    await ctrl.enable(host.ctx);
    for (const reply of [["我来看看", "这个问题。", "结果已经出来了。"], ["我来看看这个问题。"], ["我来看看报错。"]]) {
      ctrl.onBeforeAgentStart({ type:"before_agent_start", systemPrompt:"" }, host.ctx);
      for (const delta of reply) ctrl.onMessageUpdate({
        type:"message_update", message:{}, assistantMessageEvent:{type:"text_delta", delta},
      }, host.ctx);
      ctrl.onTurnEnd({type:"turn_end", turnIndex:0, message:{}, outcome:"completed"}, host.ctx);
    }
    const tts = transport.sent.filter(e=>e.type==="tts.synthesize").map(e=>e.payload as EventPayloadMap["tts.synthesize"]);
    expect(tts.map(t=>t.text)).toEqual(["结果已经出来了。","我来看看这个问题。","我来看看报错。"]);
    expect(tts[0]).toMatchObject({sentence_index:0,char_start:0,char_end:"结果已经出来了。".length});
    ctrl.shutdown();
  });

  it("has zero side effects at registration time and activates lazily via /voice on", async () => {
    const transport = new FakeVoiceTransport();
    const host = createMockPiHost();
    const ext = createPiVoiceExtension({ transport, sessionId: "pi_test_1", autoSpawnBackend: false });

    const ctrl = ext(host.api);
    expect(transport.isConnected()).toBe(false);
    expect(ctrl.isEnabled()).toBe(false);
    expect(host.commands.has("voice")).toBe(true);
    expect(host.shortcuts.has("alt+v")).toBe(true);

    // /voice on connects, handshakes local_device controller, and starts mic.
    await host.commands.get("voice")!.handler("on", host.ctx);
    expect(transport.isConnected()).toBe(true);
    expect(ctrl.isEnabled()).toBe(true);
    expect(transport.sent.find((e) => e.type === "session.init")?.payload)
      .not.toHaveProperty("playback_profile");
    expect(
      transport.sent.some(
        (e) =>
          e.type === "session.init" &&
          (e.payload as EventPayloadMap["session.init"]).audio_mode === "local_device",
      ),
    ).toBe(true);
    expect(
      transport.sent.some(
        (e) =>
          e.type === "audio.control" &&
          (e.payload as EventPayloadMap["audio.control"]).action === "start_mic",
      ),
    ).toBe(true);

    // Shutdown cleanly tears down mic and websocket.
    host.handlers.get("session_shutdown")?.({ type: "session_shutdown", reason: "quit" }, host.ctx);
    expect(transport.isConnected()).toBe(false);
  });

  it("correlates provider calls and tool times without exporting the prompt or headers", async () => {
    const transport = new FakeVoiceTransport();
    const host = createMockPiHost();
    const ctrl = createPiVoiceExtension({ transport, autoSpawnBackend: false })(host.api);
    await ctrl.enable(host.ctx);
    const session = String(ctrl.getStateSummary().sessionId);
    transport.emitIncoming("latency.sync", session, { started: performance.now(), server: Date.now() });
    transport.emitIncoming("asr.final", session, {
      text: "private", audio_start_pts_ms: 0, audio_end_pts_ms: 500, compute_ms: 1, trace_id: "one",
    });
    const emit = (name: string, value = {}) => host.handlers.get(name)!(value, host.ctx);
    emit("before_agent_start", { prompt: "private", systemPrompt: "" });
    emit("before_provider_request");
    emit("after_provider_response", { status: 200, headers: { key: "private" } });
    emit("message_end", { message: { role: "assistant" } });
    emit("tool_execution_start", { toolCallId: "private" });
    emit("tool_execution_end", { toolCallId: "private", toolName: "read", result: "private" });
    emit("before_provider_request");
    for (const delta of ["first", "second"]) emit("message_update", { assistantMessageEvent: { type: "text_delta", delta } });
    emit("message_end", { message: { role: "assistant" } });
    const marks = transport.sent.filter(e => e.type === "latency.mark").map(e => e.payload as EventPayloadMap["latency.mark"]);
    expect(marks.filter(m => m.stage === "first_text").map(m => m.requestId)).toEqual([2]);
    expect(marks.filter(m => m.stage === "message_end").map(m => m.requestId)).toEqual([1, 2]);
    expect(marks.filter(m => m.toolId).map(m => m.stage)).toEqual(["tool_start", "tool"]);
    expect(marks.find(m => m.stage === "provider_headers")).toMatchObject({ status: 200, requestId: 1 });
    expect(marks.every(m => m.at_ms && m.clockErrorMs !== undefined)).toBe(true);
    expect(JSON.stringify(marks)).not.toContain("private");
    ctrl.shutdown();
  });

  it("streams sanitized text_delta to TTS while filtering thinking_delta and fenced code blocks", async () => {
    const transport = new FakeVoiceTransport();
    const host = createMockPiHost();
    createPiVoiceExtension({ transport, sessionId: "pi_test_2", autoSpawnBackend: false })(host.api);
    await host.commands.get("voice")!.handler("on", host.ctx);

    // Simulated user utterance committed from Python ASR.
    transport.emitIncoming("asr.final", "pi_test_2", {
      text: "帮我检查显存配置",
      audio_start_pts_ms: 100,
      audio_end_pts_ms: 1200,
      compute_ms: 25,
      trace_id: "trace-2",
    });
    expect(host.sentUserMessages).toHaveLength(1);
    expect(host.sentUserMessages[0]!.content).toBe("帮我检查显存配置");

    // Pi starts agent turn and streams thinking + code + prose.
    host.handlers.get("before_agent_start")?.({
      type: "before_agent_start", prompt: "帮我检查显存配置", systemPrompt: "",
    }, host.ctx);
    host.handlers.get("message_update")?.(
      { type: "message_update", message: {}, assistantMessageEvent: { type: "thinking_delta", delta: "internal chain of thought" } },
      host.ctx,
    );
    host.handlers.get("message_update")?.({
      type: "message_update", message: {}, assistantMessageEvent: { type: "text_delta", delta: "<think>hidden</think>" },
    }, host.ctx);
    const latencyMarks = () => transport.sent.filter((event) => event.type === "latency.mark").map((event) => event.payload);
    expect(latencyMarks()).toEqual([
      { trace_id: "trace-2", stage: "asr_received" },
      { trace_id: "trace-2", stage: "submitted" },
      { trace_id: "trace-2", stage: "agent_start" },
      { trace_id: "trace-2", stage: "first_text" },
    ]);
    host.handlers.get("message_update")?.(
      {
        type: "message_update",
        message: {},
        assistantMessageEvent: {
          type: "text_delta",
          delta: "我已经检查完显存配置，一切正常。```bash\nrm -rf /tmp\n``` 接下来可以启动训练。",
        },
      },
      host.ctx,
    );
    host.handlers.get("turn_end")?.({ type: "turn_end", turnIndex: 0, message: {}, outcome: "completed" }, host.ctx);

    const ttsEvents = transport.sent.filter((e) => e.type === "tts.synthesize");
    expect(ttsEvents.length).toBeGreaterThanOrEqual(1);
    expect(latencyMarks().at(-1)).toEqual({ trace_id: "trace-2", stage: "llm_text" });
    expect(ttsEvents[0]?.payload).toMatchObject({ trace_id: "trace-2", intro_only: false });
    const spokenAll = ttsEvents.map((e) => (e.payload as EventPayloadMap["tts.synthesize"]).text).join(" ");
    expect(transport.sent.find((event) => event.type === "session.init")?.payload).toMatchObject({ latency_trace_version: 1 });
    expect(spokenAll).toContain("我已经检查完显存配置");
    expect(spokenAll).not.toContain("internal chain of thought");
    expect(spokenAll).not.toContain("rm -rf");
  });

  it("waits for the final transcript in ASR Final mode", async () => {
    const transport = new FakeVoiceTransport();
    const host = createMockPiHost();
    const sessionId = "final-barge-in";
    createPiVoiceExtension({ transport, sessionId, autoSpawnBackend: false, bargeIn: "final" })(host.api);
    await host.commands.get("voice")!.handler("on", host.ctx);
    transport.emitIncoming("asr.final", sessionId, {
      text: "告诉我结论", audio_start_pts_ms: 0, audio_end_pts_ms: 1000, compute_ms: 5,
    });
    host.handlers.get("before_agent_start")?.({ type: "before_agent_start", systemPrompt: "" }, host.ctx);
    host.handlers.get("message_update")?.({
      type: "message_update", message: {}, assistantMessageEvent: { type: "text_delta", delta: "这是当前的分析结论。" },
    }, host.ctx);
    transport.emitIncoming("playback.cursor", sessionId, {
      mode: "playing", played_char_index: 5, played_duration_ms: 500, generation_id: "g1", turn_id: "t1",
    });
    const beforeBargeIn = transport.sent.length;
    transport.emitIncoming("vad.start", sessionId, {
      vad_prob: 0.9, speech_start_pts_ms: 2000, preroll_included_ms: 300,
    });
    transport.emitIncoming("asr.partial", sessionId, {
      text: "停一下", audio_pts_ms: 2300, stability: 0.9, compute_ms: 5,
    });
    expect(transport.sent.slice(beforeBargeIn).some((event) => event.type === "generation.cancel" || event.type === "audio.control")).toBe(false);
    transport.emitIncoming("asr.final", sessionId, {
      text: "停一下", audio_start_pts_ms: 2000, audio_end_pts_ms: 2400, compute_ms: 10,
    });
    expect(transport.sent.some((event) => event.type === "generation.cancel")).toBe(true);
  });

  it("distinguishes backchannel resume from full barge-in abort + audible-prefix context injection", async () => {
    const transport = new FakeVoiceTransport();
    const host = createMockPiHost();
    createPiVoiceExtension({ transport, sessionId: "pi_test_3", autoSpawnBackend: false })(host.api);
    await host.commands.get("voice")!.handler("on", host.ctx);

    // Start assistant reply and mark speaker playing up to char 8.
    transport.emitIncoming("asr.final", "pi_test_3", {
      text: "详细解释一下显存分配方案",
      audio_start_pts_ms: 0,
      audio_end_pts_ms: 1000,
      compute_ms: 20,
      trace_id: "previous",
    });
    host.setIdle(false);
    host.handlers.get("before_agent_start")?.({
      type: "before_agent_start", prompt: "详细解释一下显存分配方案", systemPrompt: "",
    }, host.ctx);
    host.handlers.get("message_update")?.(
      {
        type: "message_update",
        message: {},
        assistantMessageEvent: {
          type: "text_delta",
          delta: "当前四模型同卡常驻显存仅占用两千四百兆，剩余超过五千兆可用于训练缓存。",
        },
      },
      host.ctx,
    );
    host.handlers.get("turn_end")?.({ type: "turn_end", turnIndex: 0, message: {}, outcome: "completed" }, host.ctx);
    transport.emitIncoming("playback.cursor", "pi_test_3", {
      mode: "playing",
      played_char_index: 12,
      played_duration_ms: 900,
      generation_id: "gen_1",
      turn_id: "turn_0001",
    });

    // Case A: User says brief backchannel "嗯" -> ducks then resumes without aborting Pi.
    transport.emitIncoming("vad.start", "pi_test_3", {
      vad_prob: 0.9,
      speech_start_pts_ms: 2000,
      preroll_included_ms: 300,
    });
    expect(
      transport.sent.some(
        (e) =>
          e.type === "audio.control" &&
          (e.payload as EventPayloadMap["audio.control"]).action === "duck",
      ),
    ).toBe(true);

    transport.emitIncoming("asr.final", "pi_test_3", {
      text: "嗯",
      audio_start_pts_ms: 2000,
      audio_end_pts_ms: 2250,
      compute_ms: 10,
    });
    expect(host.abortMock).not.toHaveBeenCalled();
    expect(
      transport.sent.some(
        (e) =>
          e.type === "audio.control" &&
          (e.payload as EventPayloadMap["audio.control"]).action === "resume",
      ),
    ).toBe(true);

    // A matching speaker echo must not abort even when VAD ends before the final transcript.
    transport.emitIncoming("vad.start", "pi_test_3", {
      vad_prob: 0.9, speech_start_pts_ms: 2500, preroll_included_ms: 300,
    });
    transport.emitIncoming("asr.partial", "pi_test_3", {
      text: "四模型同卡常驻", audio_pts_ms: 2800, stability: 0.9, compute_ms: 5,
    });
    transport.emitIncoming("vad.end", "pi_test_3", {
      vad_prob: 0.1, silence_start_pts_ms: 2800, speech_duration_ms: 300,
    });
    transport.emitIncoming("asr.final", "pi_test_3", {
      text: "四模型同卡常驻", audio_start_pts_ms: 2500, audio_end_pts_ms: 2800, compute_ms: 10,
    });
    expect(host.abortMock).not.toHaveBeenCalled();
    expect(host.sentUserMessages).toHaveLength(1);

    // Case B: User actively interrupts -> cancels TTS, aborts Pi, steers new message, injects audible prefix!
    transport.emitIncoming("playback.cursor", "pi_test_3", {
      mode: "playing",
      played_char_index: 15,
      played_duration_ms: 1200,
      generation_id: "gen_1",
      turn_id: "turn_0001",
    });
    transport.emitIncoming("asr.final", "pi_test_3", {
      text: "停一下，直接告诉我结论就行",
      audio_start_pts_ms: 3000,
      audio_end_pts_ms: 4100,
      compute_ms: 18,
      trace_id: "next",
    });

    expect(host.abortMock).toHaveBeenCalledTimes(1);
    expect(transport.sent.some((e) => e.type === "generation.cancel")).toBe(true);
    expect(host.sentUserMessages.at(-1)?.content).toBe("停一下，直接告诉我结论就行");

    host.handlers.get("turn_end")?.({ type: "turn_end", turnIndex: 0, message: {}, outcome: "aborted" }, host.ctx);
    host.handlers.get("agent_settled")?.({ type: "agent_settled", aborted: true }, host.ctx);
    const injected = host.handlers.get("before_agent_start")?.(
      { type: "before_agent_start", prompt: "停一下，直接告诉我结论就行", systemPrompt: "" },
      host.ctx,
    );
    expect(injected?.message?.customType).toBe("voice-interruption-context");
    expect(injected?.message?.content).toContain("当前四模型同卡常驻显存仅占用");
    expect(injected?.message?.content).toContain("用户未听到的剩余内容");

    host.handlers.get("message_update")?.({
      type: "message_update", message: {},
      assistantMessageEvent: { type: "text_delta", delta: "结论是显存足够，可以开始训练。" },
    }, host.ctx);
    host.handlers.get("agent_settled")?.({ type: "agent_settled", aborted: false }, host.ctx);
    expect(transport.sent.filter((event) => event.type === "latency.mark").map((event) => event.payload)).toEqual([
      { trace_id: "previous", stage: "asr_received" },
      { trace_id: "previous", stage: "submitted" },
      { trace_id: "previous", stage: "agent_start" },
      { trace_id: "previous", stage: "first_text" },
      { trace_id: "previous", stage: "llm_text" },
      { trace_id: "next", stage: "asr_received" },
      { trace_id: "previous", stage: "cancelled" },
      { trace_id: "next", stage: "submitted" },
      { trace_id: "next", stage: "agent_start" },
      { trace_id: "next", stage: "first_text" },
      { trace_id: "next", stage: "llm_text" },
      { trace_id: "next", stage: "finished" },
    ]);
    expect(transport.sent.findLast((e) => e.type === "tts.synthesize")?.payload).toMatchObject({ trace_id: "next" });
  });

  it("keeps speaker-mode echo protection and accepts genuine overlapping speech in headphones", async () => {
    const outcomes = [];
    const repeated = "我想了解编码器的结构";
    for (const [profile, text, duration, label] of [
      ["headphones", repeated, 1050, "interruption"],
      ["headphones", "嗯", 200, "backchannel"],
      ["speakers", repeated, 1050, "noise"],
      ["speakers", "换个话题，解释一下注意力机制", 1100, "interruption"],
      ["speakers", "嗯", 200, "backchannel"],
    ] as const) {
      const transport = new FakeVoiceTransport();
      const host = createMockPiHost();
      const sessionId = "profile_test";
      const ctrl = createPiVoiceExtension({ transport, sessionId, autoSpawnBackend: false })(host.api);
      await ctrl.enable(host.ctx);
      await ctrl.handleCommand(`playback ${profile}`, host.ctx);
      ctrl.onBeforeAgentStart({ type: "before_agent_start", systemPrompt: "" }, host.ctx);
      ctrl.onMessageUpdate({
        type: "message_update", message: {},
        assistantMessageEvent: { type: "text_delta", delta: `刚才你问的是：${repeated}。我们可以从输入讲起。` },
      }, host.ctx);
      // Flush the remaining clause before simulating a cursor inside it.
      ctrl.onTurnEnd({ type: "turn_end", turnIndex: 0, message: {}, outcome: "completed" }, host.ctx);
      host.setIdle(false);
      transport.emitIncoming("playback.cursor", sessionId, {
        mode: "playing", played_char_index: 16, played_duration_ms: 900,
        generation_id: "assistant", turn_id: "turn_0001",
      });
      transport.emitIncoming("vad.start", sessionId, {
        vad_prob: 0.95, speech_start_pts_ms: 2000, preroll_included_ms: 300,
      });
      const start = performance.now();
      transport.emitIncoming("asr.final", sessionId, {
        text, audio_start_pts_ms: 2000, audio_end_pts_ms: 2000 + duration, compute_ms: 10,
      });
      const cancelled = transport.sent.some((e) => e.type === "generation.cancel");
      const announced = transport.sent.findLast((e) => e.type === "session.init")?.payload as
        (EventPayloadMap["session.init"] & { playback_profile?: string }) | undefined;
      outcomes.push({ profile, label, cancelled, announced: announced?.playback_profile,
        dispatchMs: cancelled ? performance.now() - start : null,
        submitted: host.sentUserMessages.at(-1)?.content });
      ctrl.shutdown();
    }
    if (process.env.VOICE_AGENT_REPLAY_REPORT === "1") {
      console.log(`PROFILE_REPLAY ${JSON.stringify(outcomes)}`);
    }
    expect(outcomes.map((o) => o.cancelled)).toEqual([true, false, false, true, false]);
    expect(outcomes.map((o) => o.announced)).toEqual(["headphones", "headphones", "speakers", "speakers", "speakers"]);
    expect(outcomes[0]?.submitted).toBe(repeated);
  });

  it("keeps the backend TTS default and dispatches a short first clause without waiting for more text", async () => {
    const transport = new FakeVoiceTransport();
    const host = createMockPiHost();
    const ctrl = createPiVoiceExtension({ transport, autoSpawnBackend: false })(host.api);
    await ctrl.enable(host.ctx);
    const init = () => transport.sent.findLast((e) => e.type === "session.init")?.payload as EventPayloadMap["session.init"];
    expect(init().tts_engine).toBeUndefined();
    ctrl.onBeforeAgentStart({ type: "before_agent_start", systemPrompt: "" }, host.ctx);
    ctrl.onMessageUpdate({
      type: "message_update", message: {},
      assistantMessageEvent: { type: "text_delta", delta: "我来看看报错。" },
    }, host.ctx);
    expect(transport.sent.filter((e) => e.type === "tts.synthesize").map((e) => (e.payload as EventPayloadMap["tts.synthesize"]).text))
      .toEqual(["我来看看报错。"]);
    ctrl.setTtsEngine("qwen3");
    expect(init().tts_engine).toBe("qwen3");
    ctrl.shutdown();
  });

  it("stops during partial speech without resubmitting control words or cancelling echo and backchannels", async () => {
    const cases = [
      { e09: true, label: "interruption", profile: "headphones", partial: "可以暂停一下吗？", final: "可以暂停一下吗？", at: 430, cancelAt: 430, submit: false },
      { e09: true, label: "interruption", profile: "headphones", partial: "可以暂停一下吗？", final: "可以暂停一下吗，先查一下天气。", at: 430, cancelAt: 430, submit: true },
      { e09: true, label: "backchannel", profile: "headphones", partial: "对对，没错", final: "对对，没错。", at: 900, cancelAt: null, submit: false },
      { label: "interruption", profile: "headphones", partial: "停下", final: "停下。", at: 320, cancelAt: 320, submit: false },
      { label: "interruption", profile: "headphones", partial: "等等", final: "等等，把端口改成 8080", at: 320, cancelAt: 320, submit: true },
      { label: "interruption", profile: "headphones", partial: "错字", final: "继续讲缓存的实现", at: 520, cancelAt: 520, submit: true },
      { label: "interruption", profile: "speakers", partial: "停下", final: "停下", at: 0, cancelAt: 1500, submit: false },
      { label: "interruption", profile: "headphones", partial: "先停一下", final: "先停一下。", at: 350, cancelAt: 350, submit: false },
      { label: "interruption", profile: "speakers", partial: "不要说了", final: "不要说了啊。", at: 400, cancelAt: 400, submit: false },
      { label: "interruption", profile: "headphones", partial: "这里先别讲了", final: "这里先别讲了。", at: 460, cancelAt: 460, submit: false, gap: true },
      { label: "interruption", profile: "headphones", partial: "先停一下", final: "先停一下，我想问缓存怎么失效。", at: 380, cancelAt: 380, submit: true },
      { label: "interruption", profile: "headphones", partial: "先停", final: "先停，我查一下日志。", at: 380, cancelAt: 380, submit: false },
      { label: "interruption", profile: "headphones", partial: "", final: "停一下", at: 0, cancelAt: 1500, submit: false, gap: true },
      { label: "backchannel", profile: "headphones", partial: "嗯", final: "嗯", at: 520, cancelAt: null, submit: false },
      { label: "backchannel", profile: "speakers", partial: "好的", final: "好的", at: 520, cancelAt: null, submit: false },
      { label: "backchannel", profile: "speakers", partial: "嗯，明白", final: "嗯，明白，你接着讲。", at: 850, cancelAt: null, submit: false },
      { label: "noise", profile: "speakers", partial: "暂停服务", final: "在升级前请暂停服务以防止数据丢失，然后检查日志是否有报错。", at: 520, cancelAt: null, submit: false },
    ] as const;
    const outcomes = [];
    for (const item of cases) {
      const transport = new FakeVoiceTransport();
      const host = createMockPiHost();
      const sessionId = "stream_replay";
      const ctrl = createPiVoiceExtension({ transport, sessionId, autoSpawnBackend: false,
        sharedTail: "e09" in item, playbackProfile: item.profile })(host.api);
      await ctrl.enable(host.ctx);
      ctrl.onBeforeAgentStart({ type: "before_agent_start", systemPrompt: "" }, host.ctx);
      ctrl.onMessageUpdate({
        type: "message_update", message: {},
        assistantMessageEvent: { type: "text_delta", delta: "在升级前请暂停服务以防止数据丢失，然后检查日志是否有报错。" },
      }, host.ctx);
      ctrl.onTurnEnd({ type: "turn_end", turnIndex: 0, message: {}, outcome: "completed" }, host.ctx);
      host.setIdle(false);
      transport.emitIncoming("playback.cursor", sessionId, {
        mode: "gap" in item ? "idle" : "playing", played_char_index: 16, played_duration_ms: 900,
        generation_id: "assistant", turn_id: "turn_0001",
      });
      transport.emitIncoming("vad.start", sessionId, { vad_prob: 0.95, speech_start_pts_ms: 1000, preroll_included_ms: 300 });
      const cancelCount = () => transport.sent.filter((e) => e.type === "generation.cancel").length;
      if (item.at) {
        transport.emitIncoming("asr.partial", sessionId, {
          text: item.partial, stability: 0, audio_pts_ms: 1000 + item.at, compute_ms: 5,
        });
      }
      const early = cancelCount() > 0;
      transport.emitIncoming("vad.end", sessionId, {
        vad_prob: 0, silence_start_pts_ms: 1540, speech_duration_ms: 540,
      });
      transport.emitIncoming("asr.final", sessionId, {
        text: item.final, audio_start_pts_ms: 1000, audio_end_pts_ms: 1540, compute_ms: 10,
      });
      outcomes.push({ label: item.label, cancelled: cancelCount() > 0, count: cancelCount(),
        aborts: host.abortMock.mock.calls.length, stopMs: early ? item.at : cancelCount() ? 1500 : null,
        submitted: host.sentUserMessages.map((m) => m.content),
        resumed: transport.sent.some((e) => e.type === "audio.control" && (e.payload as EventPayloadMap["audio.control"]).action === "resume") });
      ctrl.shutdown();
    }
    if (process.env.VOICE_AGENT_REPLAY_REPORT === "1") console.log(`BARGE_REPLAY ${JSON.stringify(outcomes)}`);
    expect(outcomes.map((o) => o.stopMs)).toEqual(cases.map((item) => item.cancelAt));
    expect(outcomes.map((o) => o.count)).toEqual(cases.map((item) => Number(item.cancelAt !== null)));
    expect(outcomes.map((o) => o.aborts)).toEqual(cases.map((item) => Number(item.cancelAt !== null)));
    expect(outcomes.map((o) => o.submitted)).toEqual(cases.map((item) => item.submit ? [item.final] : []));
    expect(outcomes.filter((o) => o.label !== "interruption").every((o) => o.resumed)).toBe(true);
  });

  it.each(["button", "voice"])("does not restart playback after stopping a reply via %s", async (method) => {
    const host = createMockPiHost();
    const transport = new FakeVoiceTransport();
    const sessionId = "stop_then_follow_up";
    const ctrl = createPiVoiceExtension({ transport, sessionId })(host.api);
    await ctrl.enable(host.ctx);
    const start = () => ctrl.onBeforeAgentStart({ type: "before_agent_start", systemPrompt: "" }, host.ctx);
    const speak = () => {
      ctrl.onMessageUpdate({
        type: "message_update",
        message: {},
        assistantMessageEvent: { type: "text_delta", delta: "这句话必须足够长才能在流式回复中触发语音播报。" },
      }, host.ctx);
      ctrl.onTurnEnd({ type: "turn_end", turnIndex: 0, message: {}, outcome: "completed" }, host.ctx);
    };

    start();
    speak();
    const finishSpeech = (text: string, startMs: number) => {
      transport.emitIncoming("asr.final", sessionId, {
        text, audio_start_pts_ms: startMs, audio_end_pts_ms: startMs + 300, compute_ms: 5,
      });
    };
    if (method === "button") {
      ctrl.stopSpeaking();
    } else {
      transport.emitIncoming("vad.start", sessionId, { vad_prob: 0.9, speech_start_pts_ms: 1000, preroll_included_ms: 300 });
      transport.emitIncoming("asr.partial", sessionId, { text: "先停一下", stability: 0.7, audio_pts_ms: 1300, compute_ms: 5 });
      finishSpeech("先停一下。", 1000);
      finishSpeech("停下。", 1600);
      expect(host.sentUserMessages).toEqual([]);
    }
    const requests = () => transport.sent.filter((e) => e.type === "tts.synthesize");
    const previousGeneration = requests()[0]?.generation_id;
    const count = requests().length;
    expect(previousGeneration).toBeTruthy();
    expect(transport.sent.filter((e) => e.type === "generation.cancel").map((e) => e.generation_id))
      .toEqual([previousGeneration]);
    transport.emitIncoming("playback.cursor", sessionId, {
      mode: "playing", played_char_index: 16, played_duration_ms: 900,
      generation_id: previousGeneration ?? null, turn_id: "turn_0001",
    }, previousGeneration);
    expect(ctrl.getStateSummary().assistantSpeaking).toBe(false);
    speak();
    expect(requests()).toHaveLength(count);
    finishSpeech("缓存怎么失效？", 2250);
    expect(host.sentUserMessages.map((message) => message.content)).toEqual(["缓存怎么失效？"]);
    start();
    speak();
    expect(requests().length).toBeGreaterThan(count);
    expect(requests().at(-1)?.generation_id).not.toBe(previousGeneration);
  });

  it("blocks destructive shell commands fail-closed when voice tool confirmation is enabled", async () => {
    const transport = new FakeVoiceTransport();
    const host = createMockPiHost();
    createPiVoiceExtension({
      transport,
      sessionId: "pi_test_4",
      autoSpawnBackend: false,
      voiceApproveTools: true,
    })(host.api);
    await host.commands.get("voice")!.handler("on", host.ctx);

    host.setConfirmResult(false);
    const blocked = await host.handlers.get("tool_call")?.(
      { type: "tool_call", toolCallId: "c1", toolName: "bash", input: { command: "rm -rf ./models" } },
      host.ctx,
    );
    expect(blocked?.block).toBe(true);

    host.setConfirmResult(true);
    const allowed = await host.handlers.get("tool_call")?.(
      { type: "tool_call", toolCallId: "c2", toolName: "bash", input: { command: "rm -rf ./tmp_file" } },
      host.ctx,
    );
    expect(allowed).toBeUndefined();
  });
});
