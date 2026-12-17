/**
 * Stateful full-duplex voice controller bridging Pi Coding Agent hooks with the
 * local Python VoiceAgent speech kernel (`ws://127.0.0.1:8765/ws/v1/voice`).
 */

import { spawn, type ChildProcess } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  GenerationTracker,
  type EventEnvelope,
  type EventPayloadMap,
  type PlaybackProfile,
  type ProtocolEventType,
} from "@voice-agent/protocol";
import { SentenceBuffer, SpeechWsClient } from "@voice-agent/speech";
import {
  HybridTurnManager,
  isPureStopCommand,
  hasInterruptCue,
  PlaybackAwareHistory,
  type TurnContextSnapshot,
  type TurnStrategy,
} from "@voice-agent/interaction";
import { MetricsCollector } from "@voice-agent/metrics";

import type {
  PiAgentSettledEvent,
  PiBeforeAgentStartEvent,
  PiBeforeAgentStartResult,
  PiExtensionAPI,
  PiExtensionContext,
  PiMessageUpdateEvent,
  PiToolCallEvent,
  PiToolCallResult,
  PiToolExecutionEndEvent,
  PiTurnEndEvent,
} from "./pi-host-types.js";

export type VoiceInputMode = "handsfree" | "ptt";
export type VoiceAsrEngine = "qwen3_asr" | "qwen3_gguf" | "whisper_turbo" | "sensevoice" | "whisper_base" | "x_asr";
export type VoiceTtsEngine = "melo" | "qwen3" | "qwen3_trt" | "cosyvoice3" | "fast";

export interface VoiceTransport {
  isConnected(): boolean;
  connect(): Promise<void>;
  disconnect(): void;
  onEvent(listener: (event: EventEnvelope) => void): () => void;
  onConnectionChange(listener: (connected: boolean) => void): () => void;
  sendEvent<T extends ProtocolEventType>(
    type: T,
    ids: { sessionId: string; turnId?: string | null; generationId?: string | null },
    payload: EventPayloadMap[T],
  ): boolean;
}

export interface PiVoiceControllerOptions {
  sharedTail?: boolean;
  wsUrl?: string;
  apiBase?: string;
  sessionId?: string;
  autoSpawnBackend?: boolean;
  turnStrategy?: TurnStrategy;
  inputDevice?: number;
  outputDevice?: number;
  bargeIn?: "partial" | "final";
  asrEngine?: VoiceAsrEngine;
  ttsEngine?: VoiceTtsEngine;
  playbackProfile?: PlaybackProfile;
  speakerProfile?: string;
  voiceApproveTools?: boolean;
  transport?: VoiceTransport;
  createSpeechBuffer?: () => SentenceBuffer;
  onPartial?: (text: string) => void;
  onPreview?: (text: string, prepare: (clause: string) => void) => void;
  onTranscript?: (turn: { id: string; user: string; assistant: string; interrupted: boolean }) => void;
}

const DESTRUCTIVE_SHELL_PATTERNS = [
  /\brm\s+-[^\n]*[rf]/i,
  /\bremove-item\b[^\n]*-recurse/i,
  /\bdel\s+\/[fsq]/i,
  /\bgit\s+reset\s+--hard/i,
  /\bgit\s+clean\s+-[^\n]*f/i,
  /\bformat\s+[a-z]:/i,
  /\bshutdown\b/i,
];

function isHighRiskToolCall(event: PiToolCallEvent): { risky: boolean; summary: string } {
  if (event.toolName === "bash" || event.toolName === "powershell") {
    const cmd = String(event.input.command ?? "");
    if (DESTRUCTIVE_SHELL_PATTERNS.some((rx) => rx.test(cmd))) {
      return { risky: true, summary: `${event.toolName}: ${cmd.slice(0, 140)}` };
    }
  }
  return { risky: false, summary: "" };
}

function resolveRepoRoot(): string {
  const here = path.dirname(fileURLToPath(import.meta.url));
  return path.resolve(here, "../../..");
}

type VoicePrompt = { transcript: string; traceId?: string; at: number };

export function speechBuffer() {
  return new SentenceBuffer({ firstClauseMinChars: 6, sentenceMinChars: 22, skipWaitPreamble: true });
}

export class PiVoiceSessionController {
  private readonly pi: Pick<PiExtensionAPI, "sendUserMessage">;
  private readonly onPartial?: (text: string) => void;
  private readonly onPreview?: PiVoiceControllerOptions["onPreview"];
  private readonly onTranscript?: PiVoiceControllerOptions["onTranscript"];
  private readonly wsUrl: string;
  private readonly apiBase: string;
  private readonly autoSpawnBackend: boolean;
  private readonly transport: VoiceTransport;
  private readonly tracker: GenerationTracker;
  private readonly sentenceBuffer: SentenceBuffer;
  private readonly turnManager: HybridTurnManager;
  readonly history: PlaybackAwareHistory;
  readonly metrics: MetricsCollector;

  private ctx: PiExtensionContext | null = null;
  private backendProc: ChildProcess | null = null;
  private unsubEvents: (() => void) | null = null;
  private unsubConn: (() => void) | null = null;

  private enabled = false;
  private mode: VoiceInputMode = "handsfree";
  private pttActive = false;
  private asrEngine?: VoiceAsrEngine;
  private ttsEngine?: VoiceTtsEngine;
  private bargeIn: "partial" | "final";
  private playbackProfile?: PlaybackProfile;
  private speakerProfile: string;
  private voiceApproveTools: boolean;

  private inSpeech = false;
  private echoReference: string | undefined;
  private speechMutedForReply = false;
  private speechStartPtsMs: number | undefined;
  private bargeInTriggeredForCurrentSpeech = false;

  private assistantSpeaking = false;
  private assistantDucked = false;
  private playbackCharIndex = 0;
  private activeAssistantRaw = "";
  private activeAssistantSpeakable = "";
  private activeGeneration: ReturnType<GenerationTracker["startGeneration"]> | null = null;
  private pendingInterruption: TurnContextSnapshot | null = null;
  private bargeInAwaitingNewUtterance = false;
  private lastSubmittedText = "";
  private lastSubmittedAtMs = 0;
  private pendingPrompt?: VoicePrompt;
  private readonly steering: VoicePrompt[] = [];
  private readonly afterAbort: VoicePrompt[] = [];
  private awaitingFirstReply = false;
  private latencyTraceId?: string;
  private latencyTextMarked = false;
  private requestId = 0;
  private firstTextSeen = false;
  private toolIds = new Map<string, number>();
  private clock?: { offset: number; error: number };
  private probes = 0;

  private readonly inputDevice?: number;
  private readonly outputDevice?: number;

  constructor(pi: Pick<PiExtensionAPI, "sendUserMessage">, options: PiVoiceControllerOptions = {}) {
    this.pi = pi;
    this.onPartial = options.onPartial;
    this.onPreview = options.onPreview;
    this.onTranscript = options.onTranscript;
    const host = process.env.VOICE_AGENT_WS_HOST || "127.0.0.1";
    const port = process.env.VOICE_AGENT_WS_PORT || "8765";
    this.wsUrl = options.wsUrl ?? `ws://${host}:${port}/ws/v1/voice`;
    this.apiBase = options.apiBase ?? `http://${host}:${port}`;
    this.autoSpawnBackend =
      options.autoSpawnBackend ?? process.env.VOICE_AGENT_SKIP_BACKEND_SPAWN !== "1";

    this.asrEngine = options.asrEngine;
    this.ttsEngine = options.ttsEngine;
    this.bargeIn = options.bargeIn ?? "partial";
    this.playbackProfile = options.playbackProfile;
    this.speakerProfile = options.speakerProfile ?? "default";
    this.voiceApproveTools = options.voiceApproveTools ?? false;

    const sessionId = options.sessionId ?? `pi_voice_${Date.now().toString(36)}`;
    this.tracker = new GenerationTracker(sessionId);
    this.sentenceBuffer = (options.createSpeechBuffer ?? speechBuffer)();
    this.inputDevice = options.inputDevice;
    this.outputDevice = options.outputDevice;
    this.turnManager = new HybridTurnManager({ strategy: options.turnStrategy ?? "hybrid", sharedTail: options.sharedTail });
    this.history = new PlaybackAwareHistory();
    this.metrics = new MetricsCollector();

    this.transport = options.transport ?? new SpeechWsClient({ url: this.wsUrl });
    this.unsubEvents = this.transport.onEvent((ev) => this.handleBackendEvent(ev));
    this.unsubConn = this.transport.onConnectionChange((connected) => {
      if (!connected && this.enabled) {
        this.updateStatus("⚠ 语音内核重连中");
      } else if (connected && this.enabled) {
        this.sendSessionInit();
        this.refreshStatus();
      }
    });
  }

  setContext(ctx: PiExtensionContext): void {
    this.ctx = ctx;
  }

  isEnabled(): boolean {
    return this.enabled;
  }

  getStateSummary(): Record<string, unknown> {
    const perf = this.metrics.summarize();
    return {
      enabled: this.enabled,
      connected: this.transport.isConnected(),
      mode: this.mode,
      asrEngine: this.asrEngine ?? "auto",
      ttsEngine: this.ttsEngine ?? "auto",
      playbackProfile: this.playbackProfile ?? "auto",
      speakerProfile: this.speakerProfile,
      turnStrategy: this.turnManager.getStrategy(),
      voiceApproveTools: this.voiceApproveTools,
      assistantSpeaking: this.assistantSpeaking,
      playbackCharIndex: this.playbackCharIndex,
      e2eP50Ms: perf.e2eAudibleLatencyMs.p50,
    };
  }

  async enable(ctx: PiExtensionContext, mode?: VoiceInputMode): Promise<boolean> {
    this.ctx = ctx;
    if (mode) this.mode = mode;

    if (!this.transport.isConnected()) {
      const ok = await this.ensureBackendAndConnect();
      if (!ok) {
        ctx.ui.notify(
          `VoiceAgent 本地内核 (${this.wsUrl}) 未连接，请先启动 inference.server。`,
          "error",
        );
        this.updateStatus(undefined);
        return false;
      }
    }

    this.enabled = true;
    this.sendSessionInit();
    if (this.mode === "handsfree") {
      this.sendAudioControl("start_mic");
    } else {
      this.pttActive = false;
      this.sendAudioControl("stop_mic");
    }
    this.refreshStatus();
    return true;
  }

  disable(ctx?: PiExtensionContext): void {
    if (ctx) this.ctx = ctx;
    if (!this.enabled && !this.transport.isConnected()) {
      this.updateStatus(undefined);
      return;
    }
    this.enabled = false;
    this.pttActive = false;
    this.pendingPrompt = undefined;
    this.steering.length = this.afterAbort.length = 0;
    this.pendingInterruption = null;
    this.bargeInAwaitingNewUtterance = false;
    this.clearCurrentSpeech();
    this.cancelActiveSpeech("voice_disabled");
    this.sendAudioControl("stop_mic");
    this.updateStatus(undefined);
  }

  async toggleShortcut(ctx: PiExtensionContext): Promise<void> {
    this.ctx = ctx;
    if (!this.enabled) {
      await this.enable(ctx);
      return;
    }
    if (this.mode === "ptt") {
      this.pttActive = !this.pttActive;
      this.sendAudioControl(this.pttActive ? "ptt_down" : "ptt_up");
      this.refreshStatus();
      return;
    }
    this.disable(ctx);
  }

  setMode(mode: VoiceInputMode): void {
    this.mode = mode;
    if (!this.enabled) return;
    if (mode === "handsfree") {
      this.pttActive = false;
      this.sendAudioControl("start_mic");
    } else {
      this.pttActive = false;
      this.sendAudioControl("stop_mic");
    }
    this.refreshStatus();
  }

  setAsrEngine(engine: VoiceAsrEngine): void {
    this.asrEngine = engine;
    if (this.transport.isConnected()) {
      this.sendSessionInit();
    }
    this.refreshStatus();
  }

  setTtsEngine(engine: VoiceTtsEngine): void {
    this.ttsEngine = engine;
    if (this.transport.isConnected()) {
      this.sendSessionInit();
    }
    this.refreshStatus();
  }

  setPlaybackProfile(profile: PlaybackProfile): void {
    this.playbackProfile = profile;
    if (this.enabled && this.transport.isConnected()) this.sendSessionInit();
  }

  setTurnStrategy(strategy: TurnStrategy): void {
    this.turnManager.setStrategy(strategy);
    this.refreshStatus();
  }

  setBargeIn(strategy: "partial" | "final"): void {
    this.bargeIn = strategy;
  }

  stopSpeaking(): void {
    this.speechMutedForReply = true;
    this.cancelActiveSpeech("user_stop_speaking");
    this.refreshStatus();
  }

  setSpeakerProfile(profile: string): void {
    this.speakerProfile = profile.trim() || "default";
    this.refreshStatus();
  }

  setVoiceApproveTools(enabled: boolean): void {
    this.voiceApproveTools = enabled;
    this.refreshStatus();
  }

  async handleCommand(argsRaw: string, ctx: PiExtensionContext): Promise<void> {
    this.ctx = ctx;
    const parts = argsRaw.trim().split(/\s+/).filter(Boolean);
    const sub = (parts[0] ?? (this.enabled ? "off" : "on")).toLowerCase();

    if (sub === "on" || sub === "handsfree") {
      const ok = await this.enable(ctx, "handsfree");
      if (ok) ctx.ui.notify("VoiceAgent 免提全双工语音已开启（Alt+V 快速开关）。", "info");
      return;
    }
    if (sub === "off") {
      this.disable(ctx);
      ctx.ui.notify("VoiceAgent 语音模式已关闭。", "info");
      return;
    }
    if (sub === "ptt") {
      const ok = await this.enable(ctx, "ptt");
      if (ok) ctx.ui.notify("VoiceAgent 已切换为按键说话模式（按 Alt+V 开始/结束发言）。", "info");
      return;
    }
    if (sub === "asr") {
      const target = (parts[1] ?? "").toLowerCase();
      if (
        target !== "qwen3_asr" &&
        target !== "whisper_turbo" &&
        target !== "sensevoice" &&
        target !== "x_asr" &&
        target !== "whisper_base"
      ) {
        ctx.ui.notify("用法：/voice asr <qwen3_asr|whisper_turbo|sensevoice|whisper_base|x_asr>", "warning");
        return;
      }
      this.setAsrEngine(target);
      ctx.ui.notify(`ASR 引擎已切换为：${target}`, "info");
      return;
    }
    if (sub === "engine") {
      const target = (parts[1] ?? "").toLowerCase();
      if (target !== "melo" && target !== "qwen3" && target !== "qwen3_trt" && target !== "cosyvoice3" && target !== "fast") {
        ctx.ui.notify("用法：/voice engine <melo|qwen3|qwen3_trt|cosyvoice3|fast>", "warning");
        return;
      }
      this.setTtsEngine(target);
      ctx.ui.notify(`TTS 引擎已切换为：${target}`, "info");
      return;
    }
    if (sub === "playback") {
      const profile = parts[1]?.toLowerCase();
      if (profile !== "headphones" && profile !== "speakers") {
        ctx.ui.notify("用法：/voice playback <headphones|speakers>", "warning");
        return;
      }
      this.setPlaybackProfile(profile);
      ctx.ui.notify(`播放模式已切换为：${profile === "headphones" ? "耳机" : "外放"}`, "info");
      return;
    }
    if (sub === "speaker") {
      const spk = parts.slice(1).join(" ").trim();
      if (!spk) {
        ctx.ui.notify(`当前音色：${this.speakerProfile}。用法：/voice speaker <name>`, "info");
        return;
      }
      this.setSpeakerProfile(spk);
      ctx.ui.notify(`TTS 音色已切换为：${this.speakerProfile}`, "info");
      return;
    }
    if (sub === "approve") {
      const next = parts[1] ? parts[1].toLowerCase() === "on" : !this.voiceApproveTools;
      this.setVoiceApproveTools(next);
      ctx.ui.notify(`语音高危工具确认辅助：${next ? "已开启" : "已关闭"}`, "info");
      return;
    }
    if (sub === "status") {
      const s = this.getStateSummary();
      ctx.ui.notify(
        `VoiceAgent 状态 | 启用:${s.enabled} 连接:${s.connected} 模式:${s.mode} 播放:${s.playbackProfile} TTS:${s.ttsEngine} 音色:${s.speakerProfile} 策略:${s.turnStrategy}`,
        "info",
      );
      return;
    }

    ctx.ui.notify(
      "用法：/voice [on|off|handsfree|ptt|engine <qwen3|fast>|playback <headphones|speakers>|speaker <id>|approve <on|off>|status]",
      "warning",
    );
  }

  onBeforeAgentStart(event: PiBeforeAgentStartEvent, ctx: PiExtensionContext): PiBeforeAgentStartResult | void {
    this.ctx = ctx;
    if (!this.enabled) return;

    if (this.activeGeneration && (this.assistantSpeaking || this.playbackCharIndex < this.activeAssistantSpeakable.length)) {
      this.cancelActiveSpeech("reply_replaced");
    }
    const prompt = this.pendingPrompt;
    this.pendingPrompt = undefined;
    if (prompt && event.prompt === prompt.transcript) this.beginVoiceTurn(prompt);
    else this.awaitingFirstReply = false;
    this.speechMutedForReply = false;
    this.prepareAssistantGeneration();

    const snap = this.pendingInterruption;
    if (!snap) return;
    this.pendingInterruption = null;

    const heard = snap.heardPrefix || "(尚未播放任何语音即被打断)";
    const unheard = snap.unheardSuffix || "(无)";
    const toolNote =
      snap.committedTools.length > 0
        ? `已完成且保持有效的工具调用：${snap.committedTools.map((t) => `${t.toolName}(${t.status})`).join(", ")}。`
        : "此前无额外工具副作用。";

    return {
      message: {
        customType: "voice-interruption-context",
        display: false,
        content: [
          "[Voice Playback State]",
          "上一条助手回复在语音播报中途被用户主动打断：",
          `- 用户实际已听到前缀："${heard}"`,
          `- 用户未听到的剩余内容："${unheard}"`,
          `- ${toolNote}`,
          "请直接基于用户的新指令自然衔接回复，不要重复已播报过的开场白。",
        ].join("\n"),
        details: snap,
      },
    };
  }

  // Pi consumes a steer inside the existing run, without another before_agent_start.
  onUserMessageStart(text: string): void {
    if (!this.enabled || this.steering[0]?.transcript !== text) return;
    if (this.activeGeneration && (this.assistantSpeaking || this.playbackCharIndex < this.activeAssistantSpeakable.length)) {
      this.cancelActiveSpeech("reply_replaced");
    } else {
      this.markLatency("finished");
    }
    this.beginVoiceTurn(this.steering.shift()!);
    this.speechMutedForReply = false;
    this.prepareAssistantGeneration();
  }

  private beginVoiceTurn({ transcript, traceId, at }: VoicePrompt): void {
    const turn = this.tracker.startTurn();
    this.metrics.startTurn(turn);
    this.metrics.mark(turn, { speechEndMs: at, turnCommitMs: at });
    this.history.recordUserTurn(turn, transcript);
    this.publishTranscript();
    this.requestId = 0;
    this.firstTextSeen = this.latencyTextMarked = false;
    this.toolIds.clear();
    this.latencyTraceId = traceId;
    this.awaitingFirstReply = true;
    this.markLatency("agent_start");
  }

  private publishTranscript(): void {
    if (!this.onTranscript) return;
    const turn = this.history.getTurns().at(-1);
    if (turn) this.onTranscript({
      id: turn.turnId, user: turn.userTranscript,
      assistant: turn.assistantAudibleReply, interrupted: turn.interrupted,
    });
  }

  onProviderRequest(): void {
    if (!this.enabled) return;
    this.requestId++;
    this.firstTextSeen = false;
    if (!this.latencyTraceId) return;
    const model = this.ctx?.model;
    this.markLatency("provider_request", this.latencyTraceId, model ? { model: model.provider + "/" + model.id } : {});
  }

  onProviderHeaders(status: number): void {
    if (this.requestId) this.markLatency("provider_headers", this.latencyTraceId, { status });
  }

  onAssistantEnd(): void {
    this.markLatency("message_end");
  }

  onToolStart(call: string): void {
    this.awaitingFirstReply = false;
    if (!this.latencyTraceId) return;
    const toolId = this.toolIds.size + 1;
    this.toolIds.set(call, toolId);
    this.markLatency("tool_start", this.latencyTraceId, { toolId });
  }

  onMessageUpdate(event: PiMessageUpdateEvent, ctx: PiExtensionContext): void {
    this.ctx = ctx;
    if (!this.enabled) return;
    if (event.assistantMessageEvent.type.startsWith("toolcall")) this.awaitingFirstReply = false;
    // Strictly consume only user-facing text deltas; thinking_delta and toolcall_delta never enter TTS.
    if (this.speechMutedForReply || event.assistantMessageEvent.type !== "text_delta") return;
    const delta = event.assistantMessageEvent.delta ?? "";
    if (!delta) return;
    this.awaitingFirstReply = false;
    if (!this.firstTextSeen) {
      this.markLatency("first_text");
      this.firstTextSeen = true;
    }

    if (!this.activeGeneration) {
      this.prepareAssistantGeneration();
    }
    const turnId = this.tracker.ids.turnId;
    if (turnId && this.metrics.getTurn(turnId)?.llmFirstTokenMs === undefined) {
      this.metrics.mark(turnId, { llmFirstTokenMs: performance.now() });
    }

    this.activeAssistantRaw += delta;
    const segments = this.sentenceBuffer.pushDelta(delta);
    this.markSpeakableText();
    for (const seg of segments) {
      this.dispatchTtsSegment(seg.sentenceIndex, seg.text, seg.charStart, seg.charEnd);
    }
  }

  onToolExecutionEnd(event: PiToolExecutionEndEvent): void {
    const turnId = this.tracker.ids.turnId;
    if (!turnId) return;
    this.markLatency("tool", this.latencyTraceId, { toolId: this.toolIds.get(event.toolCallId) });
    this.history.recordToolExecution(turnId, {
      toolCallId: event.toolCallId,
      toolName: event.toolName,
      argsSummary: "",
      status: event.isError ? "error" : "ok",
      sideEffectCommitted: !event.isError,
      result: typeof event.result === "string" ? event.result.slice(0, 200) : JSON.stringify(event.result ?? "").slice(0, 200),
    });
  }

  async onToolCall(event: PiToolCallEvent, ctx: PiExtensionContext): Promise<PiToolCallResult | void> {
    this.ctx = ctx;
    this.awaitingFirstReply = false;
    if (!this.enabled || !this.voiceApproveTools) return;
    const check = isHighRiskToolCall(event);
    if (!check.risky) return;

    // Announce brief warning before blocking confirmation dialog (fail-closed on timeout).
    this.speakSystemPrompt("检测到高风险命令操作，请在终端确认是否执行。");
    const approved = await ctx.ui.confirm(
      `VoiceAgent 安全确认：${event.toolName}`,
      `即将执行高风险操作：${check.summary}\n（15 秒内未确认将自动拒绝）`,
      { timeout: 15000 },
    );
    if (!approved) {
      return {
        block: true,
        reason: "Blocked by VoiceAgent fail-closed voice confirmation policy.",
      };
    }
  }

  onTurnEnd(event: PiTurnEndEvent, ctx: PiExtensionContext): void {
    this.ctx = ctx;
    if (!this.enabled) return;
    this.awaitingFirstReply = false;
    if (event.outcome === "error") this.markLatency("error");
    if (event.outcome === "aborted") {
      this.sentenceBuffer.reset();
      return;
    }
    this.flushRemainingSpeech();
  }

  onAgentSettled(event: PiAgentSettledEvent, ctx: PiExtensionContext): void {
    this.ctx = ctx;
    if (!this.enabled) return;
    if (event.aborted) {
      this.sentenceBuffer.reset();
    } else {
      this.flushRemainingSpeech();
    }
    this.markLatency(event.aborted ? "cancelled" : "finished");
    this.latencyTraceId = undefined;
    this.awaitingFirstReply = false;
    for (const prompt of this.steering.splice(0)) {
      if (prompt.traceId) this.markLatency("cancelled", prompt.traceId);
    }
    // Pi defers prompts submitted inside agent_settled to the next run.
    const next = this.afterAbort.shift();
    if (next) this.sendPrompt(next, false);
    this.refreshStatus();
  }

  shutdown(): void {
    this.disable();
    this.unsubEvents?.();
    this.unsubConn?.();
    this.unsubEvents = null;
    this.unsubConn = null;
    this.transport.disconnect();
    if (this.backendProc && !this.backendProc.killed) {
      this.backendProc.kill();
      this.backendProc = null;
    }
  }

  private prepareAssistantGeneration(): void {
    this.sentenceBuffer.reset();
    this.activeAssistantRaw = "";
    this.activeAssistantSpeakable = "";
    this.playbackCharIndex = 0;
    this.activeGeneration = this.tracker.startGeneration();
  }

  private flushRemainingSpeech(): void {
    const trailing = this.sentenceBuffer.flush();
    this.markSpeakableText();
    for (const seg of trailing) {
      this.dispatchTtsSegment(seg.sentenceIndex, seg.text, seg.charStart, seg.charEnd);
    }
    const turnId = this.tracker.ids.turnId;
    if (turnId && this.activeAssistantRaw) {
      this.history.recordAssistantReply(turnId, this.activeAssistantRaw, this.activeAssistantSpeakable);
    }
  }

  private dispatchTtsSegment(
    sentenceIndex: number,
    text: string,
    charStart: number,
    charEnd: number,
  ): void {
    if (!this.activeGeneration || !this.transport.isConnected()) return;
    const { turnId, generationId, generationTag } = this.activeGeneration;
    this.activeAssistantSpeakable = this.activeAssistantSpeakable
      ? `${this.activeAssistantSpeakable} ${text}`
      : text;
    this.history.recordAssistantReply(turnId, this.activeAssistantRaw, this.activeAssistantSpeakable);
    this.transport.sendEvent(
      "tts.synthesize",
      {
        sessionId: this.tracker.ids.sessionId,
        turnId,
        generationId,
      },
      {
        sentence_index: sentenceIndex,
        text,
        char_start: charStart,
        char_end: charEnd,
        generation_tag: generationTag,
        speaker_profile: this.speakerProfile,
        ...(this.latencyTraceId ? {
          trace_id: this.latencyTraceId,
          ...(this.clock && { at_ms: performance.now() + this.clock.offset }),
          intro_only: /^(嗯+|呃+|啊+|好的?|当然|明白了?|我看看|我来看一下|我来看看这个问题|okay|sure|um|uh)[\s\p{P}]*$/iu.test(text.trim()),
        } : {}),
      },
    );
    this.publishTranscript();
  }

  private speakSystemPrompt(text: string): void {
    if (!this.transport.isConnected()) return;
    this.transport.sendEvent(
      "tts.synthesize",
      {
        sessionId: this.tracker.ids.sessionId,
        turnId: this.tracker.ids.turnId,
        generationId: null,
      },
      {
        sentence_index: 0,
        text,
        char_start: 0,
        char_end: text.length,
        generation_tag: 0,
        speaker_profile: this.speakerProfile,
      },
    );
  }

  private cancelActiveSpeech(reason: string, bargeInTraceId?: string): number {
    this.awaitingFirstReply = false;
    this.markLatency("cancelled");
    this.latencyTraceId = undefined;
    const heardChars = this.playbackCharIndex;
    const cancelled = this.activeGeneration;
    if (cancelled) this.tracker.cancelGeneration(cancelled.generationId, cancelled.generationTag);
    if (cancelled && this.transport.isConnected()) {
      this.transport.sendEvent(
        "generation.cancel",
        {
          sessionId: this.tracker.ids.sessionId,
          turnId: cancelled.turnId,
          generationId: cancelled.generationId,
        },
        {
          target_generation_id: cancelled.generationId,
          generation_tag: cancelled.generationTag,
          reason,
          audible_cursor_chars: heardChars,
          ...(bargeInTraceId ? { barge_in_trace_id: bargeInTraceId } : {}),
        },
      );
    }
    this.sentenceBuffer.reset();
    this.activeGeneration = null;
    this.assistantSpeaking = false;
    this.assistantDucked = false;
    return heardChars;
  }

  private probeClock(): void {
    this.transport.sendEvent("latency.sync", { sessionId: this.tracker.ids.sessionId }, { started: performance.now() });
  }

  private handleBackendEvent(event: EventEnvelope): void {
    if (event.type === "latency.sync" && this.enabled) {
      const { started, server } = event.payload as EventPayloadMap["latency.sync"];
      const now = performance.now();
      const error = (now - started) / 2;
      if (server !== undefined && Number.isFinite(server) && error >= 0 && (!this.clock || error < this.clock.error)) {
        this.clock = { offset: server - (now + started) / 2, error };
      }
      if (++this.probes < 5) this.probeClock();
      return;
    }
    if (!this.enabled) return;

    if (event.type === "error") {
      const { message } = event.payload as EventPayloadMap["error"];
      this.ctx?.ui.notify(message, "error");
      return;
    }

    if (event.type === "playback.cursor") {
      const p = event.payload as EventPayloadMap["playback.cursor"];
      if (event.generation_id && event.generation_id !== this.activeGeneration?.generationId) return;
      this.playbackCharIndex = p.played_char_index;
      this.assistantSpeaking = p.mode === "playing" || p.mode === "ducked";
      this.assistantDucked = p.mode === "ducked";
      if (this.inSpeech) this.markPlaybackOverlap();
      const turnId = this.tracker.ids.turnId;
      if (turnId && p.mode === "playing" && this.metrics.getTurn(turnId)?.audiblePlayMs === undefined) {
        this.metrics.mark(turnId, { audiblePlayMs: performance.now() });
      }
      this.refreshStatus();
      return;
    }

    if (event.type === "tts.chunk") {
      const turnId = this.tracker.ids.turnId;
      if (turnId && this.metrics.getTurn(turnId)?.ttsFirstChunkMs === undefined) {
        this.metrics.mark(turnId, { ttsFirstChunkMs: performance.now() });
      }
      return;
    }

    if (event.type === "vad.start") {
      this.onPartial?.("");
      const p = event.payload as EventPayloadMap["vad.start"];
      this.inSpeech = true;
      this.speechStartPtsMs = p.speech_start_pts_ms;
      this.bargeInTriggeredForCurrentSpeech = false;
      this.echoReference = undefined;
      this.markPlaybackOverlap();
      this.refreshStatus();
      return;
    }

    if (event.type === "vad.end") {
      this.inSpeech = false;
      this.refreshStatus();
      return;
    }

    if (event.type === "asr.preview") {
      const { text, preview_id } = event.payload as EventPayloadMap["asr.preview"];
      this.onPreview?.(text, (clause) => {
        if (!this.enabled || !this.inSpeech || this.assistantSpeaking) return;
        this.transport.sendEvent("tts.prepare", { sessionId: this.tracker.ids.sessionId }, { text: clause, preview_id });
      });
      return;
    }

    if (event.type === "asr.partial") {
      if (this.inSpeech) this.onPartial?.((event.payload as EventPayloadMap["asr.partial"]).text.trim());
      if (this.bargeIn === "final") return;
      if (!this.inSpeech || this.bargeInTriggeredForCurrentSpeech) return;
      const p = event.payload as EventPayloadMap["asr.partial"];
      const text = p.text.trim();
      if (!this.canInterruptReply(text)) return;
      const reference = this.echoReference || this.activeAssistantSpeakable;
      if (!text || this.isAssistantEcho(text, reference)) return;
      const decision = this.turnManager.evaluate({
        vadInSpeech: true,
        speechDurationMs: p.speech_duration_ms ?? Math.max(0, p.audio_pts_ms - (this.speechStartPtsMs ?? p.audio_pts_ms)),
        silenceDurationMs: 0,
        assistantSpeaking: true,
        transcript: text,
        streamingPartial: true,
      });
      if (decision.event === "INTERRUPTION") {
        this.bargeInTriggeredForCurrentSpeech = true;
        this.triggerBargeInInterrupt(decision.source === "lexical_cue" ? "partial_interrupt_cue" : "sustained_barge_in");
      }
      return;
    }

    if (event.type === "asr.final") {
      const p = event.payload as EventPayloadMap["asr.final"];
      if (p.trace_id) this.markLatency("asr_received", p.trace_id);
      const finalText = p.text.trim();
      const echoReference = this.echoReference;
      const interruptedEarly = this.bargeInTriggeredForCurrentSpeech;
      const canInterrupt = this.canInterruptReply(finalText);
      const pureStop = isPureStopCommand(finalText) ||
        ((interruptedEarly || canInterrupt) && this.turnManager.isPlaybackStop(finalText));
      this.clearCurrentSpeech();
      if ((interruptedEarly && !finalText) || (pureStop && this.speechMutedForReply)) {
        if (p.trace_id && finalText) this.markLatency("ignored", p.trace_id);
        this.finishLocalStop();
        return;
      }
      if (!finalText) {
        if (this.assistantDucked) this.sendAudioControl("resume");
        this.refreshStatus();
        return;
      }

      const speechDur = Math.max(0, p.audio_end_pts_ms - p.audio_start_pts_ms);
      const waiting = this.awaitingFirstReply && this.requestId > 0 && this.ctx?.isIdle() === false;
      if (!interruptedEarly && (canInterrupt || waiting)) {
        if (this.isAssistantEcho(finalText, echoReference || this.activeAssistantSpeakable)) {
          if (p.trace_id) this.markLatency("ignored", p.trace_id);
          this.assistantDucked = false;
          if (canInterrupt) this.sendAudioControl("resume");
          this.refreshStatus();
          return;
        }
        const decision = this.turnManager.evaluate({
          vadInSpeech: false,
          speechDurationMs: speechDur,
          silenceDurationMs: 260,
          assistantSpeaking: true,
          transcript: finalText,
        });
        if (
          decision.event === "BACKCHANNEL" ||
          decision.event === "NOISE" ||
          decision.action === "resume_playback"
        ) {
          if (p.trace_id) this.markLatency("ignored", p.trace_id);
          this.assistantDucked = false;
          if (canInterrupt) this.sendAudioControl("resume");
          this.refreshStatus();
          return;
        }
        // Only a confirmed correction may replace a silent pending answer.
        // Independent questions and work already queued by the host keep their order.
        const correction = /^(?:不对[，,。\s]|改成|改为|我是说|说错了|更正一下|纠正一下|i meant\b|correction\b)/iu.test(finalText);
        if (!canInterrupt && (!correction || this.steering.length || this.afterAbort.length || this.ctx?.hasPendingMessages?.())) {
          this.submitFinalUserTranscript(finalText, p.trace_id);
          return;
        }
        this.triggerBargeInInterrupt(decision.reason, canInterrupt ? p.trace_id : undefined);
        if (pureStop) {
          if (p.trace_id) this.markLatency("ignored", p.trace_id);
          this.finishLocalStop();
          return;
        }
      }

      this.submitFinalUserTranscript(finalText, p.trace_id);
    }
  }

  private markPlaybackOverlap(): void {
    if (!this.assistantSpeaking || this.bargeInTriggeredForCurrentSpeech) return;
    this.echoReference ??= this.activeAssistantSpeakable;
    if (this.bargeIn === "partial" && !this.assistantDucked) {
      this.assistantDucked = true;
      this.sendAudioControl("duck", 0.15);
    }
  }

  private canInterruptReply(text: string): boolean {
    if (this.echoReference !== undefined || this.assistantSpeaking || this.assistantDucked) return true;
    // An idle cursor can mean TTS is still synthesizing the next segment.
    return this.activeGeneration !== null && hasInterruptCue(text) &&
      (this.playbackCharIndex < this.activeAssistantSpeakable.length || this.ctx?.isIdle() === false);
  }

  private clearCurrentSpeech(): void {
    this.inSpeech = false;
    this.echoReference = undefined;
    this.speechStartPtsMs = undefined;
    this.bargeInTriggeredForCurrentSpeech = false;
  }

  private finishLocalStop(): void {
    this.pendingInterruption = null;
    this.bargeInAwaitingNewUtterance = false;
    this.refreshStatus();
  }

  private isAssistantEcho(text: string, reference: string): boolean {
    if (this.playbackProfile === "headphones" || !reference || isPureStopCommand(text)) return false;
    const norm = (s: string) => s.toLowerCase().replace(/[\s\p{P}]+/gu, "");
    const heard = norm(text);
    return heard.length > 0 && norm(reference).includes(heard);
  }

  private triggerBargeInInterrupt(reason: string, traceId?: string): void {
    const prevTurnId = this.activeGeneration?.turnId;
    this.speechMutedForReply = true;
    const heardChars = this.cancelActiveSpeech(reason, traceId);
    if (prevTurnId) {
      this.history.markInterrupted(prevTurnId, heardChars);
      this.publishTranscript();
      this.pendingInterruption = this.history.getTurnSyncSnapshot(prevTurnId) ?? null;
    }
    this.bargeInAwaitingNewUtterance = true;
    if (this.ctx && !this.ctx.isIdle()) {
      this.ctx.abort();
    }
    this.refreshStatus();
  }

  private markLatency(stage: EventPayloadMap["latency.mark"]["stage"], traceId = this.latencyTraceId,
                      info?: { toolId?: number; status?: number; model?: string }): void {
    if (!traceId) return;
    this.transport.sendEvent(
      "latency.mark",
      { sessionId: this.tracker.ids.sessionId, turnId: this.tracker.ids.turnId },
      { trace_id: traceId, stage, ...info,
        ...(this.clock && { at_ms: performance.now() + this.clock.offset, clockErrorMs: this.clock.error }),
        ...(traceId === this.latencyTraceId && this.requestId && { requestId: this.requestId }),
      },
    );
  }

  private markSpeakableText(): void {
    if (!this.latencyTraceId || this.latencyTextMarked || !this.sentenceBuffer.hasSpeakableText) return;
    this.latencyTextMarked = true;
    this.markLatency("llm_text");
  }

  private submitFinalUserTranscript(transcript: string, traceId?: string): void {
    const now = performance.now();
    if (transcript === this.lastSubmittedText && now - this.lastSubmittedAtMs < 600) {
      if (traceId) this.markLatency("ignored", traceId);
      return;
    }
    this.lastSubmittedText = transcript;
    this.lastSubmittedAtMs = now;

    const streaming = this.ctx ? !this.ctx.isIdle() : false;
    const prompt = { transcript, traceId, at: now };
    if (streaming && (this.bargeInAwaitingNewUtterance || this.afterAbort.length)) this.afterAbort.push(prompt);
    else this.sendPrompt(prompt, streaming);
    this.bargeInAwaitingNewUtterance = false;
    this.refreshStatus();
  }

  private sendPrompt(prompt: VoicePrompt, streaming: boolean): void {
    if (streaming) this.steering.push(prompt);
    else this.pendingPrompt = prompt;
    if (prompt.traceId) this.markLatency("submitted", prompt.traceId);
    this.pi.sendUserMessage(prompt.transcript, streaming ? { deliverAs: "steer" } : undefined);
  }

  private sendSessionInit(): void {
    this.probes = 0;
    this.clock = undefined;
    this.transport.sendEvent(
      "session.init",
      { sessionId: this.tracker.ids.sessionId },
      {
        sample_rate: 16000,
        role: "controller",
        audio_mode: "local_device",
        output_device: this.outputDevice,
        latency_trace_version: 1,
        ...(this.onPreview && { prepare_first_clause: true }),
        ...(this.playbackProfile && { playback_profile: this.playbackProfile }),
        turn_strategy: this.turnManager.getStrategy(),
        ...(this.asrEngine === undefined ? {} : { asr_engine: this.asrEngine }),
        ...(this.ttsEngine === undefined ? {} : { tts_engine: this.ttsEngine }),
      },
    );
    this.probeClock();
  }

  private sendAudioControl(
    action: EventPayloadMap["audio.control"]["action"],
    duckGain?: number,
  ): void {
    this.transport.sendEvent(
      "audio.control",
      { sessionId: this.tracker.ids.sessionId, turnId: this.tracker.ids.turnId },
      { action, input_device: this.inputDevice, ...(duckGain !== undefined ? { duck_gain: duckGain } : {}) },
    );
  }

  private refreshStatus(): void {
    if (!this.enabled) {
      this.updateStatus(undefined);
      return;
    }
    if (!this.transport.isConnected()) {
      this.updateStatus("⚠ Voice 离线");
      return;
    }
    if (this.assistantDucked) {
      this.updateStatus("⏸ Voice 避让中");
    } else if (this.assistantSpeaking) {
      this.updateStatus(`🔊 Voice 播报中 (${this.ttsEngine ?? "auto"})`);
    } else if (this.mode === "ptt") {
      this.updateStatus(this.pttActive ? "🎙 Voice PTT 录音中" : "🎙 Voice PTT (Alt+V)");
    } else if (this.inSpeech) {
      this.updateStatus("🎙 Voice 识别中...");
    } else {
      this.updateStatus("🎙 Voice 正在倾听（说完自动发送）");
    }
  }

  private updateStatus(text: string | undefined): void {
    if (this.ctx?.hasUI) {
      this.ctx.ui.setStatus("voice", text);
    }
  }

  private async ensureBackendAndConnect(): Promise<boolean> {
    try {
      await this.transport.connect();
      return true;
    } catch {
      if (!this.autoSpawnBackend) return false;
    }

    const spawned = await this.spawnLocalBackend();
    if (!spawned) return false;
    try {
      await this.transport.connect();
      return true;
    } catch {
      return false;
    }
  }

  private async spawnLocalBackend(): Promise<boolean> {
    if (this.backendProc && !this.backendProc.killed) return true;
    const repoRoot = resolveRepoRoot();
    const venvPy = path.join(repoRoot, ".venv", "Scripts", "python.exe");
    const pyExe = fs.existsSync(venvPy) ? venvPy : "python";
    const parsed = new URL(this.apiBase);

    const hfCache = path.join(repoRoot, "models", "hf_cache");
    const modelCache = path.join(repoRoot, "models", "cache");

    this.backendProc = spawn(
      pyExe,
      [
        "-m",
        "uvicorn",
        "inference.server:app",
        "--host",
        parsed.hostname,
        "--port",
        parsed.port || "8765",
      ],
      {
        cwd: repoRoot,
        stdio: "ignore",
        windowsHide: true,
        env: {
          ...process.env,
          HF_HOME: hfCache,
          HUGGINGFACE_HUB_CACHE: path.join(hfCache, "hub"),
          HF_DATASETS_CACHE: path.join(hfCache, "datasets"),
          TORCH_HOME: path.join(modelCache, "torch"),
          NEMO_CACHE_DIR: path.join(modelCache, "nemo"),
          XDG_CACHE_HOME: modelCache,
        },
      },
    );
    this.backendProc.on("exit", () => {
      this.backendProc = null;
    });

    const deadline = Date.now() + 15000;
    while (Date.now() < deadline) {
      try {
        const res = await fetch(`${this.apiBase}/health`);
        if (res.ok) return true;
      } catch {
        // waiting for server boot
      }
      await new Promise((r) => setTimeout(r, 250));
    }
    return false;
  }
}
