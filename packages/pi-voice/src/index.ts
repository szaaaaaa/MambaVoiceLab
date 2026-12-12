/**
 * Hot-pluggable Pi Coding Agent extension entry point (`@voice-agent/pi-voice`).
 * Zero side effects during registration: sockets and audio streams open lazily on
 * `session_start` (with `--voice`) or `/voice on`, and close cleanly on `session_shutdown`.
 */

import type { AutocompleteItem, PiExtensionAPI } from "./pi-host-types.js";
import { PiVoiceSessionController, type PiVoiceControllerOptions } from "./voice-session.js";

export { PiVoiceSessionController } from "./voice-session.js";
export type {
  PiVoiceControllerOptions,
  VoiceAsrEngine,
  VoiceInputMode,
  VoiceTtsEngine,
  VoiceTransport,
} from "./voice-session.js";
export type { PiExtensionAPI, PiExtensionContext } from "./pi-host-types.js";

const VOICE_SUBCOMMANDS: AutocompleteItem[] = [
  { value: "on", label: "on", description: "开启免提全双工语音模式" },
  { value: "off", label: "off", description: "关闭语音模式" },
  { value: "handsfree", label: "handsfree", description: "免提持续监听模式" },
  { value: "ptt", label: "ptt", description: "按键说话模式 (Alt+V)" },
  { value: "asr qwen3_asr", label: "asr qwen3_asr", description: "切换至 Qwen3-ASR 0.6B 语音识别" },
  { value: "asr whisper_turbo", label: "asr whisper_turbo", description: "切换至 Whisper large-v3-turbo 语音识别" },
  { value: "asr sensevoice", label: "asr sensevoice", description: "切换至 SenseVoice-Small (ONNX) 语音识别" },
  { value: "asr x_asr", label: "asr x_asr", description: "切换至 X-ASR INT8 语音识别" },
  { value: "asr whisper_base", label: "asr whisper_base", description: "切换至 Whisper base 基线语音识别" },
  { value: "engine melo", label: "engine melo", description: "切换至 MeloTTS ONNX 极速人声引擎" },
  { value: "engine qwen3", label: "engine qwen3", description: "切换至 Qwen3-TTS 音色引擎" },
  { value: "engine fast", label: "engine fast", description: "切换至极速低延迟 TTS 引擎" },
  { value: "engine cosyvoice3", label: "engine cosyvoice3", description: "切换至 CosyVoice 3 0.5B" },
  { value: "engine qwen3_trt", label: "engine qwen3_trt", description: "切换至 Qwen3-TTS TensorRT" },
  { value: "playback headphones", label: "playback headphones", description: "耳机模式：不压低麦克风，也不按文本过滤回声" },
  { value: "playback speakers", label: "playback speakers", description: "外放模式：保留回声保护" },
  { value: "speaker default", label: "speaker <id>", description: "切换目标说话人音色" },
  { value: "approve on", label: "approve on|off", description: "开启/关闭高危工具语音确认辅助" },
  { value: "status", label: "status", description: "查看语音内核连接与模型状态" },
];

export function createPiVoiceExtension(options: PiVoiceControllerOptions = {}) {
  return function piVoiceExtension(pi: PiExtensionAPI): PiVoiceSessionController {
    const controller = new PiVoiceSessionController(pi, options);

    pi.registerFlag("voice", {
      description: "启动 Pi 时自动启用本地全双工语音模式",
      type: "boolean",
      default: false,
    });

    pi.registerCommand("voice", {
      description: "控制 VoiceAgent 全双工语音模块 (on|off|ptt|handsfree|engine|playback|speaker|approve|status)",
      getArgumentCompletions(prefix: string): AutocompleteItem[] | null {
        const lower = prefix.trim().toLowerCase();
        const filtered = VOICE_SUBCOMMANDS.filter(
          (item) => item.value.toLowerCase().startsWith(lower) || item.label.toLowerCase().startsWith(lower),
        );
        return filtered.length > 0 ? filtered : null;
      },
      async handler(args, ctx) {
        await controller.handleCommand(args, ctx);
      },
    });

    pi.registerShortcut("alt+v", {
      description: "VoiceAgent 语音开关 / PTT 按键说话切换",
      async handler(ctx) {
        await controller.toggleShortcut(ctx);
      },
    });

    pi.on("session_start", async (_event, ctx) => {
      controller.setContext(ctx);
      if (pi.getFlag("voice") === true) {
        await controller.enable(ctx, "handsfree");
      }
    });

    pi.on("before_agent_start", (event, ctx) => controller.onBeforeAgentStart(event, ctx));
    pi.on("message_start", ({ message }) => {
      if (message.role !== "user") return;
      const text = typeof message.content === "string" ? message.content : message.content?.find(c => c.type === "text")?.text;
      if (text) controller.onUserMessageStart(text);
    });
    pi.on("before_provider_request", () => controller.onProviderRequest());
    pi.on("after_provider_response", (event) => controller.onProviderHeaders(event.status));
    pi.on("message_end", (event) => {
      if (event.message.role === "assistant") controller.onAssistantEnd();
    });
    pi.on("tool_execution_start", (event) => controller.onToolStart(event.toolCallId));
    pi.on("message_update", (event, ctx) => controller.onMessageUpdate(event, ctx));
    pi.on("tool_call", (event, ctx) => controller.onToolCall(event, ctx));
    pi.on("tool_execution_end", (event) => controller.onToolExecutionEnd(event));
    pi.on("turn_end", (event, ctx) => controller.onTurnEnd(event, ctx));
    pi.on("agent_settled", (event, ctx) => controller.onAgentSettled(event, ctx));
    pi.on("session_shutdown", () => controller.shutdown());

    return controller;
  };
}

export default createPiVoiceExtension();
