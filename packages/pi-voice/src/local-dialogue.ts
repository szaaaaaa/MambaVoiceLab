import type { ConversationTurnRecord } from "../../interaction/playback-state.js";
import type { PiExtensionContext } from "./pi-host-types.js";
import { SentenceBuffer } from "@voice-agent/speech";
import { PiVoiceSessionController, speechBuffer, type PiVoiceControllerOptions } from "./voice-session.js";

const system = "你是中文语音伙伴。用一两句自然口语回答。第一句不超过十二个字，直接说重点。常见技术词按正常含义回答，只有明显听错且不懂的词才请对方重说，别编造。不要列表、表情、舞台动作或思考过程。你不能联网或操作电脑。";
export type LocalArchitecture = "standard" | "qwen" | "ling" | "qwen4";
export const localModels = {
  standard: "Qwen3-4B-Instruct-2507", qwen: "Qwen3-4B-Instruct-2507",
  ling: "Ling-3.0-tiny", qwen4: "Qwen4-35B-A3B",
} as const;

export function promptFor(turns: readonly ConversationTurnRecord[], text: string, partial: boolean,
                          architecture: LocalArchitecture = "standard") {
  const ling = architecture === "ling";
  const qwen4 = architecture === "qwen4";
  function message(role: "user" | "assistant" | "system", content: string, close = true) {
    const escaped = content.replaceAll("<|", "＜|");
    const suffix = role === "assistant" && (ling || qwen4) ? "<think></think>" : "";
    if (ling) {
      const name = role === "user" ? "HUMAN" : role.toUpperCase();
      return "<role>" + name + "</role>" + (role === "assistant" ? "\n" : "") + suffix +
        escaped.replaceAll("<role>", "＜role>") + (close ? "<|role_end|>" : "");
    }
    return "<|im_start|>" + role + "\n" + suffix + escaped + (close ? "<|im_end|>\n" : "");
  }
  const instruction = ling
    ? "你只有对话能力，看不到用户设备或任何外部状态。若被要求查询、验证或执行操作，先如实说明自己无法操作或查看，绝不报告臆测的结果。遇到含义不确定的缩写或疑似语音误识别，请直接问用户指的是什么，不猜测全称或用途。\n" + system + "\ndetailed thinking off"
    : system;
  const head = (qwen4 ? message("system", "Reasoning effort is set to off.") : "") + message("system", instruction);
  const current = message("user", text.slice(-750), !partial);
  let history = "";
  // UTF-8 bytes bound the number of byte-level tokens even with mixed languages.
  let remaining = 3400 - Buffer.byteLength(current);
  for (let i = turns.length - 1; i >= 0; i--) {
    const t = turns[i]!;
    const heard = t.interrupted ? t.assistantAudibleReply : t.assistantSpeakableReply;
    const pair = message("user", t.userTranscript) + message("assistant", heard);
    remaining -= Buffer.byteLength(pair);
    if (remaining < 0) break;
    history = pair + history;
  }
  return head + history + current + (partial ? "" : message("assistant", "", false));
}

export function llamaCompletion(port: number, key: string, architecture: LocalArchitecture = "standard") {
  const stop = architecture === "ling" ? ["<|role_end|>", "<role>"] : ["<|im_end|>", "<|im_start|>"];
  return async (prompt: string, signal: AbortSignal, delta?: (text: string) => void, timeoutMs = delta ? 30000 : 3000) => {
    const response = await fetch("http://127.0.0.1:" + port + "/completion", {
      method: "POST", redirect: "error", signal: AbortSignal.any([signal, AbortSignal.timeout(timeoutMs)]),
      headers: { "Content-Type": "application/json", Authorization: "Bearer " + key },
      body: JSON.stringify({ prompt, id_slot: 0, cache_prompt: true, stream: !!delta,
        n_predict: delta ? 144 : 0, temperature: 0.55, stop }),
    });
    if (!response.ok || !response.body) throw new Error("本地对话请求失败，HTTP " + response.status);
    if (!delta) {
      await response.arrayBuffer();
      return;
    }
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = "";
    let answered = false;
    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) throw new Error("本地对话响应中断");
        buffer += value;
        const lines = buffer.split("\n");
        buffer = lines.pop()!;
        for (const line of lines) {
          if (!line.startsWith("data:")) continue;
          const data = line.slice(5).trim();
          const chunk = data === "[DONE]" ? { stop: true } : JSON.parse(data);
          if (chunk.error) throw new Error("本地对话生成失败");
          if (chunk.content) {
            delta(chunk.content);
            answered ||= !!chunk.content.trim();
          }
          if (chunk.stop) {
            if (!answered) throw new Error("本地对话没有返回可播放文本");
            return;
          }
        }
      }
    } finally {
      await reader.cancel().catch(() => {});
    }
  };
}

export function warmDialogue(complete: ReturnType<typeof llamaCompletion>, signal: AbortSignal, architecture?: LocalArchitecture) {
  return complete(promptFor([], "", true, architecture), signal, undefined, 30000);
}

// Only schedule work here. Adoption still requires the exact transcript and history.
function stableEnding(previous: string, text: string) {
  if (!/[。！？]$/u.test(text)) return false;
  const prefix = previous.replace(/[\s。！？]+/gu, "");
  const current = text.replace(/[\s。！？]+/gu, "");
  if (prefix.length < 6 || !current.startsWith(prefix)) return false;
  const tail = current.slice(prefix.length);
  return /^\p{Script=Han}{2,6}$/u.test(tail)
    && !/(?:的|和|在|上|要|把|给|到|了再|以后|一下|因为|如果|但是|然后|或者)$/u.test(tail);
}

export function localDialogue(options: PiVoiceControllerOptions, complete: ReturnType<typeof llamaCompletion>,
                              status: (s: string) => void, fail: (error: Error) => void,
                              architecture: LocalArchitecture = "standard") {
  // Speculative and committed speech must emit identical first segments.
  const createSpeechBuffer = architecture === "qwen4"
    ? () => new SentenceBuffer({ firstClauseMinChars: 5, secondClauseMinChars: 10, sentenceMinChars: 22, skipWaitPreamble: true })
    : speechBuffer;
  let active: AbortController | undefined;
  let prefill: AbortController | undefined;
  let previous = "";
  let triedEarly = false;
  let cached = "";
  let closed = false;
  let draft: ReturnType<typeof startDraft> | undefined;
  const ctx: PiExtensionContext = {
    cwd: process.cwd(), hasUI: true, model: { provider: "local", id: localModels[architecture] },
    isIdle: () => !active, abort: () => active?.abort(),
    ui: {
      confirm: async () => false,
      notify: (text, level) => { if (!closed && level === "error") fail(new Error(text)); },
      setStatus: (_, text) => {
        if (closed || !text) return;
        if (!controller.getStateSummary().connected) return fail(new Error("本地语音服务已断开"));
        const label = text.replace(/^.*?Voice\s*/u, "");
        status(label.startsWith("正在倾听") ? (active ? "正在回答" : "正在倾听") : label);
      },
    },
  };
  function partial(text: string) {
    if (!text) {
      discardDraft();
      triedEarly = false;
      previous = cached = "";
      return;
    }
    if (active || closed || draft?.hasPreview || draft?.text === text) return;
    if (draft) discardDraft();
    if (prefill) return;
    // Bound speculative work on the single llama slot to one early try per utterance.
    if (architecture === "qwen4" && !triedEarly && stableEnding(previous, text)) {
      triedEarly = true;
      previous = text;
      draft = startDraft(text);
      return;
    }
    let n = 0;
    while (n < text.length && text[n] === previous[n]) n++;
    previous = text;
    if (n < cached.length + 4) return;
    cached = text.slice(0, n);
    const work = prefill = new AbortController();
    // Cache only. An unconfirmed ASR hypothesis must never generate speech or enter history.
    void complete(promptFor(controller.history.getTurns(), cached, true, architecture), work.signal)
      .catch(() => { cached = ""; }).finally(() => { if (prefill === work) prefill = undefined; });
  }
  function discardDraft() {
    draft?.work.abort();
    draft = undefined;
  }

  function startDraft(text: string, prepare?: (clause: string) => void) {
    const prompt = promptFor(controller.history.getTurns(), text, false, architecture);
    const work = new AbortController();
    const buffer = createSpeechBuffer();
    const deltas: string[] = [];
    let sent = false;
    let pending: string | undefined;
    let deliver: ((delta: string) => void) | undefined;
    function first(clause?: string) {
      if (!clause || sent || deliver || work.signal.aborted) return;
      if (!prepare) {
        pending ??= clause;
        return;
      }
      sent = true;
      prepare(clause);
    }
    const done = complete(prompt, work.signal, (delta) => {
      if (work.signal.aborted) return;
      if (deliver) return deliver(delta);
      deltas.push(delta);
      if (!sent && !pending) first(buffer.pushDelta(delta)[0]?.text);
    }).then(() => first(buffer.flush()[0]?.text)).catch((error: unknown) => {
      // A failed preview must not prevent the normal final request.
      if (deliver) throw error;
      work.abort();
    });
    return {
      work, prompt, text,
      get hasPreview() { return !!prepare; },
      attach(callback: (clause: string) => void) {
        prepare = callback;
        first(pending);
      },
      commit(send: (delta: string) => void) {
        deliver = send;
        for (const delta of deltas) send(delta);
        return done;
      },
    };
  }

  function preview(text: string, prepare: (clause: string) => void) {
    if (text && !closed && !active && draft?.text === text && !draft.hasPreview && !draft.work.signal.aborted &&
        draft.prompt === promptFor(controller.history.getTurns(), text, false, architecture)) {
      draft.attach(prepare);
      return;
    }
    discardDraft();
    if (!text || active || closed) return;
    prefill?.abort();
    draft = startDraft(text, prepare);
  }

  async function reply(text: string, steer: boolean) {
    prefill?.abort();
    active?.abort();
    const prompt = promptFor(controller.history.getTurns(), text, false, architecture);
    // Compare both the complete transcript and playback-aware history. A similar
    // transcript can reverse a request or change a number.
    const hit = draft?.hasPreview && draft.text === text && draft.prompt === prompt && !draft.work.signal.aborted ? draft : undefined;
    if (!hit) discardDraft();
    draft = undefined;
    const work = active = hit?.work ?? new AbortController();
    try {
      if (steer) controller.onUserMessageStart(text);
      else controller.onBeforeAgentStart({ type: "before_agent_start", prompt: text, systemPrompt: "" }, ctx);
      controller.onProviderRequest();
      const send = (delta: string) => {
        if (work.signal.aborted || closed) return;
        controller.onMessageUpdate({ type: "message_update", message: null,
          assistantMessageEvent: { type: "text_delta", delta } }, ctx);
      };
      await (hit ? hit.commit(send) : complete(prompt, work.signal, send));
    } catch (e) {
      if (!work.signal.aborted && !closed) {
        work.abort();
        fail(e instanceof Error ? e : new Error(String(e)));
      }
    } finally {
      if (!closed && active === work) {
        active = undefined;
        controller.onAgentSettled({ type: "agent_settled", aborted: work.signal.aborted }, ctx);
      }
    }
  }
  const controller = new PiVoiceSessionController({
    sendUserMessage: (text, opts) => { void reply(text, opts?.deliverAs === "steer"); },
  }, { ...options, autoSpawnBackend: false, asrEngine: options.asrEngine ?? "sensevoice", ttsEngine: options.ttsEngine ?? "melo",
    sharedTail: architecture === "qwen4" && process.env.VOICE_AGENT_SHARED_TAIL === "1",
    turnStrategy: "hybrid", bargeIn: "partial", createSpeechBuffer, onPartial: partial, onPreview: preview });
  return {
    start: () => controller.enable(ctx, "handsfree"),
    stop() {
      closed = true;
      discardDraft();
      prefill?.abort();
      active?.abort();
      controller.shutdown();
    },
  };
}
