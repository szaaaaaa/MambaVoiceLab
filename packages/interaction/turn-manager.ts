/**
 * Hybrid dialogue turn-taking & full-duplex interaction classifier (FR-15~FR-20).
 * Combines VAD evidence, Causal Turn Adapter probabilities, assistant playback state,
 * ASR transcript cues, and conservative silence timeout fallback.
 */

export type TurnStrategy = "fixed_silence" | "vad_only" | "smart_turn" | "adapter" | "hybrid";

export type TurnEventKind =
  | "EOT"
  | "HOLD"
  | "BACKCHANNEL"
  | "INTERRUPTION"
  | "SHORT_INTERJECTION"
  | "NOISE";

export type TurnFollowUpAction =
  | "commit_turn"
  | "continue_listening"
  | "resume_playback"
  | "cancel_and_listen"
  | "cancel_and_regenerate"
  | "ignore";

export interface TurnAdapterProbabilities {
  pCompletion: number;
  pFloorTaking: number;
  pNonFloorFeedback: number;
}

export interface TurnObservation {
  vadInSpeech: boolean;
  speechDurationMs: number;
  silenceDurationMs: number;
  assistantSpeaking: boolean;
  transcript: string;
  adapter?: TurnAdapterProbabilities | null;
  rmsDb?: number;
  streamingPartial?: boolean;
}

export interface TurnDecision {
  event: TurnEventKind;
  action?: TurnFollowUpAction;
  confidence: number;
  source: string;
  reason: string;
}

export interface TurnManagerConfig {
  sharedTail?: boolean;
  strategy?: TurnStrategy;
  eotThreshold?: number;
  interruptionThreshold?: number;
  backchannelThreshold?: number;
  backchannelMaxDurationMs?: number;
  conservativeSilenceTimeoutMs?: number;
  fixedSilenceMs?: number;
  minSpeechForInterruptMs?: number;
}

const BACKCHANNEL_PHRASES = new Set([
  "ok",
  "okay",
  "yeah",
  "yes",
  "yep",
  "uh-huh",
  "uh huh",
  "mhm",
  "mm",
  "mm-hmm",
  "right",
  "sure",
  "got it",
  "i see",
  "cool",
  "嗯",
  "哦",
  "好",
  "好的",
  "明白",
  "行",
  "对",
]);

const RESUME_INTERJECTION_PHRASES = new Set([
  "go on",
  "keep going",
  "continue",
  "never mind go on",
  "sorry go on",
  "你继续",
  "继续说",
  "没事继续",
  "算了你继续",
]);

const EN_STOP = new Set(["stop", "cancel", "shut up", "never mind"]);
// E09 applies only to short utterances overlapping a reply. Match the whole
// interjection so a correction or a new request after it still takes the floor.
const ZH_ACK = /^[嗯哦啊唔]*(?:对{1,4}(?:没错)?|没错|是的?|肯定|确实|没问题|好{1,3})[呀啊呢吧的哦]*$/u;
const ZH_POLITE_STOP = /^(?:请你?|你能|能不能|可以|能否)?先?(?:停(?:下|一下)?|暂停(?:一下)?|安静(?:一下)?|(?:不要|别)再?(?:说|讲|出声)了?)(?:好吗|吗|吧|了)?$/u;
const ZH_PAUSE_REASON = /^(?:[^请帮你，,。]{0,5}有[^，,。]{1,4}[，,。]\s*先(?:别|不要)(?:讲|说|出声)了?|(?:先别|别再)[讲说]了[，,。]\s*我(?:要|得|先)[^你帮请，,。]{1,6}了)$/u;
const ZH_STOP = "(?:(?:请?你|请|这里|这儿)?先?(?:停(?:停|下(?:来)?|一下|一会儿?)?|停止|暂停|(?:不要|别)再?[说讲念]了?|闭嘴|算了|取消|等等|等一下|稍等)|够了|到此为止)";
const ZH_STOP_ONLY = new RegExp(`^(?:${ZH_STOP}[啊呀吧啦呢哦嗯呃]*){1,2}(?:我先?(?:看|查|记|想|确认)一下(?:日志|笔记)?)?$`, "u");
const ZH_STOP_PREFIX = new RegExp(`^${ZH_STOP}[啊呀吧啦呢哦嗯呃]*(?=$|[\\s\\p{P}])`, "u");
const EN_INTERRUPT_PREFIX = /^(?:wait|stop|hold on|hang on|actually|never mind|cancel|change that|no no|shut up)\b/;
const ZH_INTERRUPT_PREFIX = /^(?:别说了|先别说|闭嘴|等等|等一下|改一下|换个|取消)/u;
const ZH_YIELD = /^(?:[嗯啊哦哼对]|好的?|明白了?|就是这样)*(?:你?(?:继续[说讲]?|接着[说讲])|你[说讲])?(?:我(?:在听|听着))?$/u;
// Keep the hesitation vocabulary in sync with inference/server.py.
const ZH_HOLD_SUFFIXES = ["那个", "然后", "就是", "但是", "因为", "所以", "如果", "或者", "嗯", "呃",
  "比如说", "例如", "改成", "改为", "请帮我", "麻烦帮我",
  "也就是说", "我的意思是", "我说的是", "这个是", "那个是", "然后再", "再从"];
const ZH_REQUEST_PREFIX = new Set(["请问", "我想问一下", "我想知道", "能不能帮我",
  "那么", "我想", "我觉得", "我认为", "在从", "从", "帮我"]);
const ZH_TIME_CLAUSE = /(?:^|[，,。！？!?]|我的意思是)\s*当[^，,。！？!?]+(?:之后|以后|的时候)$/u;

const HOLD_TRAILING_WORDS = new Set([
  "um",
  "uh",
  "er",
  "and",
  "or",
  "but",
  "so",
  "because",
  "like",
  "well",
  "the",
  "a",
  "to",
  "of",
  "that",
]);

function normalizeText(text: string): string {
  return text
    .trim()
    .toLowerCase()
    .replace(/[.,!?;:。！？，、；：]+$/g, "")
    .trimEnd()
    .replace(/\s+/g, " ");
}

function looksIncompleteHold(transcript: string): boolean {
  const trimmed = transcript.trim();
  if (!trimmed) return false;
  if (/(\.\.\.|…|[,，、\-—])$/.test(trimmed)) return true;
  const norm = normalizeText(trimmed);
  const last = norm.split(" ").at(-1);
  return ZH_REQUEST_PREFIX.has(norm) || ZH_HOLD_SUFFIXES.some((suffix) => norm.endsWith(suffix)) || ZH_TIME_CLAUSE.test(norm)
    || (last !== undefined && HOLD_TRAILING_WORDS.has(last));
}

export function isPureStopCommand(transcript: string): boolean {
  const words = transcript.toLowerCase().replace(/\p{P}+/gu, " ").trim().replace(/\s+/g, " ");
  const zh = words.replace(/ /g, "").replace(/^[嗯呃哦]+/u, "");
  return EN_STOP.has(words) || ZH_STOP_ONLY.test(zh);
}

export function hasInterruptCue(transcript: string): boolean {
  const norm = normalizeText(transcript);
  const zh = norm.replace(/^[嗯呃哦]+[\s\p{P}]*/u, "");
  return !RESUME_INTERJECTION_PHRASES.has(norm)
    && (isPureStopCommand(norm) || EN_INTERRUPT_PREFIX.test(norm)
      || ZH_STOP_PREFIX.test(zh) || ZH_INTERRUPT_PREFIX.test(zh));
}

function countEffectiveUnits(text: string): number {
  return text.match(/\p{Script=Han}|[\p{Script=Latin}\p{N}]+(?:['’-][\p{Script=Latin}\p{N}]+)*/gu)?.length ?? 0;
}

export class HybridTurnManager {
  private readonly sharedTail: boolean;
  private strategy: TurnStrategy;
  private readonly eotThreshold: number;
  private readonly interruptionThreshold: number;
  private readonly backchannelThreshold: number;
  private readonly backchannelMaxDurationMs: number;
  private readonly conservativeSilenceTimeoutMs?: number;
  private readonly fixedSilenceMs: number;
  private readonly minSpeechForInterruptMs: number;

  constructor(config: TurnManagerConfig = {}) {
    this.sharedTail = config.sharedTail ?? false;
    this.strategy = config.strategy ?? "hybrid";
    this.eotThreshold = config.eotThreshold ?? 0.72;
    this.interruptionThreshold = config.interruptionThreshold ?? 0.68;
    this.backchannelThreshold = config.backchannelThreshold ?? 0.6;
    this.backchannelMaxDurationMs = config.backchannelMaxDurationMs ?? 600;
    this.conservativeSilenceTimeoutMs = config.conservativeSilenceTimeoutMs;
    this.fixedSilenceMs = config.fixedSilenceMs ?? 700;
    this.minSpeechForInterruptMs = config.minSpeechForInterruptMs ?? 180;
  }

  setStrategy(strategy: TurnStrategy): void {
    this.strategy = strategy;
  }

  getStrategy(): TurnStrategy {
    return this.strategy;
  }

  isPlaybackStop(text: string): boolean {
    if (!this.sharedTail || this.strategy !== "hybrid") return false;
    const norm = normalizeText(text);
    return ZH_POLITE_STOP.test(norm) || ZH_PAUSE_REASON.test(norm);
  }

  evaluate(obs: TurnObservation): TurnDecision {
    if (obs.assistantSpeaking) {
      return this.evaluateDuringPlayback(obs);
    }
    return this.evaluateUserTurn(obs);
  }

  private evaluateDuringPlayback(obs: TurnObservation): TurnDecision {
    const norm = normalizeText(obs.transcript);
    const compact = norm.replace(/[\s\p{P}]+/gu, "");
    const yieldsFloor = RESUME_INTERJECTION_PHRASES.has(norm) || Boolean(compact && ZH_YIELD.test(compact));
    // Never apply the uncalibrated adapter to streaming microphone decisions.
    const adapter = obs.streamingPartial ? null : obs.adapter;

    // Very short burst with no recognizable speech and low floor-taking probability -> ambient noise.
    if (
      !norm &&
      obs.speechDurationMs < this.minSpeechForInterruptMs &&
      (!adapter || adapter.pFloorTaking < this.interruptionThreshold)
    ) {
      return {
        event: "NOISE",
        confidence: 0.85,
        source: this.strategy,
        reason: "Short non-verbal burst during playback",
      };
    }

    // Explicit barge-in lexical cue immediately takes the floor.
    if (hasInterruptCue(norm) || this.isPlaybackStop(norm)) {
      return {
        event: "INTERRUPTION",
        confidence: 0.95,
        source: "lexical_cue",
        reason: `Explicit interruption phrase detected: "${norm}"`,
      };
    }

    // Short backchannel phrase ("ok", "uh-huh", "嗯") preserves the current reply.
    if (
      norm &&
      ((BACKCHANNEL_PHRASES.has(norm) && obs.speechDurationMs <= this.backchannelMaxDurationMs) ||
        (this.sharedTail && this.strategy === "hybrid" && obs.speechDurationMs <= 1600 &&
          compact.length <= 8 && ZH_ACK.test(compact))) &&
      (!adapter || adapter.pFloorTaking < this.interruptionThreshold)
    ) {
      return {
        event: "BACKCHANNEL",
        action: "resume_playback",
        confidence: adapter ? Math.max(0.75, adapter.pNonFloorFeedback) : 0.8,
        source: adapter ? "hybrid_backchannel" : "lexical_backchannel",
        reason: `Short acknowledgement "${norm}"`,
      };
    }

    // Brief interjection followed by user stopping: resume or regenerate based on semantics (Scenario 6).
    if (!obs.vadInSpeech && obs.silenceDurationMs >= 220 && norm.length > 0) {
      if (yieldsFloor) {
        return {
          event: "SHORT_INTERJECTION",
          action: "resume_playback",
          confidence: 0.88,
          source: "post_interjection_semantic",
          reason: `User yielded floor back after brief interjection: "${norm}"`,
        };
      }
      return {
        event: "SHORT_INTERJECTION",
        action: "cancel_and_regenerate",
        confidence: adapter ? Math.max(0.8, adapter.pCompletion) : 0.82,
        source: "post_interjection_semantic",
        reason: `Completed short directive interjection "${norm}" -> regenerate reply`,
      };
    }

    if (adapter && (this.strategy === "adapter" || this.strategy === "hybrid")) {
      if (adapter.pFloorTaking >= this.interruptionThreshold) {
        return {
          event: "INTERRUPTION",
          confidence: adapter.pFloorTaking,
          source: "turn_adapter",
          reason: `Adapter floor-taking probability ${adapter.pFloorTaking.toFixed(2)} >= ${this.interruptionThreshold}`,
        };
      }
      if (adapter.pNonFloorFeedback >= this.backchannelThreshold && obs.speechDurationMs <= this.backchannelMaxDurationMs) {
        return {
          event: "BACKCHANNEL",
          confidence: adapter.pNonFloorFeedback,
          source: "turn_adapter",
          reason: `Adapter non-floor feedback ${adapter.pNonFloorFeedback.toFixed(2)}`,
        };
      }
    }

    // Partials only get here after lexical cues and backchannels have been checked.
    const units = countEffectiveUnits(norm);
    const sustained = obs.streamingPartial
      ? obs.vadInSpeech && obs.speechDurationMs >= 500 && !yieldsFloor
      : units >= 4 || obs.speechDurationMs > this.backchannelMaxDurationMs;
    if (units > 0 && sustained) {
      return {
        event: "INTERRUPTION",
        confidence: 0.82,
        source: "sustained_speech",
        reason: `Sustained user utterance (${obs.speechDurationMs}ms, ${units} units) during playback`,
      };
    }

    return {
      event: "NOISE",
      confidence: 0.65,
      source: this.strategy,
      reason: "Insufficient evidence for floor-taking interruption",
    };
  }

  private evaluateUserTurn(obs: TurnObservation): TurnDecision {
    const norm = normalizeText(obs.transcript);

    if (!norm && !obs.vadInSpeech) {
      return {
        event: "NOISE",
        confidence: 0.9,
        source: this.strategy,
        reason: "Empty transcript with no active speech",
      };
    }

    if (obs.vadInSpeech) {
      return {
        event: "HOLD",
        confidence: 0.9,
        source: "vad_active",
        reason: "User is still actively speaking",
      };
    }

    // Baseline strategies for controlled TurnBench / ablation experiments (TURN-A0 ~ A5).
    if (this.strategy === "fixed_silence" || this.strategy === "vad_only") {
      if (obs.silenceDurationMs >= this.fixedSilenceMs) {
        return {
          event: "EOT",
          confidence: 0.8,
          source: this.strategy,
          reason: `Silence ${obs.silenceDurationMs}ms >= ${this.fixedSilenceMs}ms`,
        };
      }
      return {
        event: "HOLD",
        confidence: 0.7,
        source: this.strategy,
        reason: "Waiting for fixed silence window",
      };
    }

    const incomplete = looksIncompleteHold(obs.transcript);

    // Conservative silence timeout fallback prevents indefinite waiting (FR-20).
    const unfinishedChinese = incomplete && this.strategy === "hybrid" && /\p{Script=Han}/u.test(norm);
    const timeout = this.conservativeSilenceTimeoutMs ?? (unfinishedChinese ? 1500 : 1100);
    if (obs.silenceDurationMs >= timeout) {
      return {
        event: "EOT",
        confidence: 0.75,
        source: "conservative_timeout",
        reason: `Conservative silence timeout reached (${obs.silenceDurationMs}ms)`,
      };
    }

    if (incomplete) {
      return { event: "HOLD", confidence: 0.78, source: "text_hold", reason: "Holding for unfinished clause" };
    }

    const adapter = obs.adapter;
    if (adapter && (this.strategy === "adapter" || this.strategy === "hybrid")) {
      if (adapter.pCompletion >= this.eotThreshold && obs.silenceDurationMs >= 160) {
        return {
          event: "EOT",
          confidence: adapter.pCompletion,
          source: this.strategy === "hybrid" ? "hybrid_adapter" : "turn_adapter",
          reason: `pCompletion=${adapter.pCompletion.toFixed(2)} >= ${this.eotThreshold.toFixed(2)}`,
        };
      }
    }

    if (obs.silenceDurationMs >= 420) {
      return {
        event: "EOT",
        confidence: 0.78,
        source: "hybrid_fallback",
        reason: `Complete transcript and ${obs.silenceDurationMs}ms of silence`,
      };
    }
    return {
      event: "HOLD",
      confidence: 0.72,
      source: "hybrid_fallback",
      reason: "Awaiting end-of-turn pause",
    };
  }
}
