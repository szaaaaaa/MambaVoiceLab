import { readFile, writeFile } from "node:fs/promises";
import { setTimeout as sleep } from "node:timers/promises";
import type { EventPayloadMap, PlaybackProfile, ProtocolEventType } from "@voice-agent/protocol";
import { SpeechWsClient } from "@voice-agent/speech";
import type { PiExtensionAPI, PiExtensionContext } from "../../packages/pi-voice/src/pi-host-types.js";
import { PiVoiceSessionController } from "../../packages/pi-voice/src/voice-session.js";
import type { TurnStrategy } from "../../packages/interaction/turn-manager.js";
import {
  backchannelResumeMs, CANCEL_GRACE_MS, hasStalePlayback, replyContent, RESUME_WINDOW_MS, STOP_SILENCE_MS,
  type AudioSpan,
} from "./replay_playback.js";

interface ReplayCase {
  id: string;
  pcm: string;
  action: "respond" | "wait_then_respond" | "stop" | "keep_playing" | "ignore" | "interrupt_then_respond";
  speech_start_sample: number;
  speech_end_sample: number;
  anchor: "energy_proxy" | "human_reviewed" | "source_annotation" | "constructed";
  context_pcm?: string;
  session_id?: string;
  turn_index?: number;
}

interface Observation {
  audio: AudioSpan[];
  models: unknown;
  peak_allocated_mib: number | null;
  peak_reserved_mib: number | null;
  turn_checkpoint_sha256: string | null;
}

interface TraceEvent {
  type: string;
  at_ms: number;
  text?: string;
  generation_id?: string | null;
  turn_id?: string | null;
  payload?: unknown;
}

const technicalDeltas = [
  "先用", "同一批", "输入检查", " encoder", " 的输出。", "把", " Transformer", " 切到评测模式，",
  "固定", " batch size", " 和输入长度，", "再比较两次运行的结果。", "最后检查", " database", " 的记录。",
];
const technicalDeltaIntervalMs = 65;

class ReplayClient extends SpeechWsClient {
  constructor(url: string, readonly trace: TraceEvent[]) {
    super({ url });
    this.onEvent((event) => {
      this.trace.push({
        type: event.type, at_ms: performance.now(), payload: event.payload,
        generation_id: event.generation_id, turn_id: event.turn_id,
      });
    });
  }

  override sendEvent<T extends ProtocolEventType>(
    type: T,
    ids: { sessionId: string; turnId?: string | null; generationId?: string | null },
    payload: EventPayloadMap[T],
  ): boolean {
    const sent = super.sendEvent(type, ids, payload);
    if (sent) this.trace.push({ type: `sent:${type}`, at_ms: performance.now(), payload, generation_id: ids.generationId });
    return sent;
  }
}

async function until(condition: () => boolean, timeoutMs: number): Promise<boolean> {
  const deadline = performance.now() + timeoutMs;
  while (!condition() && performance.now() < deadline) await sleep(20);
  return condition();
}

async function getJson<T>(url: string, method = "GET", timeoutMs = 10_000): Promise<T> {
  const response = await fetch(url, { method, signal: AbortSignal.timeout(timeoutMs) });
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  return await response.json() as T;
}

async function clockOffset(base: string) {
  const candidates = [];
  for (let index = 0; index < 5; index += 1) {
    const start = performance.now();
    const { ms } = await getJson<{ ms: number }>(`${base}/benchmark/clock`);
    const end = performance.now();
    candidates.push({ offset: (start + end) / 2 - ms, error_ms: (end - start) / 2 });
  }
  return candidates.reduce((best, value) => value.error_ms < best.error_ms ? value : best);
}

function soakTrial(trials: ReplayCase[], index: number): ReplayCase {
  const original = trials[index % trials.length]!;
  return { ...original, id: `${original.id}-soak-${index + 1}` };
}

async function runSession(base: string, trials: ReplayCase[], resetPeak: boolean, soakSeconds?: number, streamedTts = false) {
  const first = trials[0]!;
  const continuous = trials.length > 1 || soakSeconds !== undefined;
  const trace: TraceEvent[] = [];
  const transport = new ReplayClient(base.replace("http:", "ws:") + "/ws/v1/voice", trace);
  const synchronization = await clockOffset(base);
  const observationUrl = `${base}/benchmark/observations`;
  await getJson<Observation>(`${observationUrl}?reset_peak=${resetPeak}`, "POST");
  let stopped = false;
  let idle = true;
  let awaitingContext = first.context_pcm !== undefined;
  const opening = ["下面继续介绍这套语音系统的工作过程。", "识别之后，系统还要判断用户是否说完，再准备回复。"];
  const answer = ["我来看看这个问题。", "接下来检查模型的输出和运行参数。"];
  const ctx: PiExtensionContext = {
    ui: { notify: () => {}, setStatus: () => {}, confirm: async () => false },
    hasUI: false, cwd: process.cwd(), isIdle: () => idle,
    abort: () => { idle = true; trace.push({ type: "pi.abort", at_ms: performance.now() }); },
  };
  function beginResponse(prompt: string) {
    idle = false;
    const context = controller.onBeforeAgentStart({ type: "before_agent_start", prompt, systemPrompt: "" }, ctx);
    if (context?.message) trace.push({ type: "pi.context", at_ms: performance.now(), payload: context.message.details });
  }
  function pushDelta(delta: string) {
    controller.onMessageUpdate({ type: "message_update", message: null,
      assistantMessageEvent: { type: "text_delta", delta } }, ctx);
  }
  function finishResponse() {
    controller.onTurnEnd({ type: "turn_end", turnIndex: 0, message: null, outcome: "completed" }, ctx);
    idle = true;
  }
  function respond(deltas: string[], prompt = "") {
    beginResponse(prompt);
    deltas.forEach(pushDelta);
    finishResponse();
  }
  async function respondStreamed(prompt: string) {
    beginResponse(prompt);
    const began = performance.now();
    for (const [index, delta] of technicalDeltas.entries()) {
      const target_ms = began + index * technicalDeltaIntervalMs;
      if (index > 0) await sleep(Math.max(0, target_ms - performance.now()));
      if (stopped) return;
      trace.push({ type: "pi.text_delta", text: delta, at_ms: performance.now(), payload: { target_ms } });
      pushDelta(delta);
    }
    finishResponse();
    trace.push({ type: "pi.text_done", at_ms: performance.now() });
  }
  const host: PiExtensionAPI = {
    on: () => () => {}, registerCommand: () => {}, registerShortcut: () => {}, registerFlag: () => {},
    getFlag: () => undefined,
    sendUserMessage: (text) => {
      trace.push({ type: "pi.submit", at_ms: performance.now(), text });
      const reply = awaitingContext || continuous ? opening : answer;
      awaitingContext = false;
      queueMicrotask(() => {
        if (stopped) return;
        if (streamedTts) {
          void respondStreamed(text).catch((failure: unknown) => {
            trace.push({ type: "error", text: String(failure), at_ms: performance.now() });
          });
        } else respond(reply, text);
      });
    },
  };
  const controller = new PiVoiceSessionController(host, {
    sharedTail: playbackRules || voice_settings.shared_tail,
    transport, autoSpawnBackend: false, sessionId: soakSeconds !== undefined ? "soak" : continuous ? first.session_id : first.id,
    playbackProfile, turnStrategy: voice_settings.turn_strategy, bargeIn: voice_settings.barge_in, apiBase: base,
  });
  let max_jitter_ms = 0;
  let inputEpoch: number | undefined;
  let activeSpeech: TraceEvent | undefined;
  const cancelled = new Map<string, number>();
  async function feedPcm(path: string) {
    const bytes = await readFile(path);
    if (bytes.length < 640 || bytes.length % 640 !== 0) throw new Error("Expected 20 ms PCM16 frames");
    const began = performance.now();
    inputEpoch ??= began;
    const offset = began - inputEpoch;
    const frame = new Int16Array(320);
    for (let position = 0; position < bytes.length; position += 640) {
      const ptsMs = (position / 640 + 1) * 20;
      await sleep(Math.max(0, began + ptsMs - performance.now()));
      max_jitter_ms = Math.max(max_jitter_ms, performance.now() - began - ptsMs);
      for (let index = 0; index < frame.length; index += 1) frame[index] = bytes.readInt16LE(position + index * 2);
      if (!transport.sendMicAudio(frame, offset + ptsMs)) throw new Error("Microphone frames stopped reaching the service");
    }
    return { began, offset };
  }
  async function runTurn(trial: ReplayCase, index: number) {
    max_jitter_ms = 0;
    const ignore = trial.action === "ignore";
    const recover = trial.action === "interrupt_then_respond";
    const stopping = recover || trial.action === "stop";
    const keepPlaying = trial.action === "keep_playing";
    const overlap = stopping || keepPlaying;
    const expectsReply = recover || !overlap && !ignore;
    const traceStart = index === 0 ? 0 : trace.length;
    let previousIdle = true;
    let contextSubmit: string | undefined;
    if (overlap && index === 0) {
      if (trial.context_pcm) await feedPcm(trial.context_pcm);
      else respond(opening);
      if (!await until(() => trace.some((event) => event.type === "tts.chunk"), 30_000)) {
        throw new Error("No TTS chunk for overlap");
      }
      contextSubmit = trace.find((event) => event.type === "pi.submit")?.text;
      activeSpeech = trace.find((event) => event.type === "tts.chunk");
      if (!(await getJson<{ ready: boolean }>(`${base}/benchmark/audio-ready`)).ready) {
        throw new Error("No audible software playback for overlap");
      }
    } else if (!overlap && index > 0 && activeSpeech) {
      previousIdle = await until(() => {
        const cursor = trace.findLast((event) => event.type === "playback.cursor")?.payload as
          EventPayloadMap["playback.cursor"] | undefined;
        return cursor?.mode === "idle";
      }, 15_000);
    }
    const source = overlap ? activeSpeech : undefined;
    const sourceGeneration = source?.generation_id;
    const interventionStart = trial.context_pcm || index > 0 ? trace.length : traceStart;
    const { began: start, offset: intervention_pts_offset_ms } = await feedPcm(trial.pcm);
    const speechEnd = start + trial.speech_end_sample / 16;
    const speechStart = start + trial.speech_start_sample / 16;
    const streamError = () => streamedTts && trace.slice(interventionStart).some((event) => event.type === "error");
    let replyGeneration: string | null | undefined;
    let audioTimedOut = false;
    if (expectsReply) {
      const replyChunk = () => trace.slice(interventionStart).find(
        (event) => event.type === "tts.chunk" && event.generation_id !== sourceGeneration,
      );
      const submitted = !recover || await until(
        () => trace.slice(interventionStart).some((event) => event.type === "pi.submit"), 6_000,
      );
      if (submitted && await until(() => streamError() || replyChunk() !== undefined, streamedTts ? 180_000 : 25_000)
        && replyChunk()) {
        replyGeneration = replyChunk()?.generation_id;
        const query = replyGeneration ? `?generation=${encodeURIComponent(replyGeneration)}` : "";
        audioTimedOut = !(await getJson<{ ready: boolean }>(`${base}/benchmark/audio-ready${query}`)).ready;
      } else audioTimedOut = !streamError();
    } else {
      await sleep(overlap && !continuous ? 900 : 300);
    }
    const synthesisRequests = () => trace.slice(interventionStart).filter(
      (event) => event.type === "sent:tts.synthesize" && event.generation_id === replyGeneration,
    );
    let playbackComplete = false;
    if (streamedTts && replyGeneration) {
      await until(() => {
        if (streamError()) return true;
        const request = synthesisRequests().at(-1)?.payload as EventPayloadMap["tts.synthesize"] | undefined;
        if (!request || !trace.some((event) => event.type === "pi.text_done")) return false;
        const lastChunk = trace.findLast((event) => {
          if (event.type !== "tts.chunk" || event.generation_id !== replyGeneration) return false;
          const chunk = event.payload as EventPayloadMap["tts.chunk"];
          return chunk.sentence_index === request.sentence_index && chunk.char_end >= request.char_end;
        });
        const cursor = trace.findLast((event) => event.type === "playback.cursor" && event.generation_id === replyGeneration);
        const played = cursor?.payload as EventPayloadMap["playback.cursor"] | undefined;
        playbackComplete = Boolean(lastChunk && cursor && cursor.at_ms >= lastChunk.at_ms
          && played?.mode === "idle" && played.played_char_index >= request.char_end);
        return playbackComplete;
      }, 240_000);
    }
    const targetCancel = () => trace.slice(interventionStart).find((event) =>
      event.type === "sent:generation.cancel" && sourceGeneration != null
      && (event.payload as EventPayloadMap["generation.cancel"]).target_generation_id === sourceGeneration);
    const cancelDeadline = targetCancel()?.at_ms;
    if (stopping && cancelDeadline !== undefined) {
      const remaining = cancelDeadline + CANCEL_GRACE_MS + STOP_SILENCE_MS - performance.now();
      if (remaining > 0) await sleep(remaining + 20);
    }
    const observedThrough = performance.now();
    const observations = await getJson<Observation>(observationUrl, "POST");
    const intervention = trace.slice(interventionStart);
    const emitted = intervention.filter((event) => event.type === "pi.submit");
    const receivedFinal = intervention.filter((event) => event.type === "asr.final");
    const cancels = intervention.filter((event) => event.type === "sent:generation.cancel");
    const vadStart = intervention.find((event) => event.type === "vad.start")?.at_ms;
    function measureStream() {
      const deltas = intervention.filter((event) => event.type === "pi.text_delta");
      const origin = deltas[0]?.at_ms;
      const softwareAudio = observations.audio.filter((frame) => frame.generation_id === replyGeneration);
      const relativeAudioMs = (ms: number | undefined) => ms === undefined || origin === undefined
        ? null : ms + synchronization.offset - origin;
      const segments = synthesisRequests().map((request) => {
        const { sentence_index, text } = request.payload as EventPayloadMap["tts.synthesize"];
        const frames = softwareAudio.filter((frame) => frame.sentence_index === sentence_index);
        return { sentence_index, text, dispatched_ms: origin === undefined ? null : request.at_ms - origin,
          first_audible_ms: relativeAudioMs(frames[0]?.first_ms), last_audible_ms: relativeAudioMs(frames.at(-1)?.last_ms) };
      });
      return {
        expected_delta_interval_ms: technicalDeltaIntervalMs,
        observed_deltas: deltas.length,
        max_delta_timing_error_ms: deltas.length ? Math.max(...deltas.map((delta) =>
          Math.abs(delta.at_ms - (delta.payload as { target_ms: number }).target_ms))) : null,
        first_request_from_delta_ms: segments[0]?.dispatched_ms ?? null,
        first_audible_from_delta_ms: relativeAudioMs(softwareAudio[0]?.first_ms),
        complete: playbackComplete && deltas.length === technicalDeltas.length
          && segments.length > 1 && segments.every((part) => part.first_audible_ms !== null),
        segments,
        inter_segment_audible_gaps_ms: segments.slice(1).map((part, index) => {
          const last = segments[index]!.last_audible_ms;
          return last === null || part.first_audible_ms === null ? null : part.first_audible_ms - last;
        }),
      };
    }
    const ttsStream = streamedTts ? measureStream() : undefined;
    const oldVoice = observations.audio.filter((frame) => frame.generation_id === sourceGeneration);
    const oldStopped = oldVoice.at(-1)?.last_ms;
    const cancelAt = targetCancel()?.at_ms;
    if (sourceGeneration && cancelAt !== undefined && !cancelled.has(sourceGeneration)) cancelled.set(sourceGeneration, cancelAt);
    const lateChunk = cancelAt !== undefined && intervention.some(
      (event) => event.type === "tts.chunk" && event.generation_id === sourceGeneration && event.at_ms > cancelAt + CANCEL_GRACE_MS,
    );
    const oldReplay = lateChunk || hasStalePlayback(observations.audio, cancelled, synchronization.offset);
    const stopConfirmed = cancelAt !== undefined && oldStopped !== undefined && !oldReplay
      && observedThrough >= cancelAt + CANCEL_GRACE_MS + STOP_SILENCE_MS
      && observedThrough - (oldStopped + synchronization.offset) >= STOP_SILENCE_MS;
    const firstVoice = expectsReply
      ? observations.audio.find((frame) => replyGeneration && frame.generation_id === replyGeneration)?.first_ms
      : observations.audio[0]?.first_ms;
    const contentRequest = synthesisRequests().find((event) => {
      const { text } = event.payload as EventPayloadMap["tts.synthesize"];
      return replyGeneration != null && (streamedTts || text === answer[1] || text === opening[1]);
    });
    const contentSentence = (contentRequest?.payload as EventPayloadMap["tts.synthesize"] | undefined)?.sentence_index;
    const committed = emitted[0]?.at_ms;
    const early = !ignore && committed !== undefined && committed < speechEnd;
    const overlapConfirmed = oldVoice.some((frame) =>
      frame.last_ms + synchronization.offset >= speechStart && frame.first_ms + synchronization.offset <= speechEnd);
    const resumed = keepPlaying ? backchannelResumeMs(oldVoice, speechEnd - synchronization.offset) : null;
    const lastRequest = trace.findLast((event) =>
      sourceGeneration != null && event.type === "sent:tts.synthesize" && event.generation_id === sourceGeneration);
    const completedDuringOverlap = keepPlaying && lastRequest && trace.some((event) => {
      if (event.type !== "playback.cursor" || event.generation_id !== sourceGeneration
        || event.at_ms < speechStart || event.at_ms > speechEnd + RESUME_WINDOW_MS) return false;
      const cursor = event.payload as EventPayloadMap["playback.cursor"];
      const request = lastRequest.payload as EventPayloadMap["tts.synthesize"];
      return request.text === opening[1] && cursor.mode === "idle" && cursor.played_char_index >= request.char_end;
    });
    const context = intervention.find((event) => event.type === "pi.context")?.payload as
      { turnId?: string; heardPrefix?: string; unheardSuffix?: string } | undefined;
    const prefixMatches = Boolean(context?.heardPrefix?.trim() && context?.unheardSuffix?.trim());
    const prefix_recovered = recover && prefixMatches && (!continuous || context?.turnId === source?.turn_id);
    let ok: boolean;
    if (recover) {
      ok = overlapConfirmed && stopConfirmed && cancels.length === 1 && emitted.length === 1
        && prefix_recovered && !early && firstVoice !== undefined;
    } else if (trial.action === "stop") {
      ok = overlapConfirmed && stopConfirmed && cancels.length === 1 && emitted.length === 0;
    } else if (keepPlaying) {
      ok = overlapConfirmed && cancels.length === 0 && emitted.length === 0 && (resumed !== null || Boolean(completedDuringOverlap));
    } else if (ignore) {
      ok = vadStart === undefined && receivedFinal.length === 0 && emitted.length === 0 && firstVoice === undefined;
    } else {
      ok = previousIdle && emitted.length === 1 && firstVoice !== undefined && !early;
    }
    const turnTrace = trace.slice(traceStart);
    const error = turnTrace.some((event) => event.type === "error") ? "Backend reported a protocol or inference error"
      : ttsStream && !ttsStream.complete ? "Streamed TTS did not play every segment before timeout" : null;
    activeSpeech = intervention.findLast((event) => event.type === "tts.chunk") ?? activeSpeech;
    return {
      id: trial.id, action: trial.action, anchor: trial.anchor, ok: ok && !error && !oldReplay, error, trace: turnTrace,
      intervention_trace_start: interventionStart - traceStart,
      intervention_pts_offset_ms, context_submitted_text: contextSubmit ?? null,
      prefix_recovered: recover ? prefix_recovered : null,
      previous_playback_idle: index > 0 && !overlap ? previousIdle : null,
      interrupted_turn_id: context?.turnId ?? null,
      max_jitter_ms, clock_sync_error_ms: synchronization.error_ms, early_commit: early,
      overlap_confirmed: overlap ? overlapConfirmed : null, old_audio_replayed: oldReplay,
      stop_confirmed: stopping ? stopConfirmed : null,
      // Signed offset even on failed stops. A negative value means audio ended before cancel.
      old_audio_after_cancel_ms: cancelAt !== undefined && oldStopped !== undefined
        ? oldStopped + synchronization.offset - cancelAt : null,
      software_resume_ms: keepPlaying && ok ? resumed : null,
      speech_start_ms: ignore ? null : speechStart,
      speech_end_ms: ignore ? null : speechEnd,
      detected_speech: vadStart !== undefined,
      vad_onset_ms: ignore || vadStart === undefined ? null : vadStart - speechStart,
      cancel_sent_ms: stopping && cancelAt !== undefined ? cancelAt - speechStart : null,
      ttfs_ms: !ignore && receivedFinal.length ? receivedFinal.at(-1)!.at_ms - speechEnd : null,
      commit_ms: ignore || committed === undefined ? null : committed - speechEnd,
      software_first_audio_ms: ignore || overlap && !recover || firstVoice === undefined ? null : firstVoice + synchronization.offset - speechEnd,
      reply_generation_id: replyGeneration ?? null,
      content_sentence_index: contentSentence ?? null,
      content_status: (expectsReply ? "missing" : "not_expected") as ReturnType<typeof replyContent> | "not_expected",
      audio_wait_timed_out: audioTimedOut,
      intended_cancel: stopping && overlapConfirmed && sourceGeneration && cancelAt !== undefined
        ? { generation: sourceGeneration, at_ms: cancelAt } : null,
      software_content_first_audio_ms: null as number | null,
      ...(ttsStream && { tts_stream: ttsStream }),
      software_stop_ms: stopping && stopConfirmed && overlapConfirmed && oldStopped !== undefined
        ? oldStopped + synchronization.offset - speechStart : null,
      ...observations,
    };
  }

  const results: Array<Awaited<ReturnType<typeof runTurn>> | { id: string; action: ReplayCase["action"]; anchor: ReplayCase["anchor"]; ok: false; error: string; trace: TraceEvent[] }> = [];
  try {
    if (!await controller.enable(ctx, "handsfree")) throw new Error("Pi controller could not connect");
    await sleep(100);
    if (soakSeconds === undefined) {
      for (const [index, trial] of trials.entries()) results.push(await runTurn(trial, index));
    } else {
      const deadline = performance.now() + soakSeconds * 1000;
      while (performance.now() < deadline) {
        results.push(await runTurn(soakTrial(trials, results.length), results.length));
        if (results.at(-1)?.error) break;
      }
    }
    const last = results.at(-1);
    if (last && "audio" in last && last.reply_generation_id && last.content_sentence_index !== null
      && !last.audio.some((frame) => frame.generation_id === last.reply_generation_id
        && frame.sentence_index === last.content_sentence_index)) {
      // Observe the end of the session without changing inter-turn pacing.
      const query = new URLSearchParams({ generation: last.reply_generation_id, sentence: String(last.content_sentence_index) });
      const { ready } = await getJson<{ ready: boolean }>(`${base}/benchmark/audio-ready?${query}`, "GET", 27_000);
      last.audio_wait_timed_out ||= !ready;
      const tail = await getJson<Observation>(observationUrl, "POST");
      last.audio.push(...tail.audio);
      if (hasStalePlayback(tail.audio, cancelled, synchronization.offset)) {
        last.old_audio_replayed = true;
        last.ok = false;
      }
    }
  } catch (failure) {
    const error = failure instanceof Error ? failure.message : String(failure);
    const unfinished = soakSeconds === undefined ? trials.slice(results.length) : [soakTrial(trials, results.length)];
    for (const [index, trial] of unfinished.entries()) {
      results.push({ id: trial.id, action: trial.action, anchor: trial.anchor, ok: false, error, trace: index === 0 ? trace.slice() : [] });
    }
    const last = results.at(-1);
    if (last && unfinished.length === 0) {
      last.ok = false;
      last.error = error;
    }
  } finally {
    stopped = true;
    controller.shutdown();
  }
  const firstFrames = new Map<string, number>();
  const intendedCancels = new Map<string, number>();
  for (const result of results) {
    if (!("audio" in result)) continue;
    for (const frame of result.audio) {
      const key = `${frame.generation_id}:${frame.sentence_index}`;
      if (!firstFrames.has(key)) firstFrames.set(key, frame.first_ms);
    }
    if (result.intended_cancel && !intendedCancels.has(result.intended_cancel.generation)) {
      intendedCancels.set(result.intended_cancel.generation, result.intended_cancel.at_ms);
    }
  }
  for (const result of results) {
    if (!("audio" in result) || result.content_status === "not_expected") continue;
    const first = firstFrames.get(`${result.reply_generation_id}:${result.content_sentence_index}`);
    const audibleAt = first === undefined ? undefined : first + synchronization.offset;
    result.content_status = replyContent(
      audibleAt, intendedCancels.get(result.reply_generation_id ?? ""), result.audio_wait_timed_out,
    );
    if (result.content_status === "played" && audibleAt !== undefined && result.speech_end_ms !== null) {
      result.software_content_first_audio_ms = audibleAt - result.speech_end_ms;
    } else if (result.content_status !== "interrupted") result.ok = false;
  }
  return results;
}

const [base, casesPath, outPath, mode, profile = "headphones"] = process.argv.slice(2);
if (profile !== "headphones" && profile !== "speakers") throw new Error("Unknown playback profile");
const playbackProfile: PlaybackProfile = profile;
// Toggle only the controller's overlap rules. The service keeps its normal endpoint policy.
const playbackRules = process.argv.slice(7).includes("playback-rules");
const ruleSettings = playbackRules ? { playback_rules: true } : {};
if (!base || !casesPath || !outPath) throw new Error("Expected local API URL, replay cases JSON, and output JSON");
const cases = JSON.parse(await readFile(casesPath, "utf8")) as ReplayCase[];
if (!cases.length) throw new Error("Replay has no cases");
const { voice_settings } = await getJson<{ voice_settings: {
  turn_strategy: TurnStrategy; barge_in: "partial" | "final"; shared_tail?: boolean;
} }>(`${base}/health`);
const streamedTts = mode === "streamed-tts";
if (streamedTts && cases.some((trial) => trial.action !== "respond" || trial.turn_index !== undefined)) {
  throw new Error("Streamed TTS requires standalone respond cases");
}
const [warmup] = await runSession(base, [{ ...cases[0]!, id: "warmup" }], false, undefined, streamedTts);
if (mode !== undefined && mode !== "" && !streamedTts) {
  const seconds = Number(mode);
  if (!Number.isFinite(seconds) || seconds <= 0) throw new Error("Expected positive soak seconds");
  const started = performance.now();
  const samples = await runSession(base, cases, true, seconds);
  await writeFile(outPath, JSON.stringify({ ...ruleSettings, warmup, samples, soak_elapsed_ms: performance.now() - started }, null, 2) + "\n");
} else {
  const samples = [];
  for (let index = 0; index < cases.length;) {
    const first = cases[index]!;
    let after = index + 1;
    while (first.turn_index !== undefined && cases[after]?.turn_index !== undefined && cases[after]?.session_id === first.session_id) after += 1;
    samples.push(...await runSession(base, cases.slice(index, after), index === 0, undefined, streamedTts));
    index = after;
  }
  await writeFile(outPath, JSON.stringify({ ...ruleSettings, warmup, samples }, null, 2) + "\n");
}
