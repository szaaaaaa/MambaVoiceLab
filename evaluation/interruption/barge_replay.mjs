// Replay only the decisions the session makes while playback is active.
// Timing and the PCM source never enter HybridTurnManager as reference labels.
import { readFileSync } from "node:fs";
import { HybridTurnManager, isPureStopCommand } from "../../packages/interaction/turn-manager.ts";

const manager = new HybridTurnManager({ strategy: "hybrid", sharedTail: process.argv.includes("--playback-rules") });

function decide(text, duration, partial) {
  return manager.evaluate({
    assistantSpeaking: true,
    transcript: text,
    speechDurationMs: duration,
    silenceDurationMs: partial ? 0 : 260,
    streamingPartial: partial,
    vadInSpeech: partial,
  });
}

function replay({ updates, final, duration, end }) {
  const first = updates.find(({ text, speech }) =>
    text.trim() && decide(text, speech, true).event === "INTERRUPTION");
  const last = final.trim() && decide(final, duration, false);
  const cancel = Boolean(last && !["BACKCHANNEL", "NOISE"].includes(last.event)
    && last.action !== "resume_playback");
  const stop = isPureStopCommand(final) || manager.isPlaybackStop(final);
  const outcome = !cancel ? "keep_playing" : stop ? "stop" : "interrupt_then_respond";
  const base = { action: outcome, at: cancel ? end : null, source: last ? last.source : "empty" };
  const early = first ? {
    action: !final.trim() || stop ? "stop" : "interrupt_then_respond",
    at: first.at,
    source: decide(first.text, first.speech, true).source,
  } : base;
  return { final: base, partial: early };
}

const batch = JSON.parse(readFileSync(0, "utf8"));
process.stdout.write(JSON.stringify(batch.map(replay)));
