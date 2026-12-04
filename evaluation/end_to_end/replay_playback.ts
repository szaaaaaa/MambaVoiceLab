export const CANCEL_GRACE_MS = 100;
export const STOP_SILENCE_MS = 200;
export const RESUME_WINDOW_MS = 1000;

export interface AudioSpan {
  first_ms: number;
  last_ms: number;
  generation_id: string;
  sentence_index: number | null;
}

export function hasStalePlayback(audio: AudioSpan[], cancelled: ReadonlyMap<string, number>, offset: number): boolean {
  return audio.some((span) => {
    const at = cancelled.get(span.generation_id);
    return at !== undefined && span.last_ms + offset > at + CANCEL_GRACE_MS;
  });
}

export function backchannelResumeMs(audio: AudioSpan[], speechEnd: number): number | null {
  const resumed = audio.find((span) => span.last_ms >= speechEnd && span.first_ms <= speechEnd + RESUME_WINDOW_MS);
  return resumed ? Math.max(0, resumed.first_ms - speechEnd) : null;
}

export function replyContent(firstAudio: number | undefined, intendedCancel: number | undefined, timedOut: boolean) {
  if (firstAudio !== undefined && (intendedCancel === undefined || firstAudio < intendedCancel)) return "played";
  if (intendedCancel !== undefined) return "interrupted";
  return timedOut ? "timeout" : "missing";
}
