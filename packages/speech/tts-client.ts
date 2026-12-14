/**
 * Speakable text sanitizer & adaptive sentence buffer for streaming TTS (PRD §4.7, FR-32).
 * Guarantees code blocks, raw tool JSON, and internal reasoning never enter TTS playback.
 */

export interface SentenceSegment {
  readonly sentenceIndex: number;
  readonly text: string;
  readonly charStart: number;
  readonly charEnd: number;
}

export interface SentenceBufferConfig {
  firstClauseMinChars?: number;
  secondClauseMinChars?: number;
  sentenceMinChars?: number;
  maxBufferChars?: number;
  skipWaitPreamble?: boolean;
}

// Keep standalone acknowledgements, questions and specific actions.
const WAIT_PREAMBLE = /^\s*(?:我(?:来)?(?:看看|看一下)(?:这个问题)?|请稍等(?:一下)?|稍等一下|让我看一下|let me (?:check|take a look))[。.!！]\s*/iu;

/** Strips non-speakable artifacts from LLM output while keeping natural prose intact. */
export function sanitizeForSpeech(input: string): string {
  return input
    .replace(/<think>[\s\S]*?<\/think>/gi, " ")
    .replace(/```[\s\S]*?```/g, " ")
    .replace(/`[^`]+`/g, " ")
    .replace(/!\[[^\]]*\]\([^)]*\)/g, " ")
    .replace(/\[([^\]]+)\]\([^)]*\)/g, "$1")
    .replace(/https?:\/\/\S+/g, " ")
    .replace(/\{[\s\S]*?"(?:tool|command|path|args)"[\s\S]*?\}/g, " ")
    .replace(/[*_~#>|]/g, " ")
    .replace(/\s+/g, " ");
}

/**
 * Incrementally consumes streamed LLM text deltas, suppresses fenced code / <think> blocks
 * across chunk boundaries, and emits low-latency speakable clauses with exact character offsets.
 */
export class SentenceBuffer {
  private readonly firstClauseMinChars: number;
  private readonly sentenceMinChars: number;
  private readonly maxBufferChars: number;

  private rawPending = "";
  private speakablePending = "";
  private inCodeFence = false;
  private inlineCodeDelimiter = "";
  private inThinkTag = false;
  private sentenceIndex = 0;
  private emittedChars = 0;

  constructor(private readonly config: SentenceBufferConfig = {}) {
    this.firstClauseMinChars = config.firstClauseMinChars ?? 12;
    this.sentenceMinChars = config.sentenceMinChars ?? 24;
    this.maxBufferChars = config.maxBufferChars ?? 220;
  }

  pushDelta(rawDelta: string): SentenceSegment[] {
    if (!rawDelta) return [];
    this.rawPending += rawDelta;
    this.consumeRawIntoSpeakable();
    return this.extractReadySegments(false);
  }

  get hasSpeakableText(): boolean {
    return this.emittedChars > 0 || this.speakablePending.trim().length > 0;
  }

  flush(): SentenceSegment[] {
    this.consumeRawIntoSpeakable(true);
    return this.extractReadySegments(true);
  }

  reset(): void {
    this.rawPending = "";
    this.speakablePending = "";
    this.inCodeFence = false;
    this.inlineCodeDelimiter = "";
    this.inThinkTag = false;
    this.sentenceIndex = 0;
    this.emittedChars = 0;
  }

  private consumeRawIntoSpeakable(forceEnd = false): void {
    while (this.rawPending.length > 0) {
      if (this.inCodeFence) {
        const closeIdx = this.rawPending.indexOf("```");
        if (closeIdx === -1) {
          this.rawPending = forceEnd ? "" : this.rawPending.slice(-2);
          return;
        }
        this.rawPending = this.rawPending.slice(closeIdx + 3);
        this.inCodeFence = false;
        continue;
      }

      if (this.inThinkTag) {
        const closeIdx = this.rawPending.toLowerCase().indexOf("</think>");
        if (closeIdx === -1) {
          this.rawPending = forceEnd ? "" : this.rawPending.slice(-7);
          return;
        }
        this.rawPending = this.rawPending.slice(closeIdx + 8);
        this.inThinkTag = false;
        continue;
      }

      if (this.inlineCodeDelimiter) {
        const closeIdx = this.rawPending.indexOf(this.inlineCodeDelimiter);
        if (closeIdx === -1) {
          this.rawPending = !forceEnd && this.inlineCodeDelimiter.length === 2 && this.rawPending.endsWith("`") ? "`" : "";
          return;
        }
        this.rawPending = this.rawPending.slice(closeIdx + this.inlineCodeDelimiter.length);
        this.inlineCodeDelimiter = "";
        continue;
      }

      const marker = /```|``?|<think>/i.exec(this.rawPending);
      if (marker) {
        const token = marker[0].toLowerCase();
        this.appendClean(this.rawPending.slice(0, marker.index));
        this.rawPending = this.rawPending.slice(marker.index);
        if (token.startsWith("`") && token.length < 3 && token === this.rawPending && !forceEnd) return;
        this.rawPending = this.rawPending.slice(token.length);
        if (token === "```") this.inCodeFence = true;
        else if (token === "<think>") this.inThinkTag = true;
        else this.inlineCodeDelimiter = token;
        continue;
      }

      const suffix = this.rawPending.slice(this.rawPending.lastIndexOf("<")).toLowerCase();
      const keepTail = suffix.startsWith("<") && "<think>".startsWith(suffix) ? suffix.length : 0;
      const safeLen = this.rawPending.length - keepTail;
      this.appendClean(this.rawPending.slice(0, safeLen));
      this.rawPending = forceEnd ? "" : this.rawPending.slice(safeLen);
      return;
    }
  }

  private appendClean(text: string): void {
    const cleaned = sanitizeForSpeech(text);
    if (!cleaned) return;
    if (this.speakablePending.endsWith(" ") && cleaned.startsWith(" ")) {
      this.speakablePending += cleaned.slice(1);
    } else {
      this.speakablePending += cleaned;
    }
  }

  private extractReadySegments(flushAll: boolean): SentenceSegment[] {
    const out: SentenceSegment[] = [];

    if (this.config.skipWaitPreamble && this.sentenceIndex === 0) {
      const lead = WAIT_PREAMBLE.exec(this.speakablePending);
      if (lead) {
        const rest = this.speakablePending.slice(lead[0].length);
        if (/[\p{L}\p{N}]/u.test(rest)) this.speakablePending = rest;
        else if (!flushAll) return out;
      }
    }

    while (this.speakablePending.trim().length > 0) {
      const isFirst = this.sentenceIndex === 0;
      // If the opening is short, queue the next Chinese clause before playback catches up.
      const follow = this.sentenceIndex === 1 && this.emittedChars <= 11 ? this.config.secondClauseMinChars : undefined;
      const minChars = isFirst ? this.firstClauseMinChars : follow ?? this.sentenceMinChars;
      const boundaryRegex = isFirst ? /[.!?。！？,，;:；：\n]/ : follow ? /[!?。！？，；：\n]/ : /[.!?。！？\n]/;

      let cutIdx = -1;
      if (this.speakablePending.length >= minChars) {
        const searchSlice = this.speakablePending.slice(minChars - 1);
        const match = boundaryRegex.exec(searchSlice);
        if (match) {
          cutIdx = minChars - 1 + match.index + 1;
        } else if (this.speakablePending.length >= this.maxBufferChars) {
          const lastSpace = this.speakablePending.lastIndexOf(" ", this.maxBufferChars);
          cutIdx = lastSpace > minChars ? lastSpace + 1 : this.maxBufferChars;
        }
      }

      if (cutIdx === -1) {
        if (!flushAll) break;
        cutIdx = this.speakablePending.length;
      }

      const segmentText = this.speakablePending.slice(0, cutIdx).trim();
      this.speakablePending = this.speakablePending.slice(cutIdx).trimStart();

      if (segmentText.length > 0) {
        const charStart = this.emittedChars;
        const charEnd = charStart + segmentText.length;
        this.emittedChars = charEnd + 1; // +1 accounts for inter-sentence space.
        out.push({
          sentenceIndex: this.sentenceIndex,
          text: segmentText,
          charStart,
          charEnd,
        });
        this.sentenceIndex += 1;
      }
    }

    return out;
  }
}
