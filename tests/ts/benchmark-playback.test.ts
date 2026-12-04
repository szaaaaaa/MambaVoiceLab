import { expect, it } from "vitest";
import { backchannelResumeMs, hasStalePlayback, replyContent } from "../../evaluation/end_to_end/replay_playback.js";

const span = (first_ms: number, last_ms: number, generation_id = "old") =>
  ({ first_ms, last_ms, generation_id, sentence_index: 1 });

it("rejects buffered old audio crossing the cancellation deadline, including a span that started before it", () => {
  const cancelled = new Map([["old", 1100]]);
  expect(hasStalePlayback([span(1090, 1120), span(2000, 2019)], cancelled, 0)).toBe(true);
  expect(hasStalePlayback([span(1190, 1209)], cancelled, 0)).toBe(true);
  expect(hasStalePlayback([span(1170, 1189), span(2000, 2019, "replacement")], cancelled, 0)).toBe(false);
});

it("only counts audible continuation within the backchannel recovery window", () => {
  expect(backchannelResumeMs([span(1000, 1019)], 1300)).toBeNull();
  expect(backchannelResumeMs([span(2310, 2329)], 1300)).toBeNull();
  expect(backchannelResumeMs([span(1290, 1309)], 1300)).toBe(0);
  expect(backchannelResumeMs([span(1400, 1419)], 1300)).toBe(100);
});

it("requires content audio unless the next scripted interruption cancelled that reply", () => {
  expect(replyContent(undefined, undefined, false)).toBe("missing");
  expect(replyContent(undefined, undefined, true)).toBe("timeout");
  expect(replyContent(undefined, 1300, false)).toBe("interrupted");
  expect(replyContent(1400, 1300, false)).toBe("interrupted");
  expect(replyContent(1100, 1300, false)).toBe("played");
});
