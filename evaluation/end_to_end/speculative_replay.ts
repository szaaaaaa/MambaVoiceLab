import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFile, writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";
import { SpeculativeGenerationController, tokenOverlapSimilarity } from "@voice-agent/interaction";

const [out, mode, provenancePath, lockedController, ...extraArgs] = process.argv.slice(2);
if (!out || extraArgs.length || (mode && (mode !== "--held-out" || !provenancePath || !lockedController))) {
  throw new Error("Usage: speculative_replay.ts OUT [--held-out PROVENANCE LOCKED_CONTROLLER_SHA256]");
}
const sha256 = (data: Buffer) => createHash("sha256").update(data).digest("hex");
const controllerHash = sha256(await readFile(new URL("../../packages/interaction/speculative.ts", import.meta.url)));
const engineering = await readFile(new URL("./speculative_cases.tsv", import.meta.url));
const provenanceBytes = mode ? await readFile(provenancePath!) : null;
const provenance = provenanceBytes ? JSON.parse(provenanceBytes.toString("utf8")) : null;
if (mode) {
  assert.equal(controllerHash, lockedController, "Controller changed after holdout registration");
  assert.equal(provenance?.protocol, "speculative-held-out-transcript-v1");
  assert.equal(provenance.excluded_engineering_sha256, sha256(engineering), "Engineering fixtures changed");
}
const fixture = provenance ? await readFile(join(dirname(provenancePath!), "cases.tsv")) : engineering;
const fixtureHash = sha256(fixture);
if (provenance) assert.equal(fixtureHash, provenance.cases_sha256, "Held-out fixtures changed");
const [header, ...lines] = fixture.toString("utf8").trimEnd().split(/\r?\n/);
assert.equal(header, "id\tstratum\tpartial\tfinal\tprobability\texpected");
const trials = lines.map((line) => {
  const [id, stratum, partial, final, confidence, expected, ...extra] = line.split("\t");
  const probability = Number(confidence);
  assert.ok(id && stratum && partial && final && extra.length === 0 && confidence && probability >= 0 && probability <= 1,
    `Invalid speculative trial: ${id}`);
  assert.ok(expected === "adopt" || expected === "discard" || expected === "skip", `Invalid expectation: ${id}`);
  return { id, stratum, partial, final, probability, expected };
});
assert.equal(trials.length, provenance ? provenance.cases : 60);
assert.equal(new Set(trials.map(({ id }) => id)).size, trials.length);
const expectedCounts = Object.fromEntries(
  ["adopt", "discard", "skip"].map((expected) => [expected, trials.filter((trial) => trial.expected === expected).length]),
);
let intentGroups: number | undefined;
if (provenance) {
  const groups = new Map<string, Set<string>>();
  for (const { id, stratum } of trials) {
    const match = /^spec-held-(\d+)-(.+)$/.exec(id);
    assert.ok(match && match[2] === stratum, `Missing held-out intent group: ${id}`);
    const strata = groups.get(match[1]!) ?? new Set<string>();
    strata.add(stratum);
    groups.set(match[1]!, strata);
  }
  assert.deepEqual(expectedCounts, provenance.expected_counts);
  assert.equal(groups.size, provenance.independent_intent_groups);
  assert.ok([...groups.values()].every((strata) => strata.size === 4), "Incomplete held-out intent group");
  intentGroups = groups.size;
}

const cases = trials.map((trial) => {
  const { id, partial, final, probability } = trial;
  const controller = new SpeculativeGenerationController();
  const similarity = tokenOverlapSimilarity(partial, final);
  if (!controller.shouldTrigger(probability, partial)) {
    return { ...trial, actual: "skip", similarity, isolated: true };
  }
  const candidate = controller.startCandidate(id, "draft", partial);
  const buffered = controller.bufferDelta(candidate.generationId, "固定评测草稿");
  const isolated = buffered && !candidate.allowExternalTools && !candidate.committed && !candidate.discarded;
  const result = controller.confirmFinalTranscript(final);
  assert.equal(controller.getActiveCandidate(), null);
  assert.equal(result.hit ? candidate.committed : candidate.abortController.signal.aborted, true);
  assert.equal(result.deltas.length, result.hit ? 1 : 0);
  return { ...trial, actual: result.hit ? "adopt" : "discard", similarity, isolated };
});

const byStratum: Record<string, { cases: number; correct: number }> = {};
for (const { stratum, expected, actual } of cases) {
  const counts = byStratum[stratum] ??= { cases: 0, correct: 0 };
  counts.cases++;
  counts.correct += Number(expected === actual);
}
const report = {
  protocol: "speculative-controller-transcript-v2",
  split: provenance ? "acceptance" : "regression",
  fixtures_sha256: fixtureHash,
  controller_sha256: controllerHash,
  ...(provenanceBytes ? { provenance_sha256: sha256(provenanceBytes), intent_groups: intentGroups } : {}),
  expected_counts: expectedCounts,
  candidates_started: cases.filter(({ actual }) => actual !== "skip").length,
  correct_adoptions: cases.filter(({ expected, actual }) => expected === "adopt" && actual === "adopt").length,
  invalid_adoptions: cases.filter(({ expected, actual }) => expected !== "adopt" && actual === "adopt").map(({ id }) => id),
  missed_adoptions: cases.filter(({ expected, actual }) => expected === "adopt" && actual !== "adopt").map(({ id }) => id),
  isolation_failures: cases.filter(({ isolated }) => !isolated).map(({ id }) => id),
  by_stratum: byStratum,
  cases,
};

await writeFile(out, JSON.stringify(report, null, 2) + "\n", { flag: "wx" });
