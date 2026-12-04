"""Audit the fixed ASCEND ASR holdout against registered regression inventories."""

import argparse
import json
from collections import Counter
from pathlib import Path, PurePosixPath

from evaluation.acceptance import keys
from evaluation.asr.build_ascend_corpus import REVISION, SPLITS, verify_ascend
from evaluation.asr.build_qwen3_corpus import read_rows, sha256


def source_rows(shard, split):
    if sha256(shard) != SPLITS[split][0]:
        raise ValueError(f"Unexpected official ASCEND {split} shard")
    import pyarrow.parquet as pq

    table = pq.read_table(shard, columns=["id", "path", "original_speaker_id", "session_id"])
    return {row["id"]: row for row in table.to_pylist()}


def identities(row, official):
    if row.get("source") != "ascend":
        return set(keys(row, True))
    sample_id = row.get("id", row.get("sample_id", ""))
    split, source_id = row.get("source_split"), row.get("source_id")
    if not split and sample_id.startswith("ascend-val-"):
        split, source_id = "validation", sample_id.removeprefix("ascend-val-")
    try:
        source = official[split][source_id]
    except KeyError as exc:
        raise ValueError(f"Missing official ASCEND source for {sample_id}") from exc
    speaker = f"ascend-speaker-{source['original_speaker_id']}"
    normalized = dict(
        row,
        speaker_id=speaker,
        session_id=f"{speaker}-session-{source['session_id']}",
        source_id=f"{split}:{source_id}",
    )
    return {*keys(normalized, True), ("ascend_original_clip", PurePosixPath(source["path"]).name)}


def audit(held_out, validation_shard, test_shard, used):
    manifest = held_out / "manifest.jsonl"
    if sha256(manifest) != SPLITS["test"][1]:
        raise ValueError("Audit expects the frozen ASCEND test cohort")
    selected = read_rows(manifest)
    verify_ascend(held_out, selected)
    official = {"validation": source_rows(validation_shard, "validation"), "test": source_rows(test_shard, "test")}
    held_keys = {item for row in selected for item in identities(row, official)}
    held_unqualified = {item for row in selected for item in keys(row, False)}
    inventories, collisions = [], {}
    for path in used:
        rows = read_rows(path)
        digest = sha256(path)
        compared = {item for row in rows for item in identities(row, official)}
        overlap = Counter(kind for kind, _ in held_keys & compared)
        if digest == SPLITS["validation"][1]:
            unqualified = {item for row in rows for item in keys(row, False)}
            collisions = dict(sorted(Counter(kind for kind, _ in held_unqualified & unqualified).items(), reverse=True))
        inventories.append(dict(corpus=path.parent.name, sha256=digest, rows=len(rows), overlap=dict(overlap)))
    if SPLITS["validation"][1] not in {row["sha256"] for row in inventories}:
        raise ValueError("Register the frozen ASCEND validation manifest as used data")
    return dict(
        protocol="voice-agent-ascend-held-out-audit-v1",
        source_revision=REVISION,
        manifest_sha256=SPLITS["test"][1],
        samples=len(selected),
        held_out_speakers=dict(Counter(row["speaker_id"] for row in selected)),
        compared=inventories,
        repeated_unqualified_numbers=collisions,
        identity=dict(
            source_item="source, official split and row ID",
            session="ordinal within speaker recording",
            original_clip="original WAV basename from the verified official shards",
        ),
        limitation="The metadata does not identify speaker pairs or source-model pretraining.",
        verdict="overlap" if any(row["overlap"] for row in inventories) else "no_overlap_in_registered_manifests",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("held-out", "validation-shard", "test-shard", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--used", type=Path, action="append", required=True)
    args = parser.parse_args()
    report = audit(args.held_out, args.validation_shard, args.test_shard, args.used)
    with args.out.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
        file.write("\n")
    raise SystemExit(report["verdict"] == "overlap")
