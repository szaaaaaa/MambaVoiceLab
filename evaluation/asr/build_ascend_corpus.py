"""Freeze Chinese-dominant mixed speech from the official ASCEND validation and test shards."""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import soundfile as sf
from filelock import FileLock

from evaluation.asr.build_qwen3_corpus import read_rows, sha256, verify_wav
from evaluation.asr.mixed_metrics import mixed_tokens

REVISION = "737e9800ae31be9932ba8464c80366559bd28424"
SHARD_SHA256 = "3bdec53d2abfd3dd4f0d86a6df4e27e60f20660edc9b66055ae0ef8ec05cf7e2"
MANIFEST_SHA256 = "f082158b65812b93d7a5543fc0da51d25e3f7fc1c6846ad021f8add415cc4594"
CORPUS = Path("data/eval_sets/asr/ascend-zh-mixed-v1")
HELD_OUT = Path("data/eval_sets/asr/ascend-zh-mixed-held-out-v1")
SPLITS = {
    "validation": (SHARD_SHA256, MANIFEST_SHA256, 137, {7, 12, 20}),
    "test": (
        "a4c81d2b5ed6124f052089a695972808c16e0ce0c365ec9773c5d1a8fcf043a7",
        "7141397c24b690df49000d5b68cfd0ef5ecd791c85672d23b1bc95fc5547f9b0",
        200,
        {3, 17},
    ),
}


def eligible(row):
    text = row["transcription"]
    return (
        row["language"] == "mixed"
        and "[" not in text
        and len(re.findall(r"[\u3400-\u9fff]", text)) > len(re.findall(r"[a-zA-Z]+", text)) > 0
    )


def verify_ascend(directory, rows):
    split = rows[0].get("source_split") if rows else None
    if split not in SPLITS:
        raise ValueError("Unknown ASCEND source split")
    _, manifest_digest, count, speakers = SPLITS[split]
    if sha256(directory / "manifest.jsonl") != manifest_digest:
        raise ValueError("The ASCEND evaluation manifest differs from the frozen release")
    if (
        len(rows) != count
        or len({row["id"] for row in rows}) != count
        or {row["speaker_id"] for row in rows} != speakers
    ):
        raise ValueError("Unexpected ASCEND sample count or duplicate IDs")
    for row in rows:
        if (row["source"], row["source_revision"], row["source_split"]) != ("ascend", REVISION, split):
            raise ValueError(f"Unexpected ASCEND metadata for {row['id']}")
        verify_wav(directory, row)


def select_held_out(items, used):
    texts = {tuple(mixed_tokens(row["text"])) for row in used}
    audio_hashes = {row["sha256"] for row in used}
    speakers = {row["speaker_id"] for row in used}
    groups = defaultdict(list)
    for row in items:
        text = tuple(mixed_tokens(row["transcription"]))
        audio = hashlib.sha256(row["audio"]["bytes"]).hexdigest()
        speaker = row["original_speaker_id"]
        if speaker not in speakers and text not in texts and audio not in audio_hashes:
            groups[speaker].append(row)
    if set(groups) != SPLITS["test"][3] or any(len(group) < 100 for group in groups.values()):
        raise ValueError("ASCEND test does not have 100 eligible items per held-out speaker")
    selected = {
        row["id"]
        for group in groups.values()
        for row in sorted(
            group, key=lambda item: hashlib.sha256(f"voice-agent-ascend-test-v1:{item['id']}".encode()).digest()
        )[:100]
    }
    return [row for row in items if row["id"] in selected]


def build(shard, directory, split="validation", regression=CORPUS):
    directory.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(directory) + ".lock", timeout=0):
        if directory.exists():
            rows = read_rows(directory / "manifest.jsonl")
            verify_ascend(directory, rows)
            if rows[0]["source_split"] != split:
                raise ValueError(f"Existing directory contains a different ASCEND split: {directory}")
            return rows
        if not shard or sha256(shard) != SPLITS[split][0]:
            raise ValueError(f"Provide the official ASCEND {split} parquet at revision {REVISION}")
        import pyarrow.parquet as pq

        items = [
            item
            for batch in pq.ParquetFile(shard).iter_batches(batch_size=32)
            for item in batch.to_pylist()
            if eligible(item)
        ]
        if split == "test":
            used = read_rows(regression / "manifest.jsonl")
            if not used or used[0]["source_split"] != "validation":
                raise ValueError("Provide the frozen ASCEND validation corpus for the holdout audit")
            verify_ascend(regression, used)
            items = select_held_out(items, used)
        with TemporaryDirectory(dir=directory.parent) as tmp:
            stage = Path(tmp) / "corpus"
            stage.mkdir()
            rows = []
            prefix = "ascend-val-" if split == "validation" else "ascend-test-"
            for item in items:
                sample_id = prefix + item["id"]
                path = stage / (sample_id + ".wav")
                path.write_bytes(item["audio"]["bytes"])
                rows.append(
                    dict(
                        id=sample_id,
                        wav=path.name,
                        sha256=sha256(path),
                        samples=sf.info(path).frames,
                        category="mixed",
                        language="Chinese-English",
                        text=item["transcription"],
                        source="ascend",
                        source_id=item["id"],
                        source_revision=REVISION,
                        source_split=split,
                        speaker_id=item["original_speaker_id"],
                        session_id=item["session_id"],
                        topic=item["topic"],
                    )
                )
            (stage / "manifest.jsonl").write_text(
                "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
                encoding="utf-8",
                newline="\n",
            )
            verify_ascend(stage, rows)
            stage.rename(directory)
            return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--split", choices=SPLITS, default="validation")
    parser.add_argument(
        "--regression", type=Path, default=CORPUS, help="Frozen ASCEND validation corpus used for overlap checks"
    )
    args = parser.parse_args()
    rows = build(
        args.parquet, args.out or (CORPUS if args.split == "validation" else HELD_OUT), args.split, args.regression
    )
    print(
        json.dumps(
            {
                "samples": len(rows),
                "speakers": len({row["speaker_id"] for row in rows}),
                "topics": Counter(row["topic"] for row in rows),
            }
        )
    )
