"""Build or verify a local ASCEND train-only speech/text manifest from the repository root."""

import argparse
import hashlib
import json
import re
import wave
from collections import Counter
from io import BytesIO
from pathlib import Path

from evaluation.asr.build_ascend_corpus import CORPUS, HELD_OUT, REVISION, SPLITS, verify_ascend
from evaluation.asr.build_qwen3_corpus import read_rows, sha256
from evaluation.asr.mixed_metrics import mixed_tokens

RAW = Path("data/raw/ascend")
SHARDS = {
    "train-00000-of-00003.parquet": "3d66ba76f324e0711b779cfb01ee4e772a24a929e1d77a2063cde0506f75976f",
    "train-00001-of-00003.parquet": "569f84f771c3637ca8535bd35e10e62feed2c240833534711909a9c04f51e589",
    "train-00002-of-00003.parquet": "aa76b7ef4a74ff111fd1d2573d0b69e6b6f901df6054618d8e5658a7a394523e",
}
PRIOR = Path("data/splits/ascend-sensevoice-expanded-v1/train.jsonl")
PRIOR_SHA256 = "ea48a8f9bc4e4d511abeb03d6a97e977d84d7f8b75fd1d4cb491b61f128a4eab"
AUDIO = Path("data/processed/ascend-alignment-v1")
MANIFEST = Path("data/splits/ascend-alignment-v1/train.jsonl")
SNAPSHOT = MANIFEST.with_name("snapshot.json")


def records():
    import pyarrow.parquet as pq

    for name, expected in SHARDS.items():
        path = RAW / name
        if sha256(path) != expected:
            raise ValueError(f"Changed ASCEND training shard: {path}")
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64):
            for item in batch.to_pylist():
                yield name, item


def protected():
    from training.alignment_corpus import key, protected_texts, target_keys

    texts = protected_texts() | target_keys()
    hashes = set()
    for directory in (CORPUS, HELD_OUT):
        rows = read_rows(directory / "manifest.jsonl")
        verify_ascend(directory, rows)
        texts.update(key(r["text"]) for r in rows)
        hashes.update(r["sha256"] for r in rows)
    return texts, hashes


def prior_rows():
    if sha256(PRIOR) != PRIOR_SHA256:
        raise ValueError("Changed ASCEND expanded train inventory")
    return {row["id"]: row for row in read_rows(PRIOR)}


def candidate(shard, item, prior):
    source_id = item["id"]
    speaker = item["original_speaker_id"]
    if shard not in SHARDS or not re.fullmatch(r"[0-9]{5}", source_id) or any(speaker in s[3] for s in SPLITS.values()):
        raise ValueError("Not an official ASCEND training source")
    sample_id = f"ascend-train-{source_id}"
    data = item["audio"]["bytes"]
    digest = hashlib.sha256(data).hexdigest()
    with wave.open(BytesIO(data)) as wav:
        n = wav.getnframes()
        if wav.getparams()[:3] != (1, 2, 16000) or not 0 < n <= 30 * 16000:
            raise ValueError(f"Invalid mono PCM16 WAV: {sample_id}")
        pcm = wav.readframes(n)
        if len(pcm) != 2 * n or not any(pcm):
            raise ValueError(f"Truncated or silent WAV: {sample_id}")
    text = item["transcription"]
    path = AUDIO / f"{sample_id}.wav"
    if sample_id in prior:
        old = prior[sample_id]
        path = Path(old["path"])
        if (
            old["source_split"],
            old["source_revision"],
            old["source_shard"],
            old["text"],
            old["speaker_id"],
            old["session_id"],
            old["samples"],
            old["sha256"],
        ) != ("train", REVISION, shard, text, speaker, item["session_id"], n, digest) or sha256(path) != digest:
            raise ValueError(f"Prior WAV or metadata differs from ASCEND train: {sample_id}")
    return dict(
        sample_id=sample_id,
        group_id=sample_id,
        split="train",
        source="ascend",
        source_id=source_id,
        source_split="train",
        source_revision=REVISION,
        source_shard=shard,
        speaker_id=speaker,
        speaker=f"ascend-speaker-{speaker}",
        session_id=f"ascend-speaker-{speaker}-session-{item['session_id']}",
        language=item["language"],
        text=text,
        samples=n,
        wav=path.as_posix(),
        sha256=digest,
    )


def plan():
    from training.alignment_corpus import family, key

    texts, hashes = protected()
    texts = {family(t) for t in texts}
    blocked = hashlib.sha256(json.dumps(sorted(texts), ensure_ascii=False).encode()).hexdigest()
    prior = prior_rows()
    candidates, excluded = {}, Counter()
    for shard, item in records():
        if item["language"] not in ("zh", "mixed"):
            excluded["other_language"] += 1
            continue
        row = candidate(shard, item, prior)
        if row["sample_id"] in candidates:
            raise ValueError("Duplicate ASCEND train source ID")
        candidates[row["sample_id"]] = row
    if not prior.keys() <= candidates.keys():
        raise ValueError("Missing prior ASCEND training source")

    rows, seen_texts, seen_audio = [], set(), set()
    for name in dict.fromkeys([*prior, *candidates]):
        row = candidates[name]
        text = row["text"]
        normalized = family(key(text))
        if "[" in text or not re.search(r"[\u3400-\u9fff]", text):
            excluded["unknown_or_no_chinese"] += 1
        elif not normalized or not 8000 <= row["samples"] <= 240000 or len(mixed_tokens(text)) < 2:
            excluded["duration_or_length"] += 1
        elif row["sha256"] in hashes:
            excluded["protected_audio"] += 1
        elif normalized in texts:
            excluded["protected_text"] += 1
        elif normalized in seen_texts or row["sha256"] in seen_audio:
            excluded["duplicate_train"] += 1
        else:
            seen_texts.add(normalized)
            seen_audio.add(row["sha256"])
            rows.append(row)
    if not rows:
        raise ValueError("No eligible ASCEND training pairs")
    snapshot = dict(
        dataset="CAiRE/ASCEND",
        revision=REVISION,
        split="train",
        license="CC-BY-SA-4.0",
        license_url="https://creativecommons.org/licenses/by-sa/4.0/",
        card=f"https://huggingface.co/datasets/CAiRE/ASCEND/blob/{REVISION}/README.md",
        citation="Lovenia et al., ASCEND, LREC 2022",
        changes="Filtered train rows; unmodified audio and transcription.",
        shards=SHARDS,
        prior_sha256=PRIOR_SHA256,
        blocked_texts_sha256=blocked,
        evaluation_manifests={k: s[1] for k, s in SPLITS.items()},
        excluded=excluded,
        count=len(rows),
        reused=sum(r["sample_id"] in prior for r in rows),
        languages=Counter(r["language"] for r in rows),
        speakers=sorted({r["speaker_id"] for r in rows}),
        sessions=len({r["session_id"] for r in rows}),
        seconds=sum(r["samples"] for r in rows) / 16000,
    )
    return rows, snapshot


def prepare(*, build):
    rows, snapshot = plan()
    content = "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows).encode()
    snapshot["manifest_sha256"] = hashlib.sha256(content).hexdigest()
    if build and not MANIFEST.exists():
        AUDIO.mkdir(parents=True, exist_ok=True)
        new = {r["source_id"]: Path(r["wav"]) for r in rows if Path(r["wav"]).parent == AUDIO}
        for _, item in records():
            path = new.get(item["id"])
            if path and not path.exists():
                with path.open("xb") as f:
                    f.write(item["audio"]["bytes"])
    for row in rows:
        if sha256(Path(row["wav"])) != row["sha256"]:
            raise ValueError(f"Changed ASCEND training audio: {row['sample_id']}")
    if build and not MANIFEST.exists():
        MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        with SNAPSHOT.open("x", encoding="utf-8") as f:
            json.dump(snapshot, f, indent=2)
        with MANIFEST.open("xb") as f:
            f.write(content)
    if MANIFEST.read_bytes() != content or json.loads(SNAPSHOT.read_bytes()) != snapshot:
        raise ValueError("Changed ASCEND alignment manifest or snapshot")
    return rows


def build():
    return prepare(build=True)


def verify():
    return prepare(build=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "verify"))
    args = parser.parse_args()
    print(len(build() if args.action == "build" else verify()), MANIFEST, sha256(MANIFEST))
