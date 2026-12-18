"""Prepare E14's Mandarin reading and assistant-response splits. No model inference."""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from evaluation.asr.build_qwen3_corpus import sha256
from evaluation.asr.mixed_metrics import mixed_tokens

RAW = Path("data/raw/alignment-v1")
OUT = Path("data/splits/alignment-text-v1")
SPLITS = ("train", "dev", "holdout")
AISHELL = "https://huggingface.co/datasets/AISHELL/AISHELL-3/resolve/f20d5db4a31fe779ef07bb1af4ea92da5c786622/train/"
MOSS = "https://huggingface.co/datasets/fnlp/moss-002-sft-data/resolve/d530c921add4c7551b4e2309e0e7fe9468278311/"
SOURCES = {
    "content.txt": (AISHELL, "ed70f67d5558124ee22e609260177eaf20aa63391dd9df8df0a7e22b9213aca0"),
    "label_train-set.txt": (AISHELL, "bef434b147b596ebcdc5bb7cb38fe47eefc8ef0864ebcf0899b837a97895d4af"),
    "zh_helpfulness.json": (MOSS, "2d84ae5ceca4d7121aa3dfc5d1e5ebb808cfe428ada524d4bb543fb98e485e67"),
}


def fetch():
    import requests

    RAW.mkdir(exist_ok=True, parents=True)
    for name, (base, digest) in SOURCES.items():
        path = RAW / name
        if not path.exists():
            tmp = path.with_suffix(path.suffix + ".part")
            with requests.get(base + name, stream=True, timeout=(10, 60)) as r, tmp.open("xb") as f:
                r.raise_for_status()
                for chunk in r.iter_content(524288):
                    f.write(chunk)
            if sha256(tmp) != digest:
                raise ValueError(f"Download digest mismatch: {name}")
            tmp.rename(path)
            path.chmod(0o444)
        if sha256(path) != digest:
            raise ValueError(f"Existing input changed: {name}")


def key(text):
    return "".join(mixed_tokens(text))


def inventories():
    root = Path("data/eval_sets")
    for folder in (
        "asr/qwen3-asr-v1",
        "asr/qwen3-asr-technical-v1",
        "asr/qwen3-asr-public-v2",
        "asr/ascend-zh-mixed-v1",
        "asr/ascend-zh-mixed-held-out-v1",
        "asr/thchs30-alignment-v1",
        "system/voice-agent-system-70-zh-v1",
        "system/voice-agent-conversations-v2",
        "system/humdial-cn-regression-v1",
        "system/full-duplex-v15-pi-v1",
        "system/voice-agent-controlled-v1",
        "system/voice-agent-background-speech-v1",
    ):
        yield root / folder / "manifest.jsonl"
    for folder in ("tts/prompts", "tts/tts-seed-suites-v1", "tts/tts-seed-suites-v2"):
        files = sorted((root / folder).glob("*.tsv"))
        if not files:
            raise FileNotFoundError(folder)
        yield from files
    yield root / "system/speculative-holdout-v1/cases.tsv"
    for name in (
        "conversation_acceptance_tasks",
        "technical_acceptance_tasks",
        "conversation_prompts",
        "speculative_cases",
    ):
        yield Path("evaluation/end_to_end") / f"{name}.tsv"
    for name in ("prompts", "technical_additions", "technical_holdout"):
        yield Path("evaluation/tts") / f"{name}.tsv"


def protected_texts():
    protected = set()
    for path in inventories():
        with path.open(encoding="utf-8-sig") as f:
            records = csv.DictReader(f, delimiter="\t") if path.suffix == ".tsv" else map(json.loads, f)
            for row in records:
                for field in ("text", "reference", "context_reference", "partial", "final", "task"):
                    if row.get(field):
                        protected.add(key(row[field]))
    return protected


def readings():
    transcriptions = {}
    with (RAW / "content.txt").open(encoding="utf-8") as f:
        for line in f:
            audio, body = line.strip().split("\t")
            transcriptions[audio.removesuffix(".wav")] = "".join(body.split()[::2])
    with (RAW / "label_train-set.txt").open(encoding="utf-8") as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            uid, phones, prosody = line.strip().split("|")
            text = transcriptions.pop(uid)
            if text != prosody.replace("%", "").replace("$", ""):
                raise ValueError(f"Mismatched transcript: {uid}")
            speaker = "aishell3-" + uid[:7]
            yield dict(
                source="aishell3",
                sample_id="aishell3-" + uid,
                group_id=speaker,
                speaker_id=speaker,
                text=text,
                pinyin=phones,
                prosody=prosody,
            )
    if transcriptions:
        raise ValueError("Missing prosody annotations")


def dialogues(path, chunk_size=2**20):
    """The pinned dump is a single 1 GB JSON array. Split only at unescaped object starts."""
    tail = b""
    with path.open("rb") as f:
        if f.read(1) != b"[":
            raise ValueError("Expected a JSON array")
        for chunk in iter(lambda: f.read(chunk_size), b""):
            parts = re.split(rb'}, (?={"id": )', tail + chunk)
            tail = parts.pop()
            for part in parts:
                yield json.loads(part + b"}")
            if len(tail) > 8 * 1024**2:
                raise ValueError("Unexpected dialogue format")
    if not tail.rstrip().endswith(b"]"):
        raise ValueError("Truncated dialogue archive")
    yield json.loads(tail.rstrip()[:-1])


def replies():
    for i, item in enumerate(dialogues(RAW / "zh_helpfulness.json")):
        if item["id"] != i:
            raise ValueError("Dialogue order changed")
        question, sep, turns = item["plain_text"].partition("<eoh> [MOSS]: ")
        answer, end, _ = turns.partition("<eoa>")
        valid = sep and end and question.startswith("[Human]: ")
        uid = f"moss-{i:06d}"
        yield dict(
            source="moss",
            sample_id=uid,
            group_id=uid,
            session_id=uid,
            context=question[9:].strip() if valid else "",
            text=answer.strip() if valid else "",
        )


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def split(group):
    bucket = int(digest(group), 16) % 20
    return ("dev", "holdout")[bucket] if bucket < 2 else "train"


def spoken(s, minimum, maximum):
    return (
        minimum <= len(s) <= maximum
        and re.search(r"[\u3400-\u9fff]", s)
        and not re.search(r"[<>\x00-\x1f`{}]|https?://|www\.|\d{11}|\w+@\w+|\ufffd", s, flags=re.I)
    )


def family(k):
    return re.sub(r"[0-9零〇一二三四五六七八九十百千万亿]+", "#", k)


def collect(streams, protected):
    used = {family(t) for t in protected}
    rows = {part: [] for part in SPLITS}
    counts = {}
    for source, items in streams:
        stats = Counter()
        for row in items:
            stats["input"] += 1
            ctx = row.get("context")
            if not spoken(row["text"], 6, 120) or (ctx is not None and not spoken(ctx, 3, 160)):
                stats["format_or_length"] += 1
                continue
            targets = [key(row["text"])]
            if ctx is not None:
                targets.append(key(ctx))
            forms = {family(t) for t in targets}
            if len(targets[0]) < 5 or len(forms) != len(targets) or "" in forms:
                stats["short_or_echo"] += 1
            elif protected.intersection(targets):
                stats["protected"] += 1
            elif not used.isdisjoint(forms):
                stats["duplicate_or_variant"] += 1
            else:
                used.update(forms)
                part = split(row["group_id"])
                rows[part].append(dict(row, split=part))
                stats[part] += 1
        counts[source] = dict(stats)
    for batch in rows.values():
        batch.sort(key=lambda r: digest("E14:" + r["sample_id"]))
    return rows, counts


def inputs():
    for name, (_, expected) in SOURCES.items():
        if sha256(RAW / name) != expected:
            raise ValueError(f"Raw source changed: {name}")
    return {p.as_posix(): sha256(p) for p in inventories()}


def encoded(batch):
    for row in batch:
        yield (json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode()


def prepare(build):
    if build and OUT.exists():
        raise FileExistsError(OUT)
    inventory = inputs()
    rows, counts = collect([("aishell3", readings()), ("moss", replies())], protected_texts())
    if counts["aishell3"]["input"] != 63262 or counts["moss"]["input"] != 447750:
        raise ValueError("Incomplete sources")
    meta = dict(
        sources={name: dict(url=base + name, sha256=h) for name, (base, h) in SOURCES.items()},
        credits={
            "aishell3": "Shi et al., AISHELL-3, Apache-2.0; joined training text and prosody.",
            "moss": "FudanNLP, MOSS-002, CC BY 4.0 https://creativecommons.org/licenses/by/4.0/; first pair only.",
        },
        protected=inventory,
        counts=counts,
        implementation=sha256(Path(__file__)),
        splits={},
    )
    if build:
        OUT.mkdir(parents=True)
    for part in SPLITS:
        batch = rows[part]
        path = OUT / f"{part}.jsonl"
        if build:
            with path.open("xb") as f:
                f.writelines(encoded(batch))
            path.chmod(0o444)
        else:
            with path.open("rb") as f:
                if any(a != b for a, b in zip(f, encoded(batch), strict=True)):
                    raise ValueError(f"Split differs from rebuilt data: {part}")
        meta["splits"][part] = {
            "count": len(batch),
            "sha256": sha256(path),
            "speakers": len({r["speaker_id"] for r in batch if "speaker_id" in r}),
            "lengths": dict(
                Counter(
                    "6-24" if len(r["text"]) <= 24 else "25-60" if len(r["text"]) <= 60 else "61-120" for r in batch
                )
            ),
        }
    path = OUT / "snapshot.json"
    if build:
        with path.open("x", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        path.chmod(0o444)
    if json.loads(path.read_bytes()) != meta:
        raise ValueError("Source, split or preparation changed")
    print(counts, meta["splits"], sha256(path))


def corpus(part, source=None):
    """Use the first N filtered training rows for nested, repeatable sample budgets."""
    if part not in SPLITS or source not in (None, "aishell3", "moss"):
        raise ValueError("Unknown split or source")
    path = OUT / f"{part}.jsonl"
    spec = json.loads((OUT / "snapshot.json").read_bytes())["splits"][part]
    if sha256(path) != spec["sha256"]:
        raise ValueError(f"Changed alignment data: {part}")
    with path.open("rb") as f:
        for line in f:
            row = json.loads(line)
            if source is None or row["source"] == source:
                yield row


def target_keys():
    return {key(r[k]) for part in SPLITS for r in corpus(part) for k in ("text", "context") if k in r}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fetch", "build", "verify"))
    args = parser.parse_args()
    if args.action == "fetch":
        fetch()
    else:
        prepare(args.action == "build")
