"""Build fixed VoiceAgent Mandarin regression and listening text lists."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from evaluation.asr.build_qwen3_corpus import sha256
from evaluation.asr.mixed_metrics import mixed_tokens
from evaluation.tts.benchmark import PROMPTS, read_prompts

REVISION = "8f5e1aa2a35d42f42e940074c1983358b9491f89"
SOURCE = "https://huggingface.co/datasets/zhaochenyang20/seed-tts-eval"
STANDARD_HASH = "86b14ae63229615dee73583887a7452a3e68ab3959b1eb5adae132bcddb89d28"
HARD_HASH = "ebae4e77fb558f3e0e2123c33a6420301438138e65fe4b271677527cbdbec07e"
TECHNICAL_ADDITIONS = Path(__file__).with_name("technical_additions.tsv")
TECHNICAL_HOLDOUT = Path(__file__).with_name("technical_holdout.tsv")


def choose(rows, source_set, count, seen, excluded_groups=()):
    selected = []
    speakers_or_twisters = set(excluded_groups)
    ranked = sorted(rows, key=lambda row: hashlib.sha256(f"voice-agent-seed-v1:{row['id']}".encode()).digest())
    for row in ranked:
        tokens = tuple(mixed_tokens(row["text"]))
        source_id = row["id"]
        group = source_id if source_set == "seed-tongue-twister" else source_id.split("-", 1)[0]
        if not tokens or len(tokens) > 100 or tokens in seen or group in speakers_or_twisters:
            continue
        seen.add(tokens)
        speakers_or_twisters.add(group)
        selected.append(
            dict(
                row,
                id=f"{source_set}-{source_id}",
                source_id=source_id,
                source_set=source_set,
                text_group_id=f"{source_set}-{group}",
            )
        )
        if len(selected) == count:
            return selected
    raise ValueError(f"Insufficient unique targets for {source_set}")


def build(standard, hard, out):
    if sha256(standard) != STANDARD_HASH or sha256(hard) != HARD_HASH:
        raise ValueError("Seed-TTS-Eval metadata differs from the pinned mirror revision")
    project = [
        dict(row, source_id=row["id"], source_set="project", text_group_id=row["id"]) for row in read_prompts(PROMPTS)
    ]
    if len(project) != 12:
        raise ValueError("The listening list expects the twelve frozen project replies")
    seen = {tuple(mixed_tokens(row["text"])) for row in project}
    hard_rows = read_prompts(hard)
    pools = {
        "seed-tongue-twister": [row for row in hard_rows if row["id"].startswith("raokouling-")],
        "seed-repetition": [row for row in hard_rows if not row["id"].startswith("raokouling-")],
        "seed-standard": read_prompts(standard),
    }
    selected = {
        source: choose(pool, source, count, seen)
        for (source, pool), count in zip(pools.items(), (15, 15, 60), strict=True)
    }
    twisters, repeats, regular = selected.values()
    all_rows = project + twisters + repeats + regular
    panel = all_rows[:60]
    additions = [
        dict(row, source_id=row["id"], source_set="project", text_group_id=row["id"])
        for row in read_prompts(TECHNICAL_ADDITIONS)
    ]
    technical = project + additions
    expanded = all_rows + additions
    expanded_texts = {tuple(mixed_tokens(row["text"])) for row in expanded}
    if len(technical) != 40 or len(expanded_texts) != len(expanded):
        raise ValueError("The expanded suite needs forty independent project targets and no repeated prompts")
    held_out = [
        row
        for (source, pool), count in zip(pools.items(), (30, 30, 120), strict=True)
        for row in choose(
            pool,
            source,
            count,
            expanded_texts,
            [item["text_group_id"].removeprefix(source + "-") for item in selected[source]],
        )
    ]
    project_holdout = read_prompts(TECHNICAL_HOLDOUT)
    held_out_technical = [
        dict(
            id=row["id"],
            category=row["category"],
            text=row["text"],
            source_id=row["id"],
            source_set=f"project-held-tech-{row['condition']}",
            text_group_id=row["id"],
        )
        for row in project_holdout
    ]
    holdout_counts = Counter(row["condition"] for row in project_holdout)
    ids = {row["id"] for row in held_out_technical}
    holdout_texts = {tuple(mixed_tokens(row["text"])) for row in held_out_technical}
    if (
        holdout_counts != dict.fromkeys(("ml", "protocol", "data", "audio", "numbers", "long"), 10)
        or len(ids) != 60
        or len(holdout_texts) != 60
        or () in holdout_texts
        or holdout_texts & expanded_texts
        or ids.intersection(row["id"] for row in expanded + held_out)
    ):
        raise ValueError("Technical holdout must have six groups of ten distinct, unused targets")
    out.mkdir(parents=True, exist_ok=False)
    for filename, rows in (
        ("regression.tsv", all_rows),
        ("listening.tsv", panel),
        ("technical.tsv", technical),
        ("expanded-regression.tsv", expanded),
        ("held-out-seed.tsv", held_out),
        ("held-out-technical.tsv", held_out_technical),
    ):
        with (out / filename).open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(
                file,
                ("id", "category", "text", "source_set", "source_id", "text_group_id"),
                delimiter="\t",
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(rows)
    provenance = {
        "source": SOURCE,
        "revision": REVISION,
        "standard_metadata_sha256": STANDARD_HASH,
        "hard_metadata_sha256": HARD_HASH,
        "project_prompts_sha256": sha256(PROMPTS),
        "technical_additions_sha256": sha256(TECHNICAL_ADDITIONS),
        "technical_holdout_sha256": sha256(TECHNICAL_HOLDOUT),
        "regression_counts": dict(Counter(row["source_set"] for row in all_rows)),
        "listening_counts": dict(Counter(row["source_set"] for row in panel)),
        "expanded_regression_counts": dict(Counter(row["source_set"] for row in expanded)),
        "held_out_seed_counts": dict(Counter(row["source_set"] for row in held_out)),
        "held_out_technical_counts": dict(holdout_counts),
    }
    (out / "provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return provenance


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--standard", type=Path, required=True)
    parser.add_argument("--hard", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.standard, args.hard, args.out)))
