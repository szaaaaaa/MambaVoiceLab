"""Project MER and occurrence-level technical scores for frozen ASR transcripts."""

import re
import unicodedata
from collections import Counter, defaultdict

import numpy as np
from jiwer import process_words
from zhconv import convert

from evaluation import MINIMUM_BOOTSTRAP_CLUSTERS

TOKEN = re.compile(r"[\u3400-\u9fff]|[a-z]+[a-z0-9]*(?:['-][a-z0-9]+)*|[0-9]+(?:\.[0-9]+)*|[^\W_]")
LATIN_WORD = re.compile(r"[a-z].*")


def mixed_tokens(text):
    text = unicodedata.normalize("NFKC", text).lower().replace("’", "'")
    return TOKEN.findall(convert(text, "zh-cn"))


def mixed_scores(rows, technical_vocabulary=()):
    prepared = [(row, mixed_tokens(row["text"]), mixed_tokens(row["hypothesis"])) for row in rows]
    vocabulary = set(technical_vocabulary) | {
        word
        for row, reference, _ in prepared
        if "keyword" in row or row.get("terms")
        for word in (mixed_tokens(" ".join(row["terms"])) if row.get("terms") else reference)
        if LATIN_WORD.fullmatch(word)
    }
    return [score_sample(row, reference, hypothesis, vocabulary) for row, reference, hypothesis in prepared]


def score_sample(row, reference, hypothesis, vocabulary):
    values = {"id": row["id"], "source": row.get("source", "qwen3_tts"), "group": row["text"]}
    if row.get("source") == "aishell1":
        values["group"] = row["source_id"].split("W", 1)[0]
    elif row.get("source") == "wenetspeech":
        values["group"] = row["source_id"].rsplit("_", 1)[0]
    elif row.get("source") == "librispeech":
        values["group"] = row["source_id"].split("-", 1)[0]
    elif row.get("source") == "recorded":
        values["group"] = row["session_id"]
    elif row.get("speaker_id") is not None:
        values["group"] = str(row["speaker_id"])
    values["edits"] = values["units"] = 0
    if row["category"] == "mixed":
        if not reference:
            raise ValueError(f"Empty mixed reference in {row['id']}")
        alignment = process_words(" ".join(reference), " ".join(hypothesis))
        values["edits"] = alignment.substitutions + alignment.deletions + alignment.insertions
        values["units"] = len(reference)

    values["terms"] = {}
    values["negative"] = values["negative_with_insertions"] = False
    if vocabulary and row["category"] != "en":
        # Score annotated technical sentences and explicit non-technical controls.
        expected = (
            mixed_tokens(" ".join(row["terms"]))
            if row.get("terms")
            else [word for word in reference if word in vocabulary]
        )
        if "keyword" not in row and not row.get("terms") and (expected or row["category"] == "mixed"):
            return values
        observed = [word for word in hypothesis if word in vocabulary]
        hits = Counter()
        if expected and observed:
            aligned = process_words(" ".join(expected), " ".join(observed))
            for chunk in aligned.alignments[0]:
                if chunk.type == "equal":
                    hits.update(expected[chunk.ref_start_idx : chunk.ref_end_idx])
        expected_counts, observed_counts = Counter(expected), Counter(observed)
        values["terms"] = {
            word: {
                "reference": expected_counts[word],
                "correct": hits[word],
                "false_positive": observed_counts[word] - hits[word],
            }
            for word in sorted(expected_counts.keys() | observed_counts.keys())
        }
        values["negative"] = not expected
        values["negative_with_insertions"] = not expected and bool(observed)
    return values


def summarize_mixed(samples):
    edits = sum(row["edits"] for row in samples)
    units = sum(row["units"] for row in samples)
    by_term = defaultdict(Counter)
    for row in samples:
        for word, counts in row["terms"].items():
            by_term[word].update(counts)
    reference = sum(term["reference"] for term in by_term.values())
    correct = sum(term["correct"] for term in by_term.values())
    negatives = sum(row["negative"] for row in samples)
    negative_with_insertions = sum(row["negative_with_insertions"] for row in samples)
    return {
        "mer": edits / units if units else None,
        "mer_edits": edits,
        "mer_units": units,
        "technical_recall": correct / reference if reference else None,
        "technical_correct": correct,
        "technical_reference": reference,
        "technical_false_positives": sum(term["false_positive"] for term in by_term.values()),
        "negative_samples": negatives,
        "negative_with_insertions": negative_with_insertions,
        "negative_false_positive_rate": negative_with_insertions / negatives if negatives else None,
        "by_term": dict(by_term),
    }


def paired_mer(before, after):
    groups = defaultdict(lambda: [0, 0])
    for old, new in zip(before, after, strict=True):
        if (old["id"], old["source"], old["group"], old["units"]) != (
            new["id"],
            new["source"],
            new["group"],
            new["units"],
        ):
            raise ValueError(f"Incompatible paired MER sample {new['id']}")
        if new["units"]:
            group = groups[new["source"], new["group"]]
            group[0] += new["edits"] - old["edits"]
            group[1] += new["units"]
    return paired_ratio(groups.values())


def paired_technical_recall(before, after):
    groups = defaultdict(lambda: [0, 0])
    for old, new in zip(before, after, strict=True):
        if (old["id"], old["source"], old["group"]) != (new["id"], new["source"], new["group"]):
            raise ValueError(f"Incompatible paired terminology sample {new['id']}")
        references = [
            {word: counts["reference"] for word, counts in row["terms"].items() if counts["reference"]}
            for row in (old, new)
        ]
        if references[0] != references[1]:
            raise ValueError(f"Incompatible paired terminology reference {new['id']}")
        if references[0]:
            group = groups[new["source"], new["group"]]
            old_hits, new_hits = (sum(counts["correct"] for counts in row["terms"].values()) for row in (old, new))
            group[0] += new_hits - old_hits
            group[1] += sum(references[0].values())
    return paired_ratio(groups.values())


def paired_ratio(group_counts):
    if not group_counts:
        return None
    counts = np.array(list(group_counts))
    edits, units = counts.sum(axis=0)
    interval = None
    if len(counts) >= MINIMUM_BOOTSTRAP_CLUSTERS:
        rng = np.random.default_rng(0)
        draws = rng.integers(len(counts), size=(10_000, len(counts)))
        totals = counts[draws].sum(axis=1)
        interval = np.percentile(totals[:, 0] / totals[:, 1], [2.5, 97.5]).tolist()
    return {"delta": edits / units, "groups": len(counts), "ci95": interval}
