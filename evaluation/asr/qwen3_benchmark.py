"""Score frozen ASR corpora through the production offline path."""

import argparse
import json
import os
import platform
import re
import subprocess
import sys
import unicodedata
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import soundfile as sf
import torch

from evaluation.asr.build_public_corpus import verify_benchmark_corpus
from evaluation.asr.build_qwen3_corpus import DEFAULT_CORPUS, cases, read_rows, sha256
from evaluation.asr.compare_asr_models import timed_transcript
from evaluation.asr.metrics import evaluate_asr_predictions
from evaluation.asr.mixed_metrics import (
    LATIN_WORD,
    mixed_scores,
    mixed_tokens,
    paired_mer,
    paired_ratio,
    paired_technical_recall,
    summarize_mixed,
)
from inference.asr.nemotron_streaming import VALID_ASR_ENGINES, NemotronStreamingASR
from inference.model_hub import REPO_ROOT, resolve_local_hf_snapshot


def project_mixed_scores(rows):
    vocabulary = {
        word for prompt in cases(technical=True) for word in mixed_tokens(prompt["text"]) if LATIN_WORD.fullmatch(word)
    }
    return mixed_scores(rows, vocabulary)


def normalize(text, english):
    text = unicodedata.normalize("NFKC", text).lower()
    if english:
        return " ".join(re.findall(r"[\w]+(?:['’][\w]+)*", text.replace("’", "'")))
    return "".join(c for c in text if c.isalnum())


def keyword_hit(row):
    words = re.findall(r"[a-z0-9]+", unicodedata.normalize("NFKC", row["hypothesis"]).lower())
    return row["keyword"].lower() in words


def keyword_scores(rows):
    scores = {}
    for row in rows:
        if "keyword" in row:
            term = scores.setdefault(row["keyword"].lower(), {"hits": 0, "total": 0})
            term["hits"] += keyword_hit(row)
            term["total"] += 1
    return scores


def summary(rows):
    def error_rate(subset, english):
        if not subset:
            return None
        refs = [normalize(r["text"], english) for r in subset]
        hyps = [normalize(r["hypothesis"], english) for r in subset]
        scores = evaluate_asr_predictions(refs, hyps)
        return scores.wer if english else scores.cer

    commands = [r for r in rows if r["category"] == "command"]
    term_hits = []
    for r in rows:
        if "keyword" in r:
            term_hits.append(keyword_hit(r))
        elif r["category"] == "mixed":
            words = re.findall(r"[a-z]+", r["hypothesis"].lower())
            term_hits.extend(term in words for term in re.findall(r"[a-z]+", r["text"].lower()))
    done = [r for r in rows if r["decode_ms"] is not None]
    latencies = [r["decode_ms"] for r in done]
    command_hits = sum(normalize(r["text"], False) == normalize(r["hypothesis"], False) for r in commands)
    return {
        "samples": len(rows),
        "failed": len(rows) - len(done),
        "empty_transcripts": sum(not r["hypothesis"] for r in rows),
        "zh_mixed_cer": error_rate([r for r in rows if r["category"] != "en"], False),
        "english_wer": error_rate([r for r in rows if r["category"] == "en"], True),
        "term_hits": sum(term_hits),
        "term_total": len(term_hits),
        "term_recall": sum(term_hits) / len(term_hits) if term_hits else None,
        "command_hits": command_hits,
        "command_total": len(commands),
        "command_accuracy": command_hits / len(commands) if commands else None,
        "rtf": sum(r["decode_ms"] for r in done) / (1000 * sum(r["samples"] / 16000 for r in done)) if done else None,
        "decode_p50_ms": float(np.percentile(latencies, 50)) if done else None,
        "decode_p95_ms": float(np.percentile(latencies, 95)) if done else None,
    }


def compare(before, after):
    for key in ("corpus_sha256", "protocol"):
        if before[key] != after[key]:
            raise ValueError(f"Incompatible reports: {key}")
    previous = {r["id"]: r for r in before["rows"]}
    if (
        len(previous) != len(before["rows"])
        or len(previous) != len(after["rows"])
        or previous.keys() != {r["id"] for r in after["rows"]}
    ):
        raise ValueError("Reports cover different samples")
    delta = {
        k: v - before["summary"][k]
        for k, v in after["summary"].items()
        if v is not None and before["summary"][k] is not None
    }
    changes = []
    for row in after["rows"]:
        old = previous[row["id"]]
        if old["hypothesis"] != row["hypothesis"] or old["error"] != row["error"]:
            changes.append(
                {
                    "id": row["id"],
                    "text": row["text"],
                    "before": old["hypothesis"],
                    "after": row["hypothesis"],
                    "error_before": old["error"],
                    "error_after": row["error"],
                }
            )
    result = {
        "baseline_engine": before["engine"],
        "baseline_commit": before["commit"],
        "baseline_asr_source_sha256": before["asr_source_sha256"],
        "baseline_summary": before["summary"],
        "delta": delta,
        "changes": changes,
    }
    if "mixed" in after or all("category" in row for row in [*before["rows"], *after["rows"]]):
        old_scores = project_mixed_scores([previous[row["id"]] for row in after["rows"]])
        new_scores = after["mixed"]["rows"] if "mixed" in after else project_mixed_scores(after["rows"])
        result["mixed"] = {
            "baseline": summarize_mixed(old_scores),
            "candidate": summarize_mixed(new_scores),
            "paired_mer": paired_mer(old_scores, new_scores),
            "paired_technical_recall": paired_technical_recall(old_scores, new_scores),
        }
    targets = [row for row in after["rows"] if "keyword" in row]
    if targets:
        # Pair each recording, then resample prompts so three renderings count as one cluster.
        by_prompt = defaultdict(list)
        gained, lost = [], []
        for row in targets:
            old = previous[row["id"]]
            if old["keyword"] != row["keyword"] or old["text"] != row["text"]:
                raise ValueError(f"Reports cover different keyword targets: {row['id']}")
            diff = int(keyword_hit(row)) - int(keyword_hit(old))
            by_prompt[row["text"]].append(diff)
            if diff:
                (gained if diff > 0 else lost).append(row["id"])
        paired = paired_ratio([(sum(deltas), len(deltas)) for deltas in by_prompt.values()])
        result["keywords"] = {
            "baseline": keyword_scores(previous.values()),
            "candidate": keyword_scores(targets),
            "gained_sample_ids": gained,
            "lost_sample_ids": lost,
            "prompt_count": paired["groups"],
            "recall_delta_ci95": paired["ci95"],
        }
    return result


def recorded_regression_rows(directory, rows):
    from evaluation.acceptance import verify_reviewed_audio

    if len({row["sample_id"] for row in rows}) != len(rows) or any(row["split"] != "regression" for row in rows):
        raise ValueError("Personal ASR regression requires a regression-only manifest with unique samples")
    selected = []
    for row in rows:
        if row["action"] == "ignore":
            continue
        tokens = mixed_tokens(row["reference"])
        if (
            not tokens
            or row["speech_end_annotation"] != "human_reviewed"
            or not all(row.get(key) for key in ("speaker_id", "session_id", "text_group_id"))
        ):
            raise ValueError(f"Missing reviewed transcript or recording metadata: {row['sample_id']}")
        verify_reviewed_audio(directory.resolve(), row)
        info = sf.info(directory / row["audio"])
        if (info.samplerate, info.channels, info.subtype) != (16000, 1, "PCM_16") or not info.frames:
            raise ValueError(f"Invalid reviewed PCM: {row['sample_id']}")
        has_latin = any(LATIN_WORD.fullmatch(word) for word in tokens)
        has_han = any("\u3400" <= word <= "\u9fff" for word in tokens)
        selected.append(
            dict(
                row,
                id=row["sample_id"],
                wav=row["audio"],
                samples=info.frames,
                text=row["reference"],
                category=("mixed" if has_latin else "zh") if has_han else "en",
                source="recorded",
            )
        )
    if not selected:
        raise ValueError("Personal ASR regression needs at least one reviewed speech sample")
    return selected


def run(directory, engine, *, reviewed=False):
    started = datetime.now(UTC).isoformat()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    source_hash = sha256(Path(sys.modules[NemotronStreamingASR.__module__].__file__))
    manifest = directory / "manifest.jsonl"
    if reviewed:
        from evaluation.acceptance import reviewed_asr_rows

        rows = reviewed_asr_rows(manifest)
    else:
        rows = read_rows(manifest)
        if rows and "sample_id" in rows[0] and "speech_end_annotation" in rows[0]:
            rows = recorded_regression_rows(directory, rows)
        else:
            verify_benchmark_corpus(directory, rows)
    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["VOICE_AGENT_LOAD_HEAVY_MODELS"] = "0"
    os.environ["VOICE_AGENT_SENSEVOICE_LANGUAGE"] = "auto"
    os.environ.pop("VOICE_AGENT_QWEN_ASR_LANGUAGE", None)
    asr = NemotronStreamingASR(load_heavy_model=False)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    asr.switch_backend(engine, load_weights=True)
    if asr.active_backend == "unloaded" or asr.asr_engine != engine:
        raise RuntimeError(f"Failed to activate {engine}")
    snapshot, is_local = resolve_local_hf_snapshot(asr.model_id)
    os.environ["VOICE_AGENT_ASR_LANGUAGE"] = "zh"
    warmup, _ = sf.read(directory / rows[0]["wav"], dtype="int16")
    timed_transcript(asr, "warmup", warmup)
    for i, row in enumerate(rows, 1):
        pcm, _ = sf.read(directory / row["wav"], dtype="int16")
        os.environ["VOICE_AGENT_ASR_LANGUAGE"] = "en" if row["category"] == "en" else "zh"
        try:
            hyp, elapsed = timed_transcript(asr, row["id"], pcm)
            row.update(hypothesis=hyp, decode_ms=elapsed * 1000, error=None)
        except (ValueError, RuntimeError) as exc:
            row.update(hypothesis="", decode_ms=None, error=str(exc))
        if i % 50 == 0:
            print(f"{engine} {i}/{len(rows)}", flush=True)
    scores = project_mixed_scores(rows)
    report = {
        "protocol": "qwen3-offline-v1",
        "corpus_sha256": sha256(manifest),
        "started_at": started,
        "commit": commit,
        "asr_source_sha256": source_hash,
        "engine": engine,
        "backend": asr.active_backend,
        "model": asr.model_id,
        "hf_snapshot": Path(snapshot).name if is_local else None,
        "runtime_settings": {
            key: value
            for key, value in os.environ.items()
            if key.startswith(("VOICE_AGENT_ASR_", "VOICE_AGENT_SENSEVOICE_")) and key != "VOICE_AGENT_ASR_LANGUAGE"
        },
        "language_policy": "Whisper: en for English prompts, zh otherwise; Qwen3-ASR and SenseVoice: auto",
        "os": platform.platform(),
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "torch_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else None,
        "summary": summary(rows),
        "keywords": keyword_scores(rows),
        "mixed": {"summary": summarize_mixed(scores), "rows": scores},
        "categories": {
            cat: summary([r for r in rows if r["category"] == cat]) for cat in sorted({r["category"] for r in rows})
        },
        "sources": {
            source: {
                **summary([r for r in rows if r.get("source", "qwen3_tts") == source]),
                "mixed": summarize_mixed([item for item in scores if item["source"] == source]),
            }
            for source in sorted({r.get("source", "qwen3_tts") for r in rows})
        },
        "rows": rows,
    }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--engine", choices=sorted(VALID_ASR_ENGINES), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument(
        "--reviewed", action="store_true", help="Score mixed speech from a reviewed acceptance manifest"
    )
    args = parser.parse_args()
    if args.baseline and args.baseline.resolve() == args.out.resolve():
        parser.error("--baseline and --out must be different files")
    result = run(args.corpus, args.engine, reviewed=args.reviewed)
    if args.baseline:
        result["comparison"] = compare(json.loads(args.baseline.read_text(encoding="utf-8")), result)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.out.parent, delete=False) as tmp:
        json.dump(result, tmp, ensure_ascii=False, indent=2)
    Path(tmp.name).replace(args.out)
    print(json.dumps(result["summary"]))
    sys.exit(1 if result["summary"]["failed"] else 0)
