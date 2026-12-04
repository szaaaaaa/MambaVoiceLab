"""Apply the pinned Seed-TTS-Eval Mandarin scorer to existing synthesis artifacts."""

import argparse
import json
import math
import os
import subprocess
from pathlib import Path
from statistics import mean

import numpy as np

from evaluation.asr.build_qwen3_corpus import sha256
from evaluation.tts.benchmark import read_prompts, verified_wav

SEED_REVISION = "752f4297f090c46bb1a55a1f7439e5944ddefe8d"
SEED_SHA256 = "fa0ed5d65bdb48d57bf300206369474f48e29da5cdc07e22f50f6fd0952a4b16"
PARAFORMER_MODEL = Path("iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch")
SCORER_IDENTITY = ("protocol", "scorer_revision", "scorer_script_sha256", "scorer_weights_sha256", "engine")


def parse_scores(path, expected):
    scores = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        audio, ratio, ref, hyp, insertions, deletions, substitutions = line.split("\t")
        sample_id, reference = expected[audio]
        values = [float(value) for value in (ratio, insertions, deletions, substitutions)]
        if sample_id in scores or ref != reference or any(not math.isfinite(value) or value < 0 for value in values):
            raise ValueError(f"Unexpected Seed-TTS-Eval result: {sample_id}")
        scores[sample_id] = dict(
            reference=ref,
            hypothesis=hyp,
            cer=values[0],
            insertions=values[1],
            deletions=values[2],
            substitutions=values[3],
        )
    missing = {sample_id for sample_id, _ in expected.values()} - scores.keys()
    if not scores or missing:
        raise ValueError(f"Seed-TTS-Eval did not cover every audio file: {sorted(missing)}")
    return scores


def compare_reports(before, after):
    for key in ("protocol", "scorer_script_sha256", "scorer_weights_sha256", "prompts_sha256"):
        if before[key] != after[key]:
            raise ValueError(f"Seed reports differ in {key}")
    if not before["scorer_weights_sha256"]:
        raise ValueError("Seed comparison requires the scorer weights SHA-256 from --model-root")
    if before["rows"].keys() != after["rows"].keys() or not before["rows"]:
        raise ValueError("Seed reports cover different or empty prompt sets")
    groups = {}
    changes = []
    for sample_id, old in before["rows"].items():
        new = after["rows"][sample_id]
        source = old.get("source_set", "project")
        prompt = old.get("text_group_id", sample_id)
        if (old["reference"], source, prompt) != (
            new["reference"],
            new.get("source_set", "project"),
            new.get("text_group_id", sample_id),
        ):
            raise ValueError(f"Seed reference or group changed: {sample_id}")
        diff = new["cer"] - old["cer"]
        groups.setdefault(source, {}).setdefault(prompt, []).append(diff)
        if diff:
            changes.append(
                dict(sample_id=sample_id, source=source, baseline_cer=old["cer"], candidate_cer=new["cer"], delta=diff)
            )

    strata = {}
    combined = np.zeros((5000, 2))
    rng = np.random.default_rng(20261203)
    for source, group in groups.items():
        counts = np.array([(sum(values), len(values)) for values in group.values()])
        delta, n = counts.sum(axis=0)
        draws = counts[rng.integers(len(counts), size=(5000, len(counts)))].sum(axis=1)
        combined += draws
        strata[source] = {
            "samples": int(n),
            "prompt_groups": len(group),
            "macro_cer_delta": delta / n,
            "ci95": np.percentile(draws[:, 0] / draws[:, 1], [2.5, 97.5]).tolist() if len(group) > 1 else None,
        }
    count = sum(rows["prompt_groups"] for rows in strata.values())
    return {
        "baseline": before["engine"],
        "candidate": after["engine"],
        "samples": len(before["rows"]),
        "prompt_groups": count,
        "baseline_macro_cer": before["mean_utterance_cer"],
        "candidate_macro_cer": after["mean_utterance_cer"],
        "macro_cer_delta": after["mean_utterance_cer"] - before["mean_utterance_cer"],
        "ci95": np.percentile(combined[:, 0] / combined[:, 1], [2.5, 97.5]).tolist() if count > len(strata) else None,
        "by_source": strata,
        "changed": changes,
    }


def score_summary(rows):
    sources = {}
    for row in rows.values():
        sources.setdefault(row.get("source_set", "project"), []).append(row)
    return {
        "samples": len(rows),
        "mean_utterance_cer": mean(row["cer"] for row in rows.values()),
        "by_source": {
            source: {
                "samples": len(group),
                **{
                    f"mean_{metric}": mean(row[metric] for row in group)
                    for metric in ("cer", "insertions", "deletions", "substitutions")
                },
            }
            for source, group in sources.items()
        },
    }


def assemble_reports(prompts, parts):
    targets = read_prompts(prompts)
    expected = {row["id"]: row for row in targets}
    if not targets or len(expected) != len(targets):
        raise ValueError("Assembly requires unique, nonempty frozen prompts")

    all_scores, evidence = {}, []
    scorer, producer = None, None
    for synthesis, scored_path in parts:
        manifest_path = synthesis / "synthesis.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        report = json.loads(scored_path.read_text(encoding="utf-8"))
        identity = {key: report[key] for key in SCORER_IDENTITY}
        voice = {key: manifest.get(key) for key in ("engine", "backend", "model", "revision")}
        if (
            identity["protocol"] != "seed-tts-eval-paraformer-zh-cer-v1"
            or identity["scorer_revision"] != SEED_REVISION
            or identity["scorer_script_sha256"] != SEED_SHA256
            or not identity["scorer_weights_sha256"]
            or identity["engine"] != voice["engine"]
            or scorer is not None
            and (identity != scorer or voice != producer)
        ):
            raise ValueError(f"Assembly scorer or synthesis engine differs: {scored_path}")
        scorer, producer = identity, voice
        manifest_digest = sha256(manifest_path)
        rows = {row["id"]: row for row in manifest["rows"]}
        if (
            report["synthesis_manifest_sha256"] != manifest_digest
            or report["prompts_sha256"] != manifest["prompts_sha256"]
            or len(rows) != len(manifest["rows"])
            or not rows
            or rows.keys() != report["rows"].keys()
            or rows.keys() & all_scores.keys()
        ):
            raise ValueError(f"Assembly has incomplete, modified or overlapping batches: {scored_path}")
        for sample_id, row in rows.items():
            target = expected.get(sample_id)
            item = report["rows"][sample_id]
            if (
                target is None
                or any(row.get(key) != target.get(key) for key in ("text", "category", "source_set", "text_group_id"))
                or (item["reference"], item["source_set"], item["text_group_id"])
                != (target["text"].strip(), target.get("source_set", "project"), target.get("text_group_id", sample_id))
            ):
                raise ValueError(f"Assembly reference or source group differs: {sample_id}")
            verified_wav(synthesis, row)
            all_scores[sample_id] = item
        evidence.append(
            {
                "synthesis_manifest_sha256": manifest_digest,
                "score_report_sha256": sha256(scored_path),
                "samples": len(rows),
            }
        )
    if all_scores.keys() != expected.keys():
        raise ValueError("Assembly batches must cover the entire frozen prompt set")
    rows = {sample_id: all_scores[sample_id] for sample_id in expected}
    return {
        **scorer,
        "synthesis": producer,
        "prompts_sha256": sha256(prompts),
        "batches": evidence,
        **score_summary(rows),
        "rows": rows,
    }


def score(python, script, synthesis, out, packages=None, model_root=None):
    if sha256(script) != SEED_SHA256:
        raise ValueError("Seed-TTS-Eval scoring script differs from the pinned source")
    manifest = synthesis / "synthesis.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    expected = {}
    for row in data["rows"]:
        audio = str(verified_wav(synthesis, row).resolve())
        reference = row["text"].strip()
        if (
            audio in expected
            or row["category"] not in ("zh", "mixed")
            or not reference
            or any(character in reference or character in audio for character in "|\t\r\n")
        ):
            raise ValueError(f"Invalid Mandarin scoring item: {row['id']}")
        expected[audio] = (row["id"], reference)
    if not expected:
        raise ValueError("No synthesis audio to score")
    env = {**os.environ, "PYTHONUTF8": "1"}
    if packages is not None:
        env["PYTHONPATH"] = str(packages.resolve(strict=True))
    model_digest = None
    if model_root is not None:
        weights = model_root / PARAFORMER_MODEL / "model.pt"
        model_digest = sha256(weights)
    out.mkdir(parents=True, exist_ok=False)
    inputs = (out / "inputs.txt").resolve()
    outputs = (out / "seed-results.tsv").resolve()
    inputs.write_text("".join(f"{audio}|{ref}\n" for audio, (_, ref) in expected.items()), encoding="utf-8")
    with (out / "scorer.log").open("w", encoding="utf-8") as log:
        subprocess.run(
            [str(python.resolve()), str(script.resolve()), str(inputs), str(outputs), "zh"],
            check=True,
            timeout=3600,
            stdout=log,
            stderr=subprocess.STDOUT,
            cwd=model_root,
            env=env,
        )
    rows = parse_scores(outputs, expected)
    for row in data["rows"]:
        source = row.get("source_set", "project")
        item = rows[row["id"]]
        item.update(source_set=source, text_group_id=row.get("text_group_id", row["id"]))
    result = {
        "protocol": "seed-tts-eval-paraformer-zh-cer-v1",
        "scorer_revision": SEED_REVISION,
        "scorer_script_sha256": SEED_SHA256,
        "scorer_weights_sha256": model_digest,
        "synthesis_manifest_sha256": sha256(manifest),
        "prompts_sha256": data["prompts_sha256"],
        "engine": data["engine"],
        **score_summary(rows),
        "rows": rows,
    }
    (out / "report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", type=Path, nargs=2, metavar=("BASELINE", "CANDIDATE"))
    parser.add_argument("--prompts", type=Path, help="Full frozen prompt list for score assembly")
    parser.add_argument("--part", type=Path, nargs=2, action="append", metavar=("SYNTHESIS", "SCORE_REPORT"))
    parser.add_argument("--python", type=Path, help="Python with the official Seed scorer dependencies")
    parser.add_argument("--script", type=Path, help=f"Official run_wer.py at {SEED_REVISION}")
    parser.add_argument("--synthesis", type=Path)
    parser.add_argument("--packages", type=Path, help="Optional separate Python package directory for the scorer")
    parser.add_argument("--model-root", type=Path, help="Optional root containing the pinned Paraformer checkout")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.compare:
        if any((args.python, args.script, args.synthesis, args.packages, args.model_root, args.prompts, args.part)):
            parser.error("A paired report comparison does not rerun the scorer")
        before, after = [json.loads(path.read_text(encoding="utf-8")) for path in args.compare]
        with args.out.open("x", encoding="utf-8") as file:
            json.dump(compare_reports(before, after), file, ensure_ascii=False, indent=2)
    elif args.part or args.prompts:
        if not (args.part and args.prompts) or any(
            (args.python, args.script, args.synthesis, args.packages, args.model_root)
        ):
            parser.error("Score assembly requires --prompts and repeated --part pairs")
        report = assemble_reports(args.prompts, args.part)
        with args.out.open("x", encoding="utf-8") as file:
            json.dump(report, file, ensure_ascii=False, indent=2)
    else:
        if not all((args.python, args.script, args.synthesis)):
            parser.error("Scoring requires --python, --script and --synthesis")
        report = score(args.python, args.script, args.synthesis, args.out, args.packages, args.model_root)
        print(json.dumps({key: report[key] for key in ("engine", "samples", "mean_utterance_cer")}))
