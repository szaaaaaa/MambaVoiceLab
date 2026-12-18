"""E12 offline paired probes. See docs/live/research/E12_ALIGNMENT.md for the frozen protocol."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import soundfile as sf

from evaluation.asr.alignment_corpus import rows
from evaluation.asr.build_qwen3_corpus import read_rows, sha256
from evaluation.end_to_end.alignment_metrics import RIDGE, SEED, SHUFFLES, evaluate

ROOT = Path("outputs/research/E12")
LOCK = ROOT / "v1"
SPLIT = Path("data/splits/e12-v1/manifest.jsonl")
DESIGN = Path("docs/live/research/E12_ALIGNMENT.md")
CODE = (
    "evaluation/asr/alignment_corpus.py",
    "evaluation/asr/build_qwen3_corpus.py",
    "evaluation/asr/rush_alignment.py",
    "evaluation/asr/qwen3_prompts.tsv",
    "evaluation/asr/technical_prompts.tsv",
    "evaluation/tts/qwen_alignment.py",
    "evaluation/end_to_end/qwen_alignment.py",
    "evaluation/end_to_end/alignment_metrics.py",
    "inference/experiments/rush.py",
    "inference/model_hub.py",
    "evaluation/__init__.py",
)


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")


def lines(path, records):
    with path.open("x", encoding="utf-8") as f:
        for item in records:
            print(json.dumps(item, ensure_ascii=False, allow_nan=False), file=f)


def inventory():
    from evaluation.tts.qwen_alignment import TTS
    from inference.experiments.rush import ASR, RUSH

    files = [Path(p) for p in CODE] + [SPLIT]
    for folder in (TTS, ASR, RUSH / "base", RUSH / "adapter"):
        files.extend(p for p in folder.rglob("*") if p.suffix in (".json", ".safetensors", ".txt"))
    return {p.resolve().relative_to(Path.cwd()).as_posix(): sha256(p) for p in sorted(files)}


def freeze():
    data = rows()
    if LOCK.exists() or SPLIT.exists():
        raise FileExistsError("E12 v1 already exists. Use the frozen version or register a new design.")
    design = DESIGN.read_text(encoding="utf-8").split("## 冻结与运行记录")[0]
    SPLIT.parent.mkdir(parents=True, exist_ok=True)
    lines(SPLIT, data)
    LOCK.mkdir(parents=True)
    (LOCK / "design.md").write_text(design, encoding="utf-8")
    for source in CODE:
        dest = LOCK / source
        dest.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(source, dest)
    write(
        LOCK / "lock.json",
        dict(
            experiment_id="E12",
            version=1,
            owner="Codex",
            git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            frozen=datetime.now(UTC).isoformat(),
            files=inventory(),
            design_sha256=sha256(LOCK / "design.md"),
            seed=SEED,
            ridge=RIDGE,
            shuffles=SHUFFLES,
            fit=100,
            probe=48,
        ),
    )
    print("Lock", sha256(LOCK / "lock.json"), "Split", sha256(SPLIT))


def verify_lock():
    spec = json.loads((LOCK / "lock.json").read_text(encoding="utf-8"))
    if (
        sha256(LOCK / "design.md") != spec["design_sha256"]
        or rows() != read_rows(SPLIT)
        or inventory() != spec["files"]
        or any(sha256(LOCK / p) != spec["files"][p] for p in CODE)
    ):
        raise ValueError("Frozen design, inputs, weights or code changed")


def feature_dir(run):
    return Path("data/processed/e12-v1") / run.name


def extract(run, stage):
    import torch
    import transformers

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("No compatible CUDA device")
    if stage == "tts":
        from evaluation.tts.qwen_alignment import extract as probe
        from evaluation.tts.qwen_alignment import load
    else:
        from evaluation.asr.rush_alignment import extract as probe
        from evaluation.asr.rush_alignment import load

    torch.manual_seed(SEED)
    data = read_rows(SPLIT)
    model = load()
    args = () if stage == "tts" else (np.zeros(16000, dtype=np.float32),)
    warm = probe(model, "预检。", *args)
    results = []
    for i, r in enumerate(data):
        if stage == "tts" and i >= 124:
            # The two probe voices have exactly the same TTS text targets.
            results.append(results[i - 24])
            continue
        if stage == "rush":
            pcm, rate = sf.read(r["wav"], dtype="float32")
            if rate != 16000:
                raise ValueError(r["sample_id"])
            args = (pcm,)
        features = probe(model, r["text"], *args)
        if features.keys() != warm.keys():
            raise ValueError(r["sample_id"])
        results.append(features)
        if i % 10 == 0:
            print(stage, i + 1, r["sample_id"], flush=True)
    out = feature_dir(run) / (stage + ".npz")
    with out.open("xb") as f:
        np.savez(f, ids=[r["sample_id"] for r in data], **{k: np.stack([r[k] for r in results]) for k in warm})
    write(
        run / (stage + ".json"),
        dict(
            python=platform.python_version(),
            torch=torch.__version__,
            transformers=transformers.__version__,
            cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(),
            dtype="bf16",
            numpy=np.__version__,
            peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
            features=out.as_posix(),
            sha256=sha256(out),
        ),
    )


def score(run):
    vectors = {}
    data = read_rows(SPLIT)
    for stage in ("tts", "rush"):
        path = feature_dir(run) / (stage + ".npz")
        meta = json.loads((run / (stage + ".json")).read_text(encoding="utf-8"))
        if sha256(path) != meta["sha256"]:
            raise ValueError("Feature digest changed")
        with np.load(path, allow_pickle=False) as batch:
            if list(batch["ids"]) != [r["sample_id"] for r in data]:
                raise ValueError("Feature order changed")
            vectors.update({k: batch[k] for k in batch.files if k != "ids"})
    return evaluate(data, vectors)


def verify_run(run):
    meta = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    if (
        meta["status"] != "completed"
        or sha256(run / "protocol/lock.json") != meta["lock_sha256"]
        or any(sha256(run / name) != h for name, h in meta["checksums"].items())
    ):
        raise ValueError("Evidence incomplete or altered")
    spec = json.loads((run / "protocol/lock.json").read_text(encoding="utf-8"))
    if (
        sha256(SPLIT) != spec["files"][SPLIT.as_posix()]
        or sha256(run / "protocol/design.md") != spec["design_sha256"]
        or any(sha256(run / "protocol" / p) != spec["files"][p] for p in CODE)
    ):
        raise ValueError("Protocol or split changed")
    stats, samples = score(run)
    if stats != json.loads((run / "summary.json").read_text(encoding="utf-8")) or samples != read_rows(
        run / "samples.jsonl"
    ):
        raise ValueError("Rescoring failed")
    print("Verified", len(samples), "predictions")


def report(run, stats):
    body = [
        f"# {run.name} · 句子检索",
        "",
        "每题从 24 句技术文本中检索同句。两种音色共用同一组目标。",
        "",
        "| 对照 | 首位命中 | 平均倒数排名 | 同技术词命中 | 错配命中数 P95 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for arm, a in stats["arms"].items():
        null = a["shuffle_p95_hits"]
        body.append(
            f"| {arm} | {a['hits']}/{a['total']} | {a['mrr']:.4f} | "
            f"{a['same_keyword_hits']}/{a['same_keyword_n']} | {null if null is not None else '—'} |"
        )
    body.extend(["", "## 配对差值", ""])
    for arm, p in stats["comparisons"].items():
        lo, hi = p["ci95_pp"]
        body.append(
            f"- {p['baseline']} → {arm} {p['delta_pp']:+.2f} 个百分点，"
            f"95% 区间 [{lo:.2f}, {hi:.2f}]，改对 {p['fixed']}，新增错误 {p['lost']}。"
        )
    body.extend(
        [
            "",
            "固定候选库，按原句重采样。结果限于合成语音和给定文字的内容对应关系。",
            "复现见 protocol/design.md，逐例见 samples.jsonl。",
        ]
    )
    return "\n".join(body) + "\n"


def execute(run):
    if run.exists() or feature_dir(run).exists():
        raise FileExistsError(run)
    verify_lock()
    run.mkdir(parents=True)
    meta = dict(
        run_id=run.name,
        experiment_id="E12",
        owner="Codex",
        start=datetime.now(UTC).isoformat(),
        status="running",
        platform=platform.platform(),
        commands=[],
        lock_sha256=sha256(LOCK / "lock.json"),
    )
    manifest = run / "manifest.json"
    write(manifest, meta)
    try:
        shutil.copytree(LOCK, run / "protocol")
        feature_dir(run).mkdir(parents=True)
        for stage, env in (("tts", ".venv"), ("rush", ".venv-rush")):
            cmd = [f"{env}/Scripts/python.exe", "-u", "-m", "evaluation.end_to_end.qwen_alignment", stage, run.name]
            meta["commands"].append(cmd)
            write(manifest, meta)
            with (run / f"{stage}.log").open("xb") as log:
                subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
            meta[stage] = json.loads((run / f"{stage}.json").read_text(encoding="utf-8"))
        verify_lock()
        summary, samples = score(run)
        lines(run / "samples.jsonl", samples)
        write(run / "summary.json", summary)
        (run / "report.md").write_text(report(run, summary), encoding="utf-8")
        meta["status"] = "completed"
    except BaseException as exc:
        meta.update(status="failed", error=repr(exc))
        raise
    finally:
        meta["end"] = datetime.now(UTC).isoformat()
        meta["checksums"] = {p.name: sha256(p) for p in run.iterdir() if p.is_file() and p != manifest}
        write(manifest, meta)
        print(run, sha256(manifest))


def main():
    import re

    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1", PYTHONUTF8="1")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "verify", "tts", "rush"))
    parser.add_argument("run_id", nargs="?")
    args = parser.parse_args()
    if args.action == "freeze":
        return freeze()
    if not re.fullmatch(r"E12-v1-\d{8}T\d{6}Z-\d{2}", args.run_id or ""):
        parser.error("Expected E12-v1-YYYYMMDDTHHMMSSZ-01")
    run = ROOT / args.run_id
    if args.action == "run":
        execute(run)
    elif args.action == "verify":
        verify_run(run)
    else:
        extract(run, args.action)


if __name__ == "__main__":
    main()
