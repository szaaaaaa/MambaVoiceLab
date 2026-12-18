"""E12 v2. Apply unchanged synthetic fit vectors to a balanced ASCEND validation slice."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import soundfile as sf

from evaluation.asr.build_ascend_corpus import CORPUS, verify_ascend
from evaluation.asr.build_qwen3_corpus import read_rows, sha256
from evaluation.end_to_end import qwen_alignment as v1
from evaluation.end_to_end.alignment_metrics import RIDGE, SEED, SHUFFLES, centered, ranks, ridge_weights, unit

LOCK = v1.ROOT / "v2"
SPLIT = Path("data/splits/e12-v2/manifest.jsonl")
SOURCE = Path(__file__)
DOC = v1.DESIGN.with_name("E12_TRANSFER.md")
SPEAKERS = (7, 12, 20)


def select():
    entries = read_rows(CORPUS / "manifest.jsonl")
    verify_ascend(CORPUS, entries)
    if entries[0]["source_split"] != "validation":
        raise ValueError("Only the public validation split is allowed")
    used = read_rows(v1.SPLIT)
    text_count = Counter(r["text"].strip().casefold() for r in entries + used)
    result = []
    for speaker in SPEAKERS:
        pool = [r for r in entries if r["speaker_id"] == speaker and text_count[r["text"].strip().casefold()] == 1]
        pool.sort(key=lambda r: hashlib.sha256(("E12-v2:" + r["id"]).encode()).digest())
        result.extend(pool[:8])
    if len(result) != 24 or len({r["sha256"] for r in result + used}) != len(result + used):
        raise ValueError("Missing or overlapping audio")
    return result


def extract(run, stage):
    import torch
    import transformers

    if stage == "tts":
        from evaluation.tts import qwen_alignment as model
    else:
        from evaluation.asr import rush_alignment as model

    torch.manual_seed(SEED)
    net = model.load()
    model.extract(net, "预检。", *(() if stage == "tts" else (np.zeros(16000, dtype=np.float32),)))
    data = read_rows(SPLIT)
    vectors = []
    for r in data:
        print(r["id"], flush=True)
        args = () if stage == "tts" else (sf.read(CORPUS / r["wav"], dtype="float32")[0],)
        vectors.append(model.extract(net, r["text"], *args))
    out = Path("data/processed/e12-v2") / run.name / f"{stage}.npz"
    with out.open("xb") as f:
        np.savez(f, ids=[r["id"] for r in data], **{k: np.stack([v[k] for v in vectors]) for k in vectors[0]})
    v1.write(
        run / f"{stage}.json",
        dict(
            features=out.as_posix(),
            sha256=sha256(out),
            gpu=torch.cuda.get_device_name(),
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
            torch=torch.__version__,
            transformers=transformers.__version__,
            dtype="bf16",
        ),
    )


def score(run, parent):
    rows = read_rows(SPLIT)
    z = {}
    for stage in ("rush", "tts"):
        parent_meta, meta = [json.loads((d / f"{stage}.json").read_text()) for d in (parent, run)]
        if any(sha256(Path(m["features"])) != m["sha256"] for m in (parent_meta, meta)):
            raise ValueError("Feature digest changed")
        with np.load(parent_meta["features"]) as train, np.load(meta["features"]) as test:
            if test["ids"].tolist() != [r["id"] for r in rows]:
                raise ValueError("Order mismatch")
            for k in train.files:
                if k != "ids":
                    z[k] = centered(np.vstack([train[k][:100], test[k]]), 100)
    if not np.array_equal(z["base_in"], z["rush_in"]):
        raise ValueError("Projector mismatch")
    targets = np.arange(len(rows))
    rng = np.random.default_rng(SEED)
    permutations = np.array([rng.permutation(100) for _ in range(SHUFFLES)])
    samples, summary, hits = [], {}, {}

    def measure(label, query, target, fit=None):
        x, y = z[query][100:], z[target][100:]
        null = None
        if fit:
            w = ridge_weights(z[fit][:100], x)
            x = unit(w @ z[target][:100])
            control = w @ (z[target][:100] @ y.T)[permutations]
            null = float(np.percentile([(ranks(v, targets) == 1).sum() for v in control], 95))
        sim = x @ y.T
        rank = ranks(sim, targets)
        hits[label] = rank == 1
        summary[label] = dict(
            hits=int(hits[label].sum()),
            total=len(rows),
            by_speaker=hits[label].reshape(3, 8).sum(axis=1).tolist(),
            mrr=float(np.mean(1 / rank)),
            shuffle_p95_hits=null,
        )
        for i, r in enumerate(rows):
            best = np.flatnonzero(sim[i] == sim[i].max())
            samples.append(
                dict(
                    sample_id=r["id"],
                    group_id=r["speaker_id"],
                    arm=label,
                    repeat=1,
                    reference=r["id"],
                    prediction=rows[best[0]]["id"] if len(best) == 1 else None,
                    rank=int(rank[i]),
                    status="ok",
                )
            )

    measure("chain_rush", "rush_last", "tts_in", "text_last")
    measure("audio_fit", "rush_last", "tts_in", "rush_last")
    measure("projector", "base_last", "text_last")
    measure("projector_mid", "base_mid", "text_mid")
    measure("direct", "text_last", "tts_in")
    measure("mapped", "text_last", "tts_in", "text_last")
    measure("adapter", "rush_last", "text_last")
    measure("chain_base", "base_last", "tts_in", "text_last")
    pairs = [
        ("chain_rush", "audio_fit"),
        ("projector", "projector_mid"),
        ("direct", "mapped"),
        ("projector", "adapter"),
        ("chain_base", "chain_rush"),
    ]
    delta = {
        b: dict(
            baseline=a,
            delta_pp=float(100 * (hits[b].mean() - hits[a].mean())),
            fixed=int((~hits[a] & hits[b]).sum()),
            lost=int((hits[a] & ~hits[b]).sum()),
            ci95_pp=None,
        )
        for a, b in pairs
    }
    return dict(arms=summary, comparisons=delta), samples


def freeze(parent):
    if LOCK.exists() or SPLIT.exists():
        raise FileExistsError(LOCK)
    v1.verify_lock()
    v1.verify_run(parent)
    data = select()
    SPLIT.parent.mkdir(parents=True, exist_ok=True)
    v1.lines(SPLIT, data)
    LOCK.mkdir(parents=True)
    for f in (SOURCE, Path("evaluation/asr/build_ascend_corpus.py")):
        shutil.copyfile(f, LOCK / f.name)
    (LOCK / "design.md").write_text(DOC.read_text(encoding="utf-8").split("## 冻结与运行记录")[0], encoding="utf-8")
    v1.write(
        LOCK / "lock.json",
        dict(
            frozen=datetime.now(UTC).isoformat(),
            parent=parent.name,
            parent_sha256=sha256(parent / "manifest.json"),
            split=sha256(SPLIT),
            ridge=RIDGE,
            seed=SEED,
            files={p.name: sha256(p) for p in LOCK.iterdir()},
        ),
    )
    print(sha256(LOCK / "lock.json"), sha256(SPLIT))


def check(lock, parent):
    if (
        sha256(parent / "manifest.json") != lock["parent_sha256"]
        or sha256(SPLIT) != lock["split"]
        or lock["files"][SOURCE.name] != sha256(SOURCE)
        or read_rows(SPLIT) != select()
        or sha256(Path("evaluation/asr/build_ascend_corpus.py")) != lock["files"]["build_ascend_corpus.py"]
        or any(sha256(LOCK / k) != v for k, v in lock["files"].items())
    ):
        raise ValueError("Protocol changed")
    v1.verify_lock()
    v1.verify_run(parent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "verify", "tts", "rush"))
    parser.add_argument("id")
    args = parser.parse_args()
    version = 1 if args.action == "freeze" else 2
    if not re.fullmatch(rf"E12-v{version}-\d{{8}}T\d{{6}}Z-\d{{2}}", args.id):
        parser.error("Invalid run ID")
    run = v1.ROOT / args.id
    if args.action == "freeze":
        return freeze(run)
    if args.action in ("tts", "rush"):
        return extract(run, args.action)
    lock = json.loads((LOCK / "lock.json").read_text())
    parent = v1.ROOT / lock["parent"]
    if args.action == "verify":
        meta = json.loads((run / "manifest.json").read_text())
        if (
            meta["status"] != "completed"
            or sha256(SPLIT) != lock["split"]
            or meta["lock_sha256"] != sha256(LOCK / "lock.json")
            or any(sha256(run / p) != h for p, h in meta["checksums"].items())
        ):
            raise ValueError("Evidence incomplete")
        stats, samples = score(run, parent)
        if stats != json.loads((run / "summary.json").read_text()) or samples != read_rows(run / "samples.jsonl"):
            raise ValueError("Rescoring failed")
        print("Verified", len(samples), "predictions")
        return
    check(lock, parent)
    run.mkdir()
    meta = dict(
        run_id=run.name,
        parent=parent.name,
        status="running",
        start=datetime.now(UTC).isoformat(),
        owner="Codex",
        commands=[],
        lock_sha256=sha256(LOCK / "lock.json"),
    )
    try:
        shutil.copytree(LOCK, run / "protocol")
        (Path("data/processed/e12-v2") / args.id).mkdir(parents=True)
        os.environ.update(
            HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONUTF8="1", HF_HUB_DISABLE_PROGRESS_BARS="1"
        )
        for stage, env in (("tts", ".venv"), ("rush", ".venv-rush")):
            cmd = [f"{env}/Scripts/python.exe", "-u", "-m", "evaluation.end_to_end.alignment_transfer", stage, args.id]
            meta["commands"].append(cmd)
            v1.write(run / "manifest.json", meta)
            with (run / f"{stage}.log").open("xb") as log:
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
        check(lock, parent)
        stats, samples = score(run, parent)
        v1.lines(run / "samples.jsonl", samples)
        v1.write(run / "summary.json", stats)
        report = ["# E12 v2 · ASCEND 真人回归", "", "每组 24 选 1，按说话人 7、12、20 各 8 条。", ""]
        for b, p in stats["comparisons"].items():
            a = p["baseline"]
            report.append(
                f"- {a} → {b}，{stats['arms'][a]['hits']} → {stats['arms'][b]['hits']}，变化 {p['delta_pp']:+.2f} 个百分点"
            )
        report.extend(["", "只有三个说话人，仅报点估计。复现与停止条件见 protocol/design.md。"])
        (run / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
        meta["status"] = "completed"
    except BaseException as exc:
        meta.update(status="failed", error=repr(exc))
        raise
    finally:
        meta["end"] = datetime.now(UTC).isoformat()
        meta["checksums"] = {p.name: sha256(p) for p in run.iterdir() if p.is_file() and p.name != "manifest.json"}
        v1.write(run / "manifest.json", meta)
        print(run, sha256(run / "manifest.json"))


if __name__ == "__main__":
    main()
