"""E13. Freeze, extract and score the layer scan or the matched-speaker replication."""

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import soundfile as sf

from evaluation.asr.build_qwen3_corpus import read_rows, sha256
from evaluation.end_to_end import qwen_alignment as e12
from evaluation.end_to_end.alignment_metrics import RIDGE, SEED, SHUFFLES
from evaluation.end_to_end.layer_metrics import evaluate
from evaluation.end_to_end.qwen_alignment import lines, write

ROOT = Path("outputs/research/E13")
FEATURES = Path("data/processed/e13-v1")
DESIGN = Path("docs/live/research/E13_LAYERS.md")
MODULE = "evaluation.end_to_end.layer_probe"
SOURCES = (Path(__file__), Path("evaluation/asr/alignment_layers.py"), Path("evaluation/end_to_end/layer_metrics.py"))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def parent_data(parent, matched):
    if not matched:
        e12.verify_lock()
        e12.verify_run(parent)
        return read_rows(e12.SPLIT), None
    from evaluation.asr.build_thchs_alignment import verify

    if read(parent / "manifest.json")["part"] != "scan":
        raise ValueError("A verified layer scan is required")
    verify_run(parent)
    fit = read_rows(e12.SPLIT)[:100]
    return fit + verify(), read(parent / "summary.json")["candidate"]


def freeze(part, parent):
    lock = ROOT / "v1" / part
    split = Path("data/splits/e13-v1") / f"{part}.jsonl"
    if lock.exists() or split.exists():
        raise FileExistsError("Protocol already frozen")
    matched = part == "matched"
    rows, candidate = parent_data(parent, matched)
    design = DESIGN.read_text(encoding="utf-8").split("## 冻结与运行记录")[0]
    if matched and design != (parent / "protocol/design.md").read_text(encoding="utf-8"):
        raise ValueError("Matched design differs from the scan")
    lock.mkdir(parents=True)
    split.parent.mkdir(parents=True, exist_ok=True)
    lines(split, rows)
    sources = list(SOURCES)
    if matched:
        sources.append(Path("evaluation/asr/build_thchs_alignment.py"))
    for p in sources:
        shutil.copyfile(p, lock / p.name)
    (lock / "design.md").write_text(design, encoding="utf-8")
    write(
        lock / "lock.json",
        dict(
            part=part,
            git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            frozen=datetime.now(UTC).isoformat(),
            e12_sha256=sha256(e12.LOCK / "lock.json"),
            seed=SEED,
            ridge=RIDGE,
            shuffles=SHUFFLES if matched else 0,
            parent=parent.as_posix(),
            parent_sha256=sha256(parent / "manifest.json"),
            candidate=candidate,
            split=split.as_posix(),
            split_sha256=sha256(split),
            design_sha256=sha256(lock / "design.md"),
            files={p.resolve().relative_to(Path.cwd()).as_posix(): sha256(p) for p in sources},
        ),
    )
    print("Lock", sha256(lock / "lock.json"), "split", sha256(split), "candidate", candidate)


def checked(lock):
    cfg = read(lock / "lock.json")
    if (
        sha256(Path(cfg["split"])) != cfg["split_sha256"]
        or sha256(e12.LOCK / "lock.json") != cfg["e12_sha256"]
        or sha256(lock / "design.md") != cfg["design_sha256"]
        or sha256(Path(cfg["parent"]) / "manifest.json") != cfg["parent_sha256"]
        or any(sha256(Path(f)) != h or sha256(lock / Path(f).name) != h for f, h in cfg["files"].items())
    ):
        raise ValueError("Frozen inputs or implementation changed")
    return cfg


def extract(run, stage):
    import torch
    import transformers

    from evaluation.asr import alignment_layers, rush_alignment
    from evaluation.tts import qwen_alignment as talker

    cfg = checked(run / "protocol")
    if read(run / "manifest.json")["status"] != "running" or (stage == "tts" and cfg["part"] == "scan"):
        raise ValueError("Stage was not scheduled")
    data = read_rows(Path(cfg["split"]))
    if cfg["part"] == "matched":
        data = data[100:]
    torch.manual_seed(SEED)
    values = []
    if stage == "tts":
        model = talker.load()
        talker.extract(model, "预检。")
        # One fixed text target per sentence, irrespective of the human reader.
        for r in data[:24]:
            values.append(talker.extract(model, r["text"])["tts_in"])
    else:
        model = rush_alignment.load()
        alignment_layers.extract(model, "预检。", np.zeros(16000, dtype=np.float32))
        for i, r in enumerate(data):
            if i % 10 == 0:
                print(i + 1, r["sample_id"], flush=True)
            pcm, rate = sf.read(r["wav"], dtype="float32")
            if rate != 16000 or sha256(Path(r["wav"])) != r["sha256"]:
                raise ValueError(r["sample_id"])
            values.append(alignment_layers.extract(model, r["text"], pcm))
    path = FEATURES / run.name / (stage + ".npy")
    with path.open("xb") as f:
        np.save(f, np.stack(values), allow_pickle=False)
    write(
        run / (stage + ".json"),
        dict(
            sha256=sha256(path),
            count=len(values),
            features=path.as_posix(),
            python=platform.python_version(),
            numpy=np.__version__,
            gpu=torch.cuda.get_device_name(),
            torch=torch.__version__,
            cuda=torch.version.cuda,
            transformers=transformers.__version__,
            dtype="bf16",
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        ),
    )


def cached(run, stage):
    path = FEATURES / run.name / (stage + ".npy")
    if sha256(path) != read(run / (stage + ".json"))["sha256"]:
        raise ValueError("Feature digest changed")
    return np.load(path, allow_pickle=False)


def score(run):
    cfg = checked(run / "protocol")
    rows = read_rows(Path(cfg["split"]))
    parent = Path(cfg["parent"])
    x = cached(run, "rush")
    if cfg["part"] == "matched":
        x = np.concatenate([cached(parent, "rush")[:100], x])
        y = np.tile(cached(run, "tts"), (4, 1))
        original = Path(checked(parent / "protocol")["parent"])
    else:
        original = parent
        with np.load(e12.feature_dir(original) / "rush.npz") as prev:
            for b, branch in enumerate(("text", "base", "rush")):
                for layer, key in ((11, "mid"), (24, "last")):
                    if not np.array_equal(x[:, b, layer], prev[f"{branch}_{key}"]):
                        raise ValueError(f"E12 anchor drift: {branch}/{key}")
    tts = e12.feature_dir(original) / "tts.npz"
    if sha256(tts) != read(original / "tts.json")["sha256"]:
        raise ValueError("TTS target drift")
    with np.load(tts) as source:
        y = source["tts_in"] if cfg["part"] == "scan" else np.concatenate([source["tts_in"][:100], y])
    return evaluate(rows, x, y, candidate=cfg["candidate"])


def verify_run(run):
    meta = read(run / "manifest.json")
    if (
        meta["status"] != "completed"
        or sha256(run / "protocol/lock.json") != meta["lock_sha256"]
        or sha256(ROOT / "v1" / meta["part"] / "lock.json") != meta["lock_sha256"]
        or any(sha256(run / k) != v for k, v in meta["checksums"].items())
    ):
        raise ValueError("Evidence incomplete")
    verify_inputs(checked(run / "protocol"))
    stats, samples = score(run)
    if stats != read(run / "summary.json") or samples != read_rows(run / "samples.jsonl"):
        raise ValueError("Rescore mismatch")
    print("Verified", len(samples), "predictions", run.name)


def verify_inputs(cfg):
    data = parent_data(Path(cfg["parent"]), cfg["part"] == "matched")
    if data != (read_rows(Path(cfg["split"])), cfg["candidate"]):
        raise ValueError("Frozen split or candidate mismatch")


def report(stats, samples):
    body = [
        "# E13 · 24 选 1 同句检索",
        "",
        f"锁定候选为第 {stats['candidate']} 层。发音人顺序 {stats['speakers']}。",
        "",
        "| 层与对照 | 命中 | 按发音人 | 平均倒数排名 | 错配命中 P95 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for key, m in stats["arms"].items():
        null = m["shuffle_p95_hits"]
        body.append(
            f"| {key} | {m['hits']}/{m['total']} | {m['by_voice']} | {m['mrr']:.4f} | {null if null is not None else '—'} |"
        )
    body.extend(["", "## 主指标相对 final 的差值", ""])
    for name, c in stats["comparisons"].items():
        lo, hi = c["ci95_pp"]
        body.append(
            f"- {name} 变化 {c['delta_pp']:+.2f} 个百分点，按句重采样 95% 区间 [{lo:.2f}, {hi:.2f}]，改对 {c['fixed']}，新错 {c['lost']}。"
        )
    key = f"{stats['candidate']}_audio_fit"
    failures = [s["sample_id"] for s in samples if s["arm"] == key and s["rank"] != 1]
    body.extend(
        [
            "",
            f"判断为{stats['decision']}。候选未命中的样本有 {', '.join(failures) or '0 条'}。",
            "只衡量内容检索。配置、决定和复现命令见 protocol/design.md，逐条记录见 samples.jsonl。",
        ]
    )
    return "\n".join(body) + "\n"


def run_probe(part, run):
    if run.exists() or (FEATURES / run.name).exists():
        raise FileExistsError(run)
    lock = ROOT / "v1" / part
    cfg = checked(lock)
    verify_inputs(cfg)
    run.mkdir()
    meta = dict(
        part=part,
        run_id=run.name,
        parent=cfg["parent"],
        lock_sha256=sha256(lock / "lock.json"),
        start=datetime.now(UTC).isoformat(),
        owner="Codex",
        platform=platform.platform(),
        python=platform.python_version(),
        numpy=np.__version__,
        status="running",
        commands=[],
    )
    manifest = run / "manifest.json"
    try:
        shutil.copytree(lock, run / "protocol")
        (FEATURES / run.name).mkdir(parents=True)
        os.environ.update(
            HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1", PYTHONUTF8="1"
        )
        for stage, env in (("tts", ".venv"), ("rush", ".venv-rush")):
            if part == "scan" and stage == "tts":
                continue
            cmd = [f"{env}/Scripts/python.exe", "-u", "-m", MODULE, stage, run.name]
            meta["commands"].append(cmd)
            write(manifest, meta)
            with (run / f"{stage}.log").open("xb") as log:
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
        verify_inputs(checked(run / "protocol"))
        stats, samples = score(run)
        write(run / "summary.json", stats)
        lines(run / "samples.jsonl", samples)
        (run / "report.md").write_text(report(stats, samples), encoding="utf-8")
        meta["status"] = "completed"
    except BaseException as exc:
        meta.update(status="failed", error=repr(exc))
        raise
    finally:
        meta["end"] = datetime.now(UTC).isoformat()
        meta["checksums"] = {p.name: sha256(p) for p in run.iterdir() if p.is_file() and p != manifest}
        write(manifest, meta)
        print(run.name, sha256(manifest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze-scan", "freeze-matched", "scan", "matched", "verify", "rush", "tts"))
    parser.add_argument("id")
    args = parser.parse_args()
    root = e12.ROOT if args.action == "freeze-scan" else ROOT
    if not re.fullmatch(root.name + r"-v1-\d{8}T\d{6}Z-\d{2}", args.id):
        parser.error("Unexpected run ID")
    directory = root / args.id
    if args.action.startswith("freeze-"):
        freeze(args.action[7:], directory)
    elif args.action == "verify":
        verify_run(directory)
    elif args.action in ("tts", "rush"):
        extract(directory, args.action)
    else:
        run_probe(args.action, directory)
