"""Measure fixed VoiceAgent TTS replies, then score the saved audio in a separate process."""

import argparse
import asyncio
import csv
import json
import os
import random
import re
import shutil
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import yaml

from evaluation.asr.build_qwen3_corpus import sha256
from evaluation.asr.mixed_metrics import LATIN_WORD, mixed_scores, mixed_tokens, summarize_mixed
from evaluation.tts.metrics import evaluate_tts_samples
from inference.model_hub import REPO_ROOT, resolve_local_hf_snapshot

PROMPTS = Path(__file__).with_name("prompts.tsv")


def configure():
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", VOICE_AGENT_LOAD_HEAVY_MODELS="0")


def load_tts(engine):
    if engine == "cosyvoice3":
        from inference.tts.cosyvoice3_tts import CosyVoice3TTS

        return CosyVoice3TTS()

    if engine == "qwen3_trt":
        from inference.tts.qwen3_trt_tts import Qwen3TensorRTTTS

        return Qwen3TensorRTTTS()

    from inference.tts.qwen3_tts import Qwen3StreamingTTS
    from inference.tts.sherpa_onnx_tts import SherpaOnnxTTS

    if engine == "melo":
        return SherpaOnnxTTS(Path(os.getenv("VOICE_AGENT_MELO_TTS_DIR", "models/tts/onnx/vits-melo-tts-zh_en")))
    config = yaml.safe_load((REPO_ROOT / "configs/default.yaml").read_text(encoding="utf-8"))
    tts = Qwen3StreamingTTS(model_id=config["tts"]["model_id"], sample_rate=config["audio"]["output_sample_rate"])
    if not tts.ensure_loaded():
        raise RuntimeError("Qwen3 TTS weights must be loaded from the local cache")
    return tts


async def generate(tts, text):
    started = time.perf_counter()
    chunks = []
    ttfa_ms = None
    async for chunk in tts.synthesize_stream(text):
        if chunk.sample_rate != tts.sample_rate:
            raise ValueError("Unexpected sample-rate change during synthesis")
        if chunk.pcm16.size:
            if ttfa_ms is None:
                ttfa_ms = (time.perf_counter() - started) * 1000
            chunks.append(chunk.pcm16)
    elapsed = time.perf_counter() - started
    if not chunks or not any(np.any(chunk) for chunk in chunks):
        raise RuntimeError("TTS returned no speech")
    pcm = np.concatenate(chunks)
    return pcm, ttfa_ms, elapsed / (len(pcm) / tts.sample_rate)


def read_prompts(prompts):
    if prompts.suffix == ".lst":
        # Seed-TTS-Eval metadata: ID | reference text | reference audio | target text | optional target audio.
        rows = []
        for line in prompts.read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                columns = line.split("|")
                if len(columns) not in (4, 5):
                    raise ValueError("Invalid Seed-TTS-Eval metadata row")
                sample_id = columns[0].strip().removesuffix(".wav")
                rows.append({"id": sample_id, "category": "zh", "text": columns[3].strip()})
        return rows
    with prompts.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file, delimiter="\t"))


async def synthesize(engine, prompts, out, lock_path=None, side=None):
    configure()
    prompts_hash = sha256(prompts)
    acceptance = {}
    if lock_path is not None:
        from evaluation.acceptance import code_sha256, tts_lock

        lock_hash = sha256(lock_path)
        lock = tts_lock(lock_path)
        selection = lock["tts"] if "tts" in lock else lock["listening"]
        if (
            side not in ("baseline", "candidate")
            or lock[side].split(":", 1)[1] != engine
            or selection["selection_sha256"] != prompts_hash
            or lock["code_sha256"] != code_sha256()
        ):
            raise ValueError("TTS synthesis differs from the frozen configuration, code or selection")
        acceptance = {"acceptance_lock_sha256": lock_hash, "acceptance_side": side, "code_sha256": lock["code_sha256"]}
    rows = read_prompts(prompts)
    if (
        not rows
        or len({row["id"] for row in rows}) != len(rows)
        or any(not re.fullmatch(r"[\w-]+", row["id"]) or not row["text"].strip() for row in rows)
    ):
        raise ValueError("Invalid TTS prompts")
    out.mkdir(parents=True, exist_ok=False)
    tts = load_tts(engine)
    await generate(tts, rows[0]["text"])
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for index, row in enumerate(rows):
        torch.manual_seed(index)
        pcm, ttfa_ms, rtf = await generate(tts, row["text"])
        path = out / (row["id"] + ".wav")
        sf.write(path, pcm, tts.sample_rate, subtype="PCM_16")
        row.update(wav=path.name, sha256=sha256(path), ttfa_ms=ttfa_ms, rtf=rtf, audio_s=len(pcm) / tts.sample_rate)
    result = {
        "protocol": "fixed-text-tts-v1",
        "engine": engine,
        "backend": type(tts).__name__,
        "prompts_sha256": prompts_hash,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else None,
        "rows": rows,
        **acceptance,
    }
    if engine == "qwen3":
        snapshot, is_local = resolve_local_hf_snapshot(tts.model_id)
        result["model"] = tts.model_id
        result["revision"] = Path(snapshot).name if is_local else None
    if engine == "cosyvoice3":
        result["model"] = tts.model_id
        result["device"] = tts.device
    if engine == "qwen3_trt":
        files = [
            tts.trt_dir / "trt_manifest.json",
            tts.cp_trt.engine_path,
            tts.talker_trt.engine_path,
            tts.vocoder_trt.engine_path,
        ]
        result["model"] = str(tts.model_dir)
        result["revision"] = Path(tts.model_dir).name
        result["engine_sha256"] = {path.name: sha256(path) for path in files}
        result["engine_build_tensorrt_version"] = tts.manifest["tensorrt_version"]
    if sha256(prompts) != prompts_hash:
        raise ValueError("TTS prompts changed during synthesis")
    if acceptance and (sha256(lock_path) != lock_hash or code_sha256() != lock["code_sha256"]):
        raise ValueError("TTS acceptance lock or code changed during synthesis")
    (out / "synthesis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


def verified_wav(directory, row):
    path = directory / row["wav"]
    if Path(row["wav"]).name != row["wav"] or row["wav"] != row["id"] + ".wav" or sha256(path) != row["sha256"]:
        raise ValueError(f"TTS output changed: {path}")
    return path


def timing_percentiles(rows):
    stats = {}
    for name, digits in (("ttfa_ms", 2), ("rtf", 5)):
        values = np.array([row[name] for row in rows], dtype=float)
        if not values.size or not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"Invalid TTS timing samples: {name}")
        p50, p95 = np.percentile(values, [50, 95])
        stats.update({f"p50_{name}": round(float(p50), digits), f"p95_{name}": round(float(p95), digits)})
    return stats


def scored_metrics(rows):
    summary = asdict(
        evaluate_tts_samples(
            ["".join(mixed_tokens(row["text"])) for row in rows],
            ["".join(mixed_tokens(row["hypothesis"])) for row in rows],
            ttfa_ms_list=[row["ttfa_ms"] for row in rows],
            rtf_list=[row["rtf"] for row in rows],
        )
    )
    summary["mean_speaker_similarity"] = None
    summary["wer"] = None
    summary.update(timing_percentiles(rows))
    return summary


def score(directories, engine):
    configure()
    os.environ["VOICE_AGENT_ASR_LANGUAGE"] = "zh"
    from evaluation.asr.compare_asr_models import timed_transcript
    from inference.asr.nemotron_streaming import NemotronStreamingASR
    from inference.runtime_manager import wav_bytes_to_pcm16_16k

    scorer = NemotronStreamingASR(load_heavy_model=False)
    scorer.switch_backend(engine, load_weights=True)
    if scorer.asr_engine != engine or scorer.active_backend == "unloaded":
        raise RuntimeError(f"Fixed scoring ASR could not load {engine}")
    snapshot, local = resolve_local_hf_snapshot(scorer.model_id)
    for directory in directories:
        result = json.loads((directory / "synthesis.json").read_text(encoding="utf-8"))
        rows = result["rows"]
        for row in rows:
            path = verified_wav(directory, row)
            pcm = wav_bytes_to_pcm16_16k(path.read_bytes())
            row["hypothesis"], _ = timed_transcript(scorer, row["id"], pcm)
            if row["category"] == "mixed":
                row["terms"] = [word for word in mixed_tokens(row["text"]) if LATIN_WORD.fullmatch(word)]
        summary = scored_metrics(rows)
        source_groups = {}
        for row in rows:
            source_groups.setdefault(row.get("source_set", "project"), []).append(row)
        result.update(
            summary=summary,
            mixed=summarize_mixed(mixed_scores(rows)),
            by_source={
                source: {"samples": len(group), **scored_metrics(group)} for source, group in source_groups.items()
            },
            scorer={
                "engine": engine,
                "backend": scorer.active_backend,
                "model": scorer.model_id,
                "revision": Path(snapshot).name if local else None,
            },
        )
        (directory / "report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"engine": result["engine"], "summary": summary}, ensure_ascii=False))


def export_listening(baseline, candidate, out):
    manifests = [json.loads((path / "synthesis.json").read_text(encoding="utf-8")) for path in (baseline, candidate)]
    identity = [[(row["id"], row["text"]) for row in manifest["rows"]] for manifest in manifests]
    if not identity[0] or identity[0] != identity[1] or len({prompt for prompt, _ in identity[0]}) != len(identity[0]):
        raise ValueError("Listening sets must have the same unique ordered prompts")
    sources = []
    for side, directory, manifest in zip(("baseline", "candidate"), (baseline, candidate), manifests, strict=True):
        for row in manifest["rows"]:
            sources.append((side, row["id"], verified_wav(directory, row)))
    random.Random(0).shuffle(sources)
    out.mkdir(parents=True, exist_ok=False)
    share = out / "listening"
    share.mkdir()
    key = {}
    with (share / "ratings.tsv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, delimiter="\t")
        writer.writerow(("clip", "naturalness_1_to_5"))
        for index, (side, prompt, path) in enumerate(sources, start=1):
            clip = f"clip-{index:04}.wav"
            shutil.copyfile(path, share / clip)
            writer.writerow((clip, ""))
            key[clip] = {"side": side, "prompt": prompt}
    (out / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=2), encoding="utf-8")


def score_listening(key, ratings):
    clips = json.loads(key.read_text(encoding="utf-8"))
    if not clips or not ratings or len({path.resolve() for path in ratings}) != len(ratings):
        raise ValueError("Provide separate listening sheets")
    listeners = []
    for path in ratings:
        with path.open(encoding="utf-8-sig", newline="") as file:
            rows = list(csv.DictReader(file, delimiter="\t"))
        if len(rows) != len(clips) or {row["clip"] for row in rows} != set(clips):
            raise ValueError(f"Expected one rating per blind clip in {path}")
        scores = {"baseline": [], "candidate": []}
        for row in rows:
            rating = int(row["naturalness_1_to_5"])
            if not 1 <= rating <= 5:
                raise ValueError(f"Naturalness ratings must be between 1 and 5 in {path}")
            scores[clips[row["clip"]]["side"]].append(rating)
        listeners.append([np.mean(scores["baseline"]), np.mean(scores["candidate"])])
    old, new = np.asarray(listeners).T
    return {
        "listeners": len(listeners),
        "prompts": len(clips) // 2,
        "baseline_mos": float(old.mean()),
        "candidate_mos": float(new.mean()),
        "mos_delta": float((new - old).mean()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    synth = modes.add_parser("synthesize")
    synth.add_argument("--engine", choices=("melo", "qwen3", "qwen3_trt", "cosyvoice3"), required=True)
    synth.add_argument("--prompts", type=Path, default=PROMPTS)
    synth.add_argument("--out", type=Path, required=True)
    synth.add_argument("--acceptance-lock", type=Path, help="Freeze code, held-out prompts and engine")
    synth.add_argument("--side", choices=("baseline", "candidate"))
    judge = modes.add_parser("score")
    judge.add_argument("--engine", choices=("whisper_base", "whisper_turbo"), default="whisper_turbo")
    judge.add_argument("directories", nargs="+", type=Path)
    listen = modes.add_parser("listening-pack")
    listen.add_argument("--baseline", type=Path, required=True)
    listen.add_argument("--candidate", type=Path, required=True)
    listen.add_argument("--out", type=Path, required=True)
    ratings = modes.add_parser("listening-score")
    ratings.add_argument("--key", type=Path, required=True)
    ratings.add_argument("sheets", nargs="+", type=Path)
    args = parser.parse_args()
    if args.mode == "synthesize":
        if bool(args.acceptance_lock) != bool(args.side):
            parser.error("Locked synthesis requires --acceptance-lock and --side together")
        asyncio.run(synthesize(args.engine, args.prompts, args.out, args.acceptance_lock, args.side))
    elif args.mode == "score":
        score(args.directories, args.engine)
    elif args.mode == "listening-pack":
        export_listening(args.baseline, args.candidate, args.out)
    else:
        print(json.dumps(score_listening(args.key, args.sheets), ensure_ascii=False))
