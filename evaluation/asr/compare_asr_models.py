"""Compare local ASR engines (Whisper base, Whisper large-v3-turbo, Qwen3-ASR 0.6B, SenseVoice ONNX)."""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from evaluation.asr.metrics import evaluate_asr_predictions
from inference.asr.nemotron_streaming import NemotronStreamingASR

AB_CORPUS_REFERENCES = [
    ("请用繁体字写这段话", False),
    ("我们需要核对翻译的原文", False),
    ("这份方案的实施范围有限", False),
    ("给我重点讲讲encoder的模块", False),
    ("解释一下transformer和encoder的区别", False),
    ("先训练transformer再评估encoder", False),
    ("停下", True),
    ("继续说", True),
]


def normalize(text: str) -> str:
    return re.sub(r"[\W_]", "", text.lower())


def technical_recall(refs: list[str], hyps: list[str]) -> float:
    matches = [
        bool(re.search(rf"(?<![a-z]){term}(?![a-z])", hyp.lower()))
        for ref, hyp in zip(refs, hyps, strict=True)
        for term in ("encoder", "transformer")
        if term in ref.lower()
    ]
    return round(sum(matches) / len(matches), 5) if matches else 1.0


def load_ab_corpus(corpus_dir: Path) -> list[tuple[str, bool, np.ndarray]]:
    items: list[tuple[str, bool, np.ndarray]] = []
    for idx, (ref, is_cmd) in enumerate(AB_CORPUS_REFERENCES):
        npy_path = corpus_dir / f"{idx:02d}.npy"
        if not npy_path.is_file():
            raise FileNotFoundError(f"Missing corpus audio file: {npy_path}")
        arr = np.load(npy_path).astype(np.float32)
        if np.max(np.abs(arr)) <= 1.5:
            pcm16 = np.clip(arr * 32767.0, -32768, 32767).astype(np.int16)
        else:
            pcm16 = np.clip(arr, -32768, 32767).astype(np.int16)
        items.append((ref, is_cmd, pcm16))
    return items


def timed_transcript(asr: NemotronStreamingASR, session: str, pcm16: np.ndarray) -> tuple[str, float]:
    t0 = time.perf_counter()
    try:
        asr.process_chunk(session, pcm16, is_speech=True, extract_features=False)
        out = asr.finalize_utterance(session)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return out.partial_text.strip(), time.perf_counter() - t0
    finally:
        asr.reset_state(session)


def benchmark_engine(
    asr: NemotronStreamingASR,
    engine: str,
    corpus: list[tuple[str, bool, np.ndarray]],
) -> dict[str, Any]:
    asr.unload_models()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t_load = time.perf_counter()
    asr.switch_backend(engine, load_weights=True)
    load_s = round(time.perf_counter() - t_load, 3)

    # Warmup one clip so cold CUDA kernels don't skew latency/RTF.
    warm_pcm = corpus[4][2]
    asr.process_chunk("warmup", warm_pcm, is_speech=True, extract_features=False)
    asr.finalize_utterance("warmup")
    asr.reset_state("warmup")
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    trials: dict[str, dict[str, Any]] = {}
    refs: list[str] = []
    hyps: list[str] = []
    cmd_flags: list[bool] = []
    durations_s: list[float] = []
    compute_s_list: list[float] = []

    for idx, (ref, is_cmd, pcm16) in enumerate(corpus):
        sess = f"bench_{engine}_{idx}"
        dur_s = pcm16.size / 16000.0
        hyp, elapsed_s = timed_transcript(asr, sess, pcm16)
        refs.append(ref)
        hyps.append(hyp)
        cmd_flags.append(is_cmd)
        durations_s.append(dur_s)
        compute_s_list.append(elapsed_s)
        trials[ref] = {
            "hypothesis": hyp,
            "duration_s": round(dur_s, 3),
            "decode_ms": round(elapsed_s * 1000.0, 2),
            "rtf": round(elapsed_s / max(1e-6, dur_s), 4),
        }

    eval_report = evaluate_asr_predictions(
        [normalize(r) for r in refs],
        [normalize(h) for h in hyps],
        command_flags=cmd_flags,
        audio_durations_s=durations_s,
        compute_times_s=compute_s_list,
    )
    decode_ms_list = [t["decode_ms"] for t in trials.values()]
    vram_alloc_mb = (
        round(torch.cuda.memory_allocated() / (1024 * 1024), 1)
        if torch.cuda.is_available()
        else 0.0
    )
    vram_peak_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        if torch.cuda.is_available()
        else 0.0
    )

    return {
        "engine": engine,
        "backend": asr.active_backend,
        "model_id": asr.model_id,
        "device": asr.device,
        "load_s": load_s,
        "vram_allocated_mb": vram_alloc_mb,
        "vram_peak_mb": vram_peak_mb,
        "asr": asdict(eval_report),
        "technical_term_recall": technical_recall(refs, hyps),
        "decode_ms_mean": round(float(np.mean(decode_ms_list)), 2),
        "decode_ms_p95": round(float(np.percentile(decode_ms_list, 95)), 2),
        "trials": trials,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("data/eval_sets/asr/asr-model-ab-corpus"))
    parser.add_argument(
        "--engines",
        nargs="+",
        default=["whisper_base", "whisper_turbo", "qwen3_asr", "sensevoice"],
    )
    parser.add_argument("--out", type=Path, default=Path("outputs/asr-4model-compare.json"))
    args = parser.parse_args()

    os.environ["VOICE_AGENT_LOAD_HEAVY_MODELS"] = "0"
    os.environ["VOICE_AGENT_ASR_LANGUAGE"] = "zh"
    corpus = load_ab_corpus(args.corpus)
    asr = NemotronStreamingASR(load_heavy_model=False)

    results: dict[str, Any] = {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "corpus": args.corpus.as_posix(),
        "sample_count": len(corpus),
        "models": {},
    }

    for engine in args.engines:
        print(f"Benchmarking {engine}...", flush=True)
        res = benchmark_engine(asr, engine, corpus)
        results["models"][engine] = res
        print(
            f"  {engine}: CER={res['asr']['cer']:.4f}, tech_recall={res['technical_term_recall']:.4f}, "
            f"cmd_acc={res['asr']['command_accuracy']:.4f}, RTF={res['asr']['mean_rtf']:.4f}, "
            f"mean_ms={res['decode_ms_mean']:.1f}, peak_vram={res['vram_peak_mb']} MB",
            flush=True,
        )

    asr.unload_models()
    results["vram_after_unload_mb"] = (
        round(torch.cuda.memory_allocated() / (1024 * 1024), 1)
        if torch.cuda.is_available()
        else 0.0
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved report -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
