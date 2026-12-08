"""Freeze pause, weak-speech and noise controls for the paced Pi regression."""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import lfilter

from evaluation.asr.build_public_corpus import verify_benchmark_corpus
from evaluation.asr.build_qwen3_corpus import TECHNICAL_CORPUS, read_rows, sha256

RATE = 16000
HOP = 160
PAUSE_MS = (200, 320, 370, 470, 520, 800, 1200, 2200)


def voiced_blocks(pcm):
    blocks = np.pad(pcm, (0, -len(pcm) % HOP)).reshape(-1, HOP).astype(np.float64) / 32768
    return np.flatnonzero(np.mean(blocks**2, axis=1) > 10 ** (-45 / 10))


def replace_pause(pcm, duration_ms):
    voiced = voiced_blocks(pcm)
    if len(voiced) < 2:
        raise ValueError("Expected recorded speech on both sides of a pause")
    largest = int(np.argmax(np.diff(voiced)))
    left, right = (int(voiced[largest]) + 1) * HOP, int(voiced[largest + 1]) * HOP
    if right - left < RATE // 2 or min(left, len(pcm) - right) < RATE // 4:
        raise ValueError("Expected a long, internal pause in the source recording")
    quiet = np.zeros(duration_ms * (RATE // 1000), dtype=pcm.dtype)
    output = np.concatenate((pcm[:left], quiet, pcm[right:]))
    return output, [left, left + len(quiet)]


def shaped_noise(rng, samples):
    noise = lfilter([1], [1, -0.92], rng.standard_normal(samples))
    return noise / np.sqrt(np.mean(noise**2))


def pcm16(signal):
    return np.round(np.clip(signal * 32768, -32768, 32767)).astype(np.int16)


def build(humdial, technical, out):
    public_rows = read_rows(humdial)
    technical_rows = read_rows(technical / "manifest.jsonl")
    verify_benchmark_corpus(technical, technical_rows)
    pause_rows = [row for row in public_rows if row["action"] == "wait_then_respond"][:3]
    technical_ids = ("tech-011-Vivian", "tech-012-Ryan", "tech-013-Uncle_Fu", "tech-014-Vivian")
    technical_rows = {row["id"]: row for row in technical_rows}
    if len(pause_rows) != 3:
        raise ValueError("Expected three frozen HumDial pause source recordings")
    for row in pause_rows:
        if sha256(humdial.parent / row["audio"]) != row["sha256"]:
            raise ValueError(f"HumDial source changed: {row['sample_id']}")

    out.mkdir(parents=True, exist_ok=False)
    rows = []

    def write(sample_id, pcm, reference, action, start, end, condition, source, **metadata):
        target = out / f"{sample_id}.wav"
        sf.write(target, pcm, RATE, subtype="PCM_16")
        rows.append(
            dict(
                sample_id=sample_id,
                audio=target.name,
                sha256=sha256(target),
                split="regression",
                action=action,
                reference=reference,
                condition=condition,
                source_recording_id=source,
                speech_start_sample=start,
                speech_end_sample=end,
                speech_end_annotation="constructed",
                speaker_id=metadata.pop("speaker_id", None),
                session_id=source,
                text_group_id=source,
                **metadata,
            )
        )

    for row in pause_rows:
        pcm, rate = sf.read(humdial.parent / row["audio"], dtype="int16")
        if rate != RATE or pcm.ndim != 1:
            raise ValueError("Expected 16 kHz mono HumDial source")
        for duration_ms in PAUSE_MS:
            edited, window = replace_pause(pcm, duration_ms)
            write(
                f"{row['sample_id']}-{duration_ms}ms",
                edited,
                row["reference"],
                "wait_then_respond",
                row["speech_start_sample"],
                row["speech_end_sample"] + len(edited) - len(pcm),
                "pause",
                row["sample_id"],
                pause_ms=duration_ms,
                pause_window_samples=window,
                source_sha256=row["sha256"],
            )

    rng = np.random.default_rng(20261203)
    for sample_id in technical_ids:
        row = technical_rows[sample_id]
        pcm, _ = sf.read(technical / row["wav"], dtype="int16")
        voiced = voiced_blocks(pcm)
        start, end = int(voiced[0]) * HOP, min(len(pcm), (int(voiced[-1]) + 1) * HOP)
        signal = pcm.astype(np.float64) / 32768
        rms = np.sqrt(np.mean(signal[start:end] ** 2))
        mixed = signal + shaped_noise(rng, len(pcm)) * rms / 10 ** (5 / 20)
        for condition, audio in (("clean", pcm), ("weak_-20db", pcm16(signal * 0.1)), ("noise_5db_snr", pcm16(mixed))):
            write(
                f"{sample_id}-{condition}",
                audio,
                row["text"],
                "respond",
                start,
                end,
                condition,
                sample_id,
                speaker_id=row["speaker"],
                source_sha256=row["sha256"],
            )

    for index, level in enumerate((-36, -30, -24, -18), start=1):
        sample_id = f"noise-only-{index}"
        audio = pcm16(shaped_noise(rng, RATE * 4) * 10 ** (level / 20))
        write(sample_id, audio, "", "ignore", 0, 0, "noise_only", sample_id, rms_dbfs=level)

    manifest = out / "manifest.jsonl"
    with manifest.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--humdial", type=Path, default=Path("data/eval_sets/system/humdial-cn-regression-v1/manifest.jsonl"))
    parser.add_argument("--technical", type=Path, default=TECHNICAL_CORPUS)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.humdial, args.technical, args.out)
    print(f"{result} sha256={sha256(result)}")
