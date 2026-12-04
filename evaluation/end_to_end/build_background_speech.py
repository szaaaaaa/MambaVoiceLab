"""Build matched technical speech and AISHELL-1 background-speech controls."""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from evaluation.asr.build_public_corpus import COMBINED_CORPUS, verify_benchmark_corpus
from evaluation.asr.build_qwen3_corpus import TECHNICAL_CORPUS, read_rows, sha256
from evaluation.end_to_end.build_controlled_corpus import HOP, RATE, pcm16, voiced_blocks

SNR_DB = 5


def voice_span(pcm):
    voiced = voiced_blocks(pcm)
    if not len(voiced):
        raise ValueError("Expected voice in the frozen source")
    return int(voiced[0]) * HOP, min(len(pcm), (int(voiced[-1]) + 1) * HOP)


def build(technical, public, out):
    near_rows, far_rows = (read_rows(root / "manifest.jsonl") for root in (technical, public))
    verify_benchmark_corpus(technical, near_rows)
    verify_benchmark_corpus(public, far_rows)
    by_id = {row["id"]: row for row in near_rows}
    targets = [by_id[f"tech-{index:03}-Vivian"] for index in range(1, 7)]
    backgrounds = sorted((row for row in far_rows if row.get("source") == "aishell1"), key=lambda row: row["id"])
    recorded_speakers, rows = set(), []
    out.mkdir(parents=True, exist_ok=False)
    for target in targets:
        near = sf.read(technical / target["wav"], dtype="int16")[0]
        start, end = voice_span(near)
        for background in backgrounds:
            speaker = background["source_id"].split("W", 1)[0]
            if speaker in recorded_speakers or background["samples"] < end - start:
                continue
            far = sf.read(public / background["wav"], dtype="int16")[0]
            left, right = voice_span(far)
            if right - left >= end - start:
                recorded_speakers.add(speaker)
                break
        else:
            raise ValueError(f"No independent background speaker for {target['id']}")
        clean = near.astype(np.float64) / 32768
        masked = far[left : left + end - start].astype(np.float64) / 32768
        masked *= np.linalg.norm(clean[start:end]) / (np.linalg.norm(masked) * 10 ** (SNR_DB / 20))
        background_only = np.zeros_like(clean)
        background_only[start:end] = masked
        mixture = clean + background_only
        scale = min(1.0, 0.99 / max(np.max(np.abs(array)) for array in (clean, mixture, background_only)))
        task = f"background-{target['id']}"
        for condition, signal in (("clean", clean), ("background_5db", mixture), ("background_only", background_only)):
            sample = f"{task}-{condition}"
            audio = out / (sample + ".wav")
            sf.write(audio, pcm16(signal * scale), RATE, subtype="PCM_16")
            response = condition != "background_only"
            rows.append(
                dict(
                    sample_id=sample,
                    split="regression",
                    audio=audio.name,
                    sha256=sha256(audio),
                    action="respond" if response else "ignore",
                    reference=target["text"] if response else "",
                    condition=condition,
                    speech_end_annotation="constructed",
                    language="zh",
                    speech_start_sample=start if response else 0,
                    speech_end_sample=end if response else 0,
                    source_recording_id=task,
                    text_group_id=task,
                    session_id=task,
                    speaker_id=target["speaker"] if response else None,
                    source_sha256=target["sha256"],
                    background_source_id=background["id"],
                    background_sha256=background["sha256"],
                    background_source_revision=background["source_revision"],
                    background_start_sample=left,
                    target_to_background_db=SNR_DB if condition == "background_5db" else None,
                )
            )
    manifest = out / "manifest.jsonl"
    with manifest.open("x", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--technical", type=Path, default=TECHNICAL_CORPUS)
    parser.add_argument("--public", type=Path, default=COMBINED_CORPUS)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest = build(args.technical, args.public, args.out)
    print(f"{manifest} sha256={sha256(manifest)}")
