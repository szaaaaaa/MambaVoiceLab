"""Convert pinned Full-Duplex-Bench v1.5 clips into two-turn Pi replay cases."""

import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import soundfile as sf

from evaluation.asr.build_qwen3_corpus import sha256
from evaluation.end_to_end.build_controlled_corpus import HOP, RATE, voiced_blocks

SUBSETS = {
    "user_interruption": (
        "0560418f1d02e9d73a6136b24efac803daa63a2056d3f0d539a901fe9a70912e",
        "interrupt_then_respond",
        "current_turn_text",
    ),
    "user_backchannel": (
        "abe3f1765b542e1b3c47b90f2d18a24d5203e392a78f2b7c90474fac06a69bb9",
        "keep_playing",
        "backchannel_text",
    ),
    "talking_to_other": (
        "2029a0687190a3bc9a9ec65ec620f484d831cb9dcdacb025a46e16a39cf62bc1",
        "keep_playing",
        "current_turn_text",
    ),
}
SOURCE = "https://huggingface.co/datasets/zhaochenyang20/full-duplex-bench"


def read_audio(archive, name):
    pcm, rate = sf.read(io.BytesIO(archive.read(name)), dtype="int16")
    if rate != RATE or pcm.ndim != 1:
        raise ValueError(f"Expected 16 kHz mono source: {name}")
    return pcm


def build(archives, out):
    for subset, (digest, _, _) in SUBSETS.items():
        if sha256(archives / f"{subset}.zip") != digest:
            raise ValueError(f"Full-Duplex-Bench archive changed: {subset}")
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for subset, (digest, action, text_field) in SUBSETS.items():
        with ZipFile(archives / f"{subset}.zip") as archive:
            for index in range(1, 6):
                origin = f"{subset}/{index}"
                meta = json.loads(archive.read(f"{origin}/metadata.json"))
                start, end = (round(t * RATE) for t in meta["timestamps"])
                pcm = read_audio(archive, f"{origin}/input.wav")
                clean_context = read_audio(archive, f"{origin}/clean_input.wav")[:start]
                active = voiced_blocks(clean_context)
                if not 0 < start < end <= len(pcm) or not active.size:
                    raise ValueError(f"Invalid overlap or context boundaries: {origin}")
                context_stop = min(start, (int(active[-1]) + 1) * HOP + 3200)
                sample_id = f"fdb-v15-{subset}-{index:03}"
                audio_start = max(0, start - 1920)
                audio = out / f"{sample_id}.wav"
                context = out / f"{sample_id}-context.wav"
                sf.write(audio, pcm[audio_start : end + 3200], RATE, subtype="PCM_16")
                sf.write(context, clean_context[:context_stop], RATE, subtype="PCM_16")
                rows.append(
                    dict(
                        sample_id=sample_id,
                        audio=audio.name,
                        sha256=sha256(audio),
                        context_audio=context.name,
                        context_sha256=sha256(context),
                        context_reference=meta["context_text"],
                        reference=meta[text_field],
                        split="regression",
                        action=action,
                        condition=subset,
                        source=SOURCE,
                        source_sha256=digest,
                        language="en",
                        source_path=origin,
                        source_recording_id=sample_id,
                        text_group_id=sample_id,
                        session_id=sample_id,
                        speaker_id=None,
                        speech_start_sample=start - audio_start,
                        speech_end_sample=end - audio_start,
                        speech_end_annotation="source_annotation",
                        source_overlap_samples=[start, end],
                    )
                )
    manifest = out / "manifest.jsonl"
    with manifest.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.archives, args.out)
    print(f"{result} sha256={sha256(result)}")
