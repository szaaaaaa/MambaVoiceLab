"""Freeze the synthesized Chinese conversation script for continuous Pi replay."""

import argparse
import json
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from evaluation.asr.build_qwen3_corpus import sha256
from evaluation.end_to_end.build_controlled_corpus import HOP, RATE, voiced_blocks
from evaluation.tts.benchmark import verified_wav


def synthesized_turns(sources):
    identity = None
    seen = set()
    for source in sources:
        manifest_path = source / "synthesis.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        model = tuple(manifest.get(key) for key in ("protocol", "engine", "backend", "model", "revision"))
        if identity is not None and model != identity:
            raise ValueError(f"Synthesis provenance differs: {source}")
        identity = model
        source_digest = sha256(manifest_path)
        for row in manifest["rows"]:
            if row["id"] in seen:
                raise ValueError(f"Duplicate synthesized turn: {row['id']}")
            seen.add(row["id"])
            yield verified_wav(source, row), row, source_digest


def build(sources, out):
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for path, row, source_digest in synthesized_turns(sources):
        pcm, rate = sf.read(path, dtype="float64")
        if pcm.ndim != 1:
            raise ValueError(f"Expected mono audio: {path}")
        if rate != RATE:
            divisor = gcd(rate, RATE)
            pcm = resample_poly(pcm, RATE // divisor, rate // divisor)
        pcm = np.round(np.clip(pcm * 32768, -32768, 32767)).astype(np.int16)
        voiced = voiced_blocks(pcm)
        if not voiced.size:
            raise ValueError(f"No speech to replay: {path}")
        start, end = int(voiced[0]) * HOP, min(len(pcm), (int(voiced[-1]) + 1) * HOP)
        target = out / path.name
        sf.write(target, pcm, RATE, subtype="PCM_16")
        rows.append(
            dict(
                sample_id=row["id"],
                audio=target.name,
                sha256=sha256(target),
                source_sha256=row["sha256"],
                source_manifest_sha256=source_digest,
                split="regression",
                action=row["action"],
                reference=row["text"],
                session_id=row["session_id"],
                turn_index=int(row["turn_index"]),
                text_group_id=row["id"],
                speaker_id=None,
                language="zh",
                speech_start_sample=start,
                speech_end_sample=end,
                speech_end_annotation="constructed",
            )
        )
    result = out / "manifest.jsonl"
    with result.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--synthesis", action="append", type=Path, required=True, help="Synthesis directory in session order"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.synthesis, args.out)
    print(f"{result} sha256={sha256(result)}")
