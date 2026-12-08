"""Build or verify the frozen Qwen3 CustomVoice ASR evaluation corpus."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from filelock import FileLock
from scipy.signal import resample_poly

DEFAULT_CORPUS = Path("data/eval_sets/asr/qwen3-asr-v1")
TECHNICAL_CORPUS = Path("data/eval_sets/asr/qwen3-asr-technical-v1")
MODEL = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
PROMPTS = Path(__file__).with_name("qwen3_prompts.tsv")
SPEAKERS = ("Vivian", "Ryan", "Uncle_Fu")
BATCH = 6


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def cases(*, technical=False):
    prompts = PROMPTS.with_name("technical_prompts.tsv") if technical else PROMPTS
    prefix = "tech-" if technical else ""
    with prompts.open(encoding="utf-8") as file:
        for i, row in enumerate(csv.DictReader(file, delimiter="\t"), 1):
            for speaker in SPEAKERS:
                yield dict(
                    row,
                    id=f"{prefix}{i:03}-{speaker}",
                    speaker=speaker,
                    language="English" if row["category"] == "en" else "Chinese",
                )


def verify(directory, rows, *, complete=True, technical=False):
    expected = list(cases(technical=technical))
    if len(rows) > len(expected) or (complete and len(rows) != len(expected)):
        raise ValueError("Corpus has an unexpected number of samples")
    for case, row in zip(expected[: len(rows)], rows, strict=True):
        if any(row.get(key) != val for key, val in case.items()):
            raise ValueError(f"Corpus content changed: {case['id']}")
        verify_wav(directory, row)


def verify_wav(directory, row):
    wav = row["wav"]
    if wav != Path(wav).name or wav != row["id"] + ".wav":
        raise ValueError(f"Invalid corpus WAV name: {wav}")
    path = directory / wav
    if sha256(path) != row["sha256"]:
        raise ValueError(f"Corpus content changed: {path}")
    info = sf.info(path)
    if (
        (info.samplerate, info.channels, info.subtype) != (16000, 1, "PCM_16")
        or info.frames != row["samples"]
        or not info.frames
    ):
        raise ValueError(f"Invalid PCM format or length: {path}")


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def build(directory, *, technical=False):
    import torch

    from inference.model_hub import resolve_local_hf_snapshot

    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / "manifest.jsonl"
    with FileLock(str(directory / ".build.lock"), timeout=0):
        if manifest.exists():
            verify(directory, read_rows(manifest), technical=technical)
            return
        snapshot, local = resolve_local_hf_snapshot(MODEL)
        if not local:
            raise FileNotFoundError(f"Local weights required: {MODEL}")
        from qwen_tts import Qwen3TTSModel

        revision = Path(snapshot).name
        pending = directory / "progress.jsonl"
        rows = read_rows(pending) if pending.exists() else []
        verify(directory, rows, complete=False, technical=technical)
        if any(row["tts_revision"] != revision for row in rows):
            raise ValueError("Use a fresh corpus directory for a different TTS revision")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = Qwen3TTSModel.from_pretrained(
            snapshot,
            device_map=device,
            dtype=torch.bfloat16 if device == "cuda" else torch.float32,
            attn_implementation="sdpa",
            local_files_only=True,
        )
        prompts = list(cases(technical=technical))
        for start in range(len(rows), len(prompts), BATCH):
            batch = prompts[start : start + BATCH]
            seed = 20261202 + start
            torch.manual_seed(seed)
            with torch.inference_mode():
                wavs, sr = model.generate_custom_voice(
                    text=[r["text"] for r in batch],
                    speaker=[r["speaker"] for r in batch],
                    language=[r["language"] for r in batch],
                    max_new_tokens=160,
                )
            for case, wav in zip(batch, wavs, strict=True):
                factor = int(np.gcd(sr, 16000))
                pcm = resample_poly(wav, 16000 // factor, sr // factor)
                if pcm.ndim != 1 or not pcm.size or not np.isfinite(pcm).all() or np.max(np.abs(pcm)) < 0.001:
                    raise ValueError(f"Empty or invalid speech for {case['id']}")
                path = directory / (case["id"] + ".wav")
                sf.write(path, pcm, 16000, subtype="PCM_16")
                rows.append(
                    dict(
                        case,
                        wav=path.name,
                        samples=len(pcm),
                        sha256=sha256(path),
                        tts_model=MODEL,
                        tts_revision=revision,
                        batch_seed=seed,
                    )
                )
            tmp = directory / "progress.tmp"
            tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
            tmp.replace(pending)
            print(f"{len(rows)}/{len(prompts)}", flush=True)
        verify(directory, rows, technical=technical)
        pending.replace(manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--technical", action="store_true", help="Build the Chinese technical-term regression suite")
    args = parser.parse_args()
    directory = args.corpus or (TECHNICAL_CORPUS if args.technical else DEFAULT_CORPUS)
    build(directory, technical=args.technical)
