"""Convert the official HumDial Mandarin interactions into fixed Pi regression probes."""

import argparse
import io
import json
import re
from pathlib import Path
from zipfile import ZipFile

import soundfile as sf

from evaluation.asr.build_qwen3_corpus import sha256

SOURCE_URL = (
    "https://huggingface.co/datasets/ASLP-lab/HumDial-FDBench/resolve/"
    "ed1770a6265ffe9f0e5cd999290936ccab43482b/Humdial-Track2-Test.zip"
)
SOURCE_SHA256 = "50de11aeb1520301719d8784751ad1843b9764dc052de0b692566f87f9e3d995"
SCENARIOS = {"pause": "wait_then_respond", "wait": "stop", "backchannel": "keep_playing"}
PREFIX = "test/cn_test_nondev"
RATE = 16000


def crop(archive, metadata, scenario):
    segments = json.loads(archive.read(metadata))["speech_segments"]
    segment = segments[-1]
    if len(segments) != (1 if scenario == "pause" else 2):
        raise ValueError(f"Unexpected segments in {metadata}")
    source = metadata.removesuffix(".json") + ".wav"
    pcm, rate = sf.read(io.BytesIO(archive.read(source)), dtype="int16")
    onset, end = round(segment["xmin"] * RATE), round(segment["xmax"] * RATE)
    if rate != RATE or pcm.ndim != 1 or not 0 <= onset < end <= len(pcm):
        raise ValueError(f"Unexpected PCM or boundaries in {source}")
    start = max(0, onset - 1920)
    stop = min(len(pcm), end + 3200)
    return source, pcm[start:stop], onset, end, start, segment["text"].replace("[break]", "").strip()


def build(source_zip, out):
    if sha256(source_zip) != SOURCE_SHA256:
        raise ValueError("HumDial archive does not match the pinned SHA-256")
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    with ZipFile(source_zip) as archive:
        names = sorted(archive.namelist())
        for index, (scenario, action) in enumerate(SCENARIOS.items()):
            grouped = {}
            for name in names:
                match = re.fullmatch(rf"{PREFIX}/{scenario}/(\d{{4}})_(\d{{4}})\.json", name)
                if match:
                    grouped.setdefault(match[1], name)
            sources = list(grouped.items())[index * 5 : (index + 1) * 5]
            if len(sources) != 5:
                raise ValueError(f"Insufficient Mandarin source groups for {scenario}")
            for group, metadata in sources:
                source, pcm, onset, end, start, reference = crop(archive, metadata, scenario)
                sample_id = f"humdial-cn-{scenario}-{Path(metadata).stem}"
                target = out / f"{sample_id}.wav"
                sf.write(target, pcm, RATE, subtype="PCM_16")
                rows.append(
                    {
                        "sample_id": sample_id,
                        "audio": target.name,
                        "sha256": sha256(target),
                        "source": "humdial-fdbench",
                        "source_edition": SOURCE_URL,
                        "source_sha256": SOURCE_SHA256,
                        "source_path": source,
                        "source_speech_start_sample": onset,
                        "source_speech_end_sample": end,
                        "split": "regression",
                        "action": action,
                        "speech_start_sample": onset - start,
                        "speech_end_sample": end - start,
                        "speech_end_annotation": "source_annotation",
                        "speaker_id": None,
                        "session_id": f"humdial-cn-{group}",
                        "text_group_id": sample_id,
                        "reference": reference,
                    }
                )
    manifest = out / "manifest.jsonl"
    with manifest.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("data/eval_sets/system/humdial-cn-regression-v1"))
    args = parser.parse_args()
    result = build(args.zip, args.out)
    print(f"{result} sha256={sha256(result)}")
