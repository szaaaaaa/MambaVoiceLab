"""Assemble the fixed 70-case Chinese system regression from local frozen sources."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import soundfile as sf

from evaluation.asr.build_ascend_corpus import CORPUS as ASCEND_CORPUS
from evaluation.asr.build_ascend_corpus import verify_ascend
from evaluation.asr.build_qwen3_corpus import SPEAKERS, TECHNICAL_CORPUS, read_rows, sha256, verify
from evaluation.end_to_end.build_controlled_corpus import HOP, RATE, voiced_blocks
from evaluation.end_to_end.build_full_duplex_corpus import read_audio
from evaluation.end_to_end.build_humdial_corpus import PREFIX, SOURCE_SHA256, SOURCE_URL
from evaluation.end_to_end.run_pi_replay import verified_pcm

CONTROLLED_SHA256 = "1eeaa901f4395ee895c1e3cf90c1fb120087f7a0fadc70561e3ce9c8093699d7"
NORMAL = ("00378", "00403", "00900", "00158", "00422", "00427", "00451", "00007", "00057", "00078")
HUMDIAL = {
    "pause": (
        "wait_then_respond",
        (
            "0001_0003",
            "0002_0001",
            "0004_0002",
            "0006_0003",
            "0007_0002",
            "0008_0001",
            "0009_0002",
            "0012_0001",
            "0013_0002",
            "0014_0001",
        ),
    ),
    "wait": ("stop", ("0001_0003", "0002_0002", "0004_0001", "0007_0001", "0009_0001", "0012_0003")),
    "ask": (
        "interrupt_then_respond",
        ("0002_0001", "0003_0001", "0006_0001", "0007_0002", "0008_0001", "0009_0001_add"),
    ),
    "backchannel": (
        "keep_playing",
        ("0002_0001", "0003_0001", "0006_0002", "0008_0001", "0009_0003", "0010_0004", "0011_0001", "0012_0001"),
    ),
}
EXPECTED_ACTIONS = {
    "respond": 36,
    "wait_then_respond": 10,
    "stop": 6,
    "interrupt_then_respond": 6,
    "keep_playing": 8,
    "ignore": 4,
}


def annotated_segment(pcm, segment, bounds):
    left, right = bounds
    start, end = (round(segment[key] * RATE) for key in ("xmin", "xmax"))
    if not 0 <= left <= start < end <= right <= len(pcm):
        raise ValueError("HumDial segment is outside its source window")
    crop_start = max(left, start - 1920)
    clip = pcm[crop_start : min(right, end + 3200)]
    return clip, start - crop_start, end - crop_start, segment["text"].replace("[break]", "").strip()


def humdial_cases(archive):
    for scenario, (action, sources) in HUMDIAL.items():
        for source_id in sources:
            source = f"{PREFIX}/{scenario}/{source_id}"
            metadata = json.loads(archive.read(f"{source}.json"))["speech_segments"]
            pcm = read_audio(archive, f"{source}.wav")
            if len(metadata) != (1 if scenario == "pause" else 2):
                raise ValueError(f"Unexpected HumDial segments: {source}")
            separation = round(metadata[0]["xmax"] * RATE) if len(metadata) == 2 else 0
            excerpt, start, end, text = annotated_segment(pcm, metadata[-1], (separation, len(pcm)))
            sample_id = f"humdial-cn-{scenario}-{source_id}"
            row = dict(
                sample_id=sample_id,
                reference=text,
                action=action,
                condition=f"humdial_{scenario}",
                speech_start_sample=start,
                speech_end_sample=end,
                speech_end_annotation="source_annotation",
                speaker_id=None,
                session_id=f"humdial-cn-{source_id.split('_')[0]}",
                text_group_id=sample_id,
                source="humdial-fdbench",
                source_edition=SOURCE_URL,
                source_sha256=SOURCE_SHA256,
                source_path=f"{source}.wav",
            )
            context = None
            if scenario == "pause":
                voiced = voiced_blocks(excerpt)
                left = int(np.argmax(np.diff(voiced)))
                window = [(int(voiced[left]) + 1) * HOP, int(voiced[left + 1]) * HOP]
                if not start < window[0] < window[1] < end or window[1] - window[0] < RATE // 2:
                    raise ValueError(f"Cannot identify the expected long pause: {source}")
                row.update(pause_window_samples=window, pause_ms=(window[1] - window[0]) * 1000 // RATE)
            else:
                intervention_at = round(metadata[-1]["xmin"] * RATE)
                context, _, _, row["context_reference"] = annotated_segment(pcm, metadata[0], (0, intervention_at))
            yield row, excerpt, context


def prompt_case(directory, row, condition, speaker_id=None):
    audio = verified_pcm(directory, row["wav"], row["sha256"], row["id"])
    voiced = voiced_blocks(audio)
    if not len(voiced):
        raise ValueError(f"Unvoiced source recording: {row['id']}")
    sample_id = row["id"]
    return (
        dict(
            sample_id=sample_id,
            reference=row["text"],
            action="respond",
            condition=condition,
            speech_start_sample=int(voiced[0]) * HOP,
            speech_end_sample=min(len(audio), (int(voiced[-1]) + 1) * HOP),
            speech_end_annotation="energy_proxy",
            speaker_id=speaker_id,
            session_id=sample_id if speaker_id is None else f"{speaker_id}-session-{row['session_id']}",
            text_group_id=sample_id,
            source=row.get("source", "voiceagent-qwen3-technical"),
            source_revision=row.get("source_revision", row.get("tts_revision")),
            source_sha256=row["sha256"],
        ),
        audio,
        None,
    )


def read_cases(technical, ascend, controlled, archive):
    tech = read_rows(technical / "manifest.jsonl")
    verify(technical, tech, technical=True)
    by_id = {row["id"]: row for row in tech}
    chosen = [
        by_id[f"tech-{i:03}-{SPEAKERS[(i - 1) % len(SPEAKERS)]}"] for i in range(1, 25) if i not in (11, 12, 13, 14)
    ]
    prompts = [prompt_case(technical, row, "technical") for row in chosen]
    prompts.sort(key=lambda case: (case[0]["speech_end_sample"] - case[0]["speech_start_sample"], case[0]["sample_id"]))
    for index, (row, audio, context) in enumerate(prompts):
        yield dict(row, condition="technical_short" if index < 10 else "technical_long"), audio, context

    real = read_rows(ascend / "manifest.jsonl")
    verify_ascend(ascend, real)
    if real[0]["source_split"] != "validation":
        raise ValueError("The ASCEND test split is reserved for acceptance")
    by_id = {row["source_id"]: row for row in real}
    for source_id in NORMAL:
        row = by_id[source_id]
        yield prompt_case(ascend, row, "ascend_normal_end", speaker_id=f"ascend-speaker-{row['speaker_id']}")

    with archive.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != SOURCE_SHA256:
            raise ValueError("HumDial archive changed")
    with ZipFile(archive) as zipped:
        yield from humdial_cases(zipped)

    if sha256(controlled) != CONTROLLED_SHA256:
        raise ValueError("Controlled noise inventory changed")
    for row in read_rows(controlled):
        is_control = row["condition"] in ("weak_-20db", "noise_5db_snr") and row["source_recording_id"].startswith(
            ("tech-011-", "tech-012-", "tech-013-")
        )
        if is_control or row["condition"] == "noise_only":
            yield (
                dict(row, source="voiceagent-controlled-v1"),
                verified_pcm(controlled.resolve().parent, row["audio"], row["sha256"], row["sample_id"]),
                None,
            )


def build(technical, ascend, controlled, archive, out):
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temporary:
        stage = Path(temporary) / "corpus"
        stage.mkdir()
        rows = []
        for row, audio, context in read_cases(technical.resolve(), ascend.resolve(), controlled, archive):
            target = stage / f"{row['sample_id']}.wav"
            if target.exists():
                raise ValueError(f"Duplicate system case: {row['sample_id']}")
            sf.write(target, audio, RATE, subtype="PCM_16")
            row.update(split="regression", language="zh", audio=target.name, sha256=sha256(target))
            if context is not None:
                target = stage / f"{row['sample_id']}-context.wav"
                sf.write(target, context, RATE, subtype="PCM_16")
                row.update(context_audio=target.name, context_sha256=sha256(target))
            rows.append(row)
        if Counter(row["action"] for row in rows) != EXPECTED_ACTIONS:
            raise ValueError("System regression inventory has unexpected action counts")
        (stage / "manifest.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
            encoding="utf-8",
            newline="\n",
        )
        stage.rename(out)
    return out / "manifest.jsonl"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--humdial-zip", type=Path, required=True)
    parser.add_argument("--technical", type=Path, default=TECHNICAL_CORPUS)
    parser.add_argument("--ascend", type=Path, default=ASCEND_CORPUS)
    parser.add_argument("--controlled", type=Path, default=Path("data/eval_sets/system/voice-agent-controlled-v1/manifest.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("data/eval_sets/system/voice-agent-system-70-zh-v1"))
    args = parser.parse_args()
    manifest = build(args.technical, args.ascend, args.controlled, args.humdial_zip, args.out)
    print(f"{manifest} sha256={sha256(manifest)}")
