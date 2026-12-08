"""Prepare an annotation kit and import reviewed recordings into the Pi benchmark."""

import argparse
import csv
import json
import math
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
from filelock import FileLock
from scipy.signal import resample_poly

from evaluation.asr.build_qwen3_corpus import sha256

RATE = 16000
ACTION_TASKS = (
    ("respond", "问 encoder 输出，再用自己的话换成 decoder 的问题。"),
    ("respond", "问 Transformer 里的 attention 怎么影响输出。"),
    ("respond", "问 database 连接池的用途，一次混说，一次全用中文。"),
    ("respond", "自然口述一条 CUDA 版本、显卡或采样率信息。"),
    ("respond", "把日志里的 WebSocket 或 JSON 报错复述给同事。"),
    ("respond", "说一个代码路径和函数名，让对方帮你定位。"),
    ("respond", "先报错一个端口或版本号，再自我纠正。"),
    ("wait_then_respond", "问一个变量的含义，在句中停一下再说完。"),
    ("wait_then_respond", "用两段话说出一个技术疑问，中间保留一次思考停顿。"),
    ("interrupt_then_respond", "在播放旧回复时纠正助手，跟上新的技术问题。"),
    ("stop", "在播放中要求助手先停，命令结束后保持安静。"),
    ("keep_playing", "在播放中自然附和，示意助手继续讲。"),
)
FIELDS = (
    "sample_id",
    "split",
    "speaker_id",
    "session_id",
    "text_group_id",
    "action",
    "audio",
    "channel",
    "speech_start_ms",
    "speech_end_ms",
    "pause_start_ms",
    "pause_end_ms",
    "reference",
    "reviewed",
    "turn_index",
    "context_audio",
    "context_channel",
    "context_reference",
)
OVERLAP_ACTIONS = {"interrupt_then_respond", "stop", "keep_playing"}
ACTIONS = {action for action, _ in ACTION_TASKS} | {"ignore"}
HOLDOUT_TASKS = {
    "technical-acceptance": "technical_acceptance_tasks.tsv",
    "conversation-acceptance": "conversation_acceptance_tasks.tsv",
}


def write_table(path, fields, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_kit(out, task_fields, tasks, annotations):
    out.mkdir(parents=True, exist_ok=False)
    (out / "audio").mkdir()
    write_table(out / "tasks.tsv", task_fields, tasks)
    write_table(out / "annotations.tsv", FIELDS, annotations)


def make_kit(out, suite="pilot"):
    if suite != "pilot":
        source = Path(__file__).with_name(HOLDOUT_TASKS[suite])
        with source.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file, delimiter="\t")
            tasks, fields = list(reader), reader.fieldnames
        annotations = [
            dict(
                {key: value for key, value in task.items() if key != "task"},
                split="acceptance",
                text_group_id=task.get("session_id") or task["sample_id"],
            )
            for task in tasks
        ]
        write_kit(out, fields, tasks, annotations)
        return
    tasks, annotations = [], []
    for index, (action, task) in enumerate(ACTION_TASKS, start=1):
        group = f"pilot-task-{index:02}"
        for variant in "ab":
            sample = f"pilot-{index:02}{variant}"
            audio = f"audio/{sample}.wav"
            context = f"audio/{sample}-context.wav" if action in OVERLAP_ACTIONS else ""
            tasks.append(dict(sample_id=sample, action=action, audio=audio, context_audio=context, task=task))
            annotations.append(
                dict(
                    sample_id=sample,
                    split="regression",
                    text_group_id=group,
                    action=action,
                    audio=audio,
                    context_audio=context,
                )
            )
    write_kit(out, ("sample_id", "action", "audio", "context_audio", "task"), tasks, annotations)


def read_mono(root, relative_path, channel_text, sample):
    source = (root / relative_path).resolve()
    if not source.is_relative_to(root):
        raise ValueError(f"Recording escapes the annotation directory: {sample}")
    wave, rate = sf.read(source, dtype="float32", always_2d=True)
    channel = int(channel_text) if channel_text.strip() else (0 if wave.shape[1] == 1 else -1)
    if not 0 <= channel < wave.shape[1]:
        raise ValueError(f"Select a zero-based input channel for {sample}")
    mono = wave[:, channel]
    if not mono.size or not np.isfinite(mono).all():
        raise ValueError(f"Empty or non-finite PCM: {sample}")
    if rate != RATE:
        factor = math.gcd(rate, RATE)
        mono = resample_poly(mono, RATE // factor, rate // factor)
    return np.clip(mono, -1, 32767 / 32768), len(wave) * 1000 / rate, sha256(source), rate, channel


def import_recordings(sheet, out, *, splits=("regression", "acceptance"), reviewed_only=False):
    with sheet.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file, delimiter="\t"))
    if reviewed_only:
        rows = [row for row in rows if row["reviewed"].strip().lower() == "yes"]
    if not rows or len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError("Recording annotations are empty or contain duplicate IDs")
    out.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(f"{out}.lock", timeout=0):
        if out.exists() or out.is_symlink():
            raise FileExistsError(out)
        with TemporaryDirectory(dir=out.parent) as directory:
            stage = Path(directory) / "recordings"
            stage.mkdir()
            _write_recordings(rows, sheet.resolve().parent, stage, splits)
            stage.rename(out)
    return out / "manifest.jsonl"


def _write_recordings(rows, root, out, splits):
    manifest = []
    for row in rows:
        sample = row["sample_id"]
        action = row["action"]
        silence = action == "ignore"
        if (
            not re.fullmatch(r"[\w-]+", sample)
            or row["split"] not in splits
            or action not in ACTIONS
            or row["reviewed"].strip().lower() != "yes"
            or not row["session_id"].strip()
            or not row["text_group_id"].strip()
            or not silence
            and (not row["speaker_id"].strip() or not row["reference"].strip())
        ):
            raise ValueError(f"Missing or invalid human annotation for {sample}")
        mono, duration, raw_sha, rate, channel = read_mono(root, row["audio"], row["channel"], sample)
        start, end = (float(row[key]) for key in ("speech_start_ms", "speech_end_ms"))
        if not all(map(math.isfinite, (start, end))) or not (
            start == end == 0 if silence else 0 <= start < end <= duration
        ):
            raise ValueError(f"Timestamp outside recording: {sample}")
        start_sample, end_sample = round(start * RATE / 1000), round(end * RATE / 1000)
        if not silence and not 0 <= start_sample < end_sample <= len(mono):
            raise ValueError(f"Reviewed interval is empty or invalid after resampling: {sample}")
        target = out / f"{sample}.wav"
        sf.write(target, mono, RATE, subtype="PCM_16")
        record = dict(
            sample_id=sample,
            split=row["split"],
            audio=target.name,
            sha256=sha256(target),
            source_sha256=raw_sha,
            source_recording_id=raw_sha,
            source_channel=channel,
            source_rate_hz=rate,
            action=action,
            reference=row["reference"].strip(),
            text_group_id=row["text_group_id"].strip(),
            speaker_id=row["speaker_id"].strip() or None,
            session_id=row["session_id"].strip(),
            speech_start_sample=start_sample,
            speech_end_sample=end_sample,
            speech_end_annotation="human_reviewed",
        )
        if row.get("terms", "").strip():
            record["terms"] = row["terms"].split()
        if row.get("input_device", "").strip():
            record["input_device"] = row["input_device"].strip()
        if row.get("turn_index"):
            record["turn_index"] = int(row["turn_index"])
        if action == "wait_then_respond":
            pause = [float(row.get(key) or "nan") for key in ("pause_start_ms", "pause_end_ms")]
            if not start < pause[0] < pause[1] < end:
                raise ValueError(f"Mark both boundaries of the mid-utterance pause: {sample}")
            window = [round(boundary * RATE / 1000) for boundary in pause]
            if not start_sample < window[0] < window[1] < end_sample:
                raise ValueError(f"Pause boundaries collapse after resampling: {sample}")
            record["pause_window_samples"] = window
        context_path = row.get("context_audio", "").strip()
        context_ref = row.get("context_reference", "").strip()
        if context_path or context_ref:
            if action not in OVERLAP_ACTIONS or "turn_index" in record or not context_path or not context_ref:
                raise ValueError(
                    f"Provide the recorded opening question and transcript for a standalone overlap: {sample}"
                )
            context, _, context_raw_sha, _, _ = read_mono(root, context_path, row.get("context_channel", ""), sample)
            context_target = out / f"{sample}.context.wav"
            sf.write(context_target, context, RATE, subtype="PCM_16")
            record.update(
                context_audio=context_target.name,
                context_sha256=sha256(context_target),
                context_reference=context_ref,
                context_source_sha256=context_raw_sha,
            )
        elif action in OVERLAP_ACTIONS and row["split"] == "acceptance" and "turn_index" not in record:
            raise ValueError(
                f"Acceptance overlap requires a recorded opening question or earlier conversation turn: {sample}"
            )
        manifest.append(record)
    with (out / "manifest.jsonl").open("x", encoding="utf-8", newline="\n") as file:
        for row in manifest:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    kit = commands.add_parser("kit")
    kit.add_argument("--suite", choices=("pilot", *HOLDOUT_TASKS), default="pilot")
    kit.add_argument("--out", type=Path, required=True)
    ingest = commands.add_parser("import")
    ingest.add_argument("--annotations", type=Path, required=True)
    ingest.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "kit":
        make_kit(args.out, args.suite)
    else:
        print(import_recordings(args.annotations, args.out))
