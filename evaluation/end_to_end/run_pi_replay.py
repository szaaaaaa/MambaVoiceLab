"""Measure the real Pi controller and Python WS over a frozen, paced local PCM suite."""

import argparse
import json
import re
import subprocess
import sys
import time
from hashlib import sha256
from itertools import groupby, pairwise
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import numpy as np
import soundfile as sf
from jiwer import wer

from evaluation.acceptance import code_sha256
from evaluation.asr.build_public_corpus import verify_benchmark_corpus
from evaluation.asr.build_qwen3_corpus import TECHNICAL_CORPUS, read_rows
from evaluation.asr.mixed_metrics import LATIN_WORD, mixed_scores, mixed_tokens, summarize_mixed
from evaluation.asr.replay_realtime import CASES, load_audio
from evaluation.end_to_end import (
    ACCEPTANCE_CLUSTER_BY, CLUSTER_BY, REPLAY_ASR_ENGINES, REPLAY_PROTOCOL, REPLAY_TTS_ENGINES, TIMING_METRICS,
    add_pipeline_arguments,
)
from evaluation.end_to_end.interaction_metrics import interaction_metrics, response_coverage
from inference.model_hub import REPO_ROOT


def prepare(technical, historic, directory):
    manifest = technical / "manifest.jsonl"
    rows = read_rows(manifest)
    verify_benchmark_corpus(technical, rows)
    for name in CASES:
        if not (historic / f"{name}.npy").is_file():
            raise ValueError(f"Missing frozen B12/B13 source: {name}.npy")
    cached = load_audio(historic)
    audio = []
    for row in [row for row in rows if row["speaker"] == "Vivian"][:10]:
        pcm, _ = sf.read(technical / row["wav"], dtype="int16")
        audio.append((row["id"], row["text"], "respond", pcm))
    for name, action in (
        ("homophone", "respond"),
        ("mixed", "respond"),
        ("pause", "wait_then_respond"),
        ("weak_interrupt", "stop"),
        ("weak_backchannel", "keep_playing"),
    ):
        waveform = cached[name]
        if action in ("stop", "keep_playing"):
            waveform = waveform * (0.5 / np.max(np.abs(waveform)))
        audio.append((name, CASES[name][0], action, (waveform * 32767).astype(np.int16)))

    cases = []
    for sample_id, reference, action, pcm in audio:
        leading = 1600 if action in ("stop", "keep_playing") else 4800
        # shortcut: energy proxy for a synthetic pilot; calibrate official timing with reviewed sample indices.
        blocks = np.pad(pcm, (0, -pcm.size % 320)).reshape(-1, 320).astype(np.float32) / 32768
        voiced = np.flatnonzero(np.mean(blocks**2, axis=1) >= 10 ** (-50 / 10))
        if not voiced.size:
            raise ValueError(f"No detectable speech in {sample_id}")
        padded = np.pad(pcm, (leading, 22400 + (-pcm.size % 320))).astype("<i2").tobytes()
        audio_sha = sha256(padded).hexdigest()
        path = (directory / f"{sample_id}.pcm").resolve()
        if path.exists() and sha256(path.read_bytes()).hexdigest() != audio_sha:
            raise ValueError(f"Frozen PCM changed: {path}")
        path.write_bytes(padded)
        cases.append(
            {
                "id": sample_id,
                "reference": reference,
                "action": action,
                "speech_start_sample": leading + int(voiced[0]) * 320,
                "speech_end_sample": leading + min(pcm.size, (int(voiced[-1]) + 1) * 320),
                "anchor": "energy_proxy",
                "sha256": audio_sha,
                "pcm": str(path),
            }
        )
    return cases


def verified_pcm(root, audio, digest, sample_id):
    path = (root / audio).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Audio escapes manifest directory: {audio}")
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Audio content changed for {sample_id}")
    pcm, rate = sf.read(path, dtype="int16")
    if rate != 16000 or pcm.ndim != 1 or sf.info(path).subtype != "PCM_16" or not pcm.size:
        raise ValueError(f"Invalid reviewed PCM for {sample_id}")
    return pcm


def validate_conversation_order(cases):
    seen = set()
    for session, sequence in groupby(cases, lambda row: row["session_id"] if "turn_index" in row else None):
        if session is None:
            continue
        turns = list(sequence)
        if (
            not isinstance(session, str)
            or not re.fullmatch(r"[\w-]+", session)
            or session in seen
            or not 3 <= len(turns) <= 5
            or turns[0]["action"] not in ("respond", "wait_then_respond")
            or [turn["turn_index"] for turn in turns] != list(range(1, len(turns) + 1))
            or any("context_pcm" in turn for turn in turns)
            or any(
                previous["action"] in ("stop", "ignore")
                and current["action"] in ("stop", "keep_playing", "interrupt_then_respond")
                for previous, current in pairwise(turns)
            )
        ):
            raise ValueError(f"Invalid continuous conversation: {session}")
        seen.add(session)


def prepare_reviewed(manifest, directory, split):
    cases = []
    seen = set()
    root = manifest.resolve().parent
    rows = read_rows(manifest)
    for group in ("session_id", "text_group_id"):
        regression = {row[group] for row in rows if row["split"] == "regression"}
        acceptance = {row[group] for row in rows if row["split"] == "acceptance"}
        if regression & acceptance:
            raise ValueError(f"Reviewed regression and acceptance share {group}")
    for row in rows:
        sample_id = row["sample_id"]
        action = row["action"]
        if row["split"] != split:
            continue
        if not re.fullmatch(r"[\w-]+", sample_id) or sample_id in seen:
            raise ValueError(f"Invalid or duplicate review ID: {sample_id}")
        overlap = action in ("stop", "keep_playing", "interrupt_then_respond")
        if not overlap and action not in ("respond", "wait_then_respond", "ignore"):
            raise ValueError(f"Invalid expected action for {sample_id}")
        pcm = verified_pcm(root, row["audio"], row["sha256"], sample_id)
        start, end = row["speech_start_sample"], row["speech_end_sample"]
        anchor = row["speech_end_annotation"]
        allowed = (
            ("human_reviewed",)
            if split == "acceptance"
            else ("human_reviewed", "source_annotation", "constructed", "energy_proxy")
        )
        valid_speech_range = start == end == 0 if action == "ignore" else 0 <= start < end <= pcm.size
        if not valid_speech_range or anchor not in allowed:
            raise ValueError(f"Invalid reviewed PCM or speech boundaries for {sample_id}")
        leading = 1600 if overlap else 4800
        padded = np.pad(pcm, (leading, 22400 + (-pcm.size % 320))).astype("<i2").tobytes()
        target = (directory / f"{sample_id}.pcm").resolve()
        target.write_bytes(padded)
        case = {
            "id": sample_id,
            "reference": row["reference"],
            "action": action,
            "anchor": anchor,
            "speech_start_sample": start + leading,
            "speech_end_sample": end + leading,
            "sha256": sha256(padded).hexdigest(),
            "pcm": str(target),
            "session_id": row["session_id"],
            "speaker_id": row["speaker_id"],
            "text_group_id": row["text_group_id"],
        }
        for key in ("condition", "source", "source_recording_id", "pause_ms", "language", "turn_index"):
            if key in row:
                case[key] = row[key]
        if "turn_index" in case and (
            not isinstance(case["turn_index"], int)
            or isinstance(case["turn_index"], bool)
            or not isinstance(case["session_id"], str)
            or not case["session_id"]
        ):
            raise ValueError(f"Invalid session turn for {sample_id}")
        if "pause_window_samples" in row:
            left, right = row["pause_window_samples"]
            if action != "wait_then_respond" or not start < left < right < end:
                raise ValueError(f"Invalid mid-utterance pause boundaries for {sample_id}")
            case["pause_window_samples"] = [left + leading, right + leading]
        if action == "ignore":
            case["noise_exposure_ms"] = len(padded) / 32
        if "context_audio" in row:
            if not overlap or not row["context_reference"].strip():
                raise ValueError(f"Invalid overlap context for {sample_id}")
            context = verified_pcm(root, row["context_audio"], row["context_sha256"], sample_id)
            context_pcm = np.pad(context, (4800, 22400 + (-context.size % 320))).astype("<i2").tobytes()
            context_path = (directory / f"{sample_id}.context.pcm").resolve()
            context_path.write_bytes(context_pcm)
            case["context_pcm"] = str(context_path)
            case["context_pcm_sha256"] = sha256(context_pcm).hexdigest()
            case["context_reference"] = row["context_reference"]
        cases.append(case)
        seen.add(sample_id)
    if not cases:
        raise ValueError(f"No reviewed cases for {split}")
    validate_conversation_order(cases)
    return cases


def wait_ready(server, ready):
    for _ in range(600):
        if server.poll() is not None:
            raise RuntimeError("Replay backend exited before becoming ready; inspect server.log")
        if ready.is_file():
            base = "http://127.0.0.1:" + ready.read_text(encoding="ascii").strip()
            try:
                with urlopen(f"{base}/health", timeout=1) as response:
                    if response.status == 200:
                        return base
            except (URLError, TimeoutError):
                pass
        time.sleep(0.2)
    raise TimeoutError("Replay backend did not become ready; inspect server.log")


def summarize(samples):
    summary = {"passed": sum(row["ok"] for row in samples), "samples": len(samples)}
    summary["response_coverage"] = response_coverage(samples)
    summary["backend_errors"] = sum(row.get("error") is not None for row in samples)
    summary["interaction"] = interaction_metrics(samples)
    summary["by_action"] = {
        action: {
            "passed": sum(row["ok"] for row in samples if row["action"] == action),
            "samples": sum(row["action"] == action for row in samples),
        }
        for action in sorted({row["action"] for row in samples})
    }
    summary["events"] = {
        "speech_missed": sum(row["action"] != "ignore" and row.get("detected_speech") is False for row in samples),
        "early_commits": sum(row.get("early_commit") is True for row in samples),
        "overlap_unconfirmed": sum(row.get("overlap_confirmed") is False for row in samples),
        "old_audio_replayed": sum(row.get("old_audio_replayed") is True for row in samples),
        "partial_updates": sum(row.get("partial_updates", 0) for row in samples),
        "partial_revisions": sum(row.get("partial_revisions", 0) for row in samples),
    }
    conditions = sorted({row["condition"] for row in samples if "condition" in row})
    if conditions:
        summary["by_condition"] = {}
        for condition in conditions:
            selected = [row for row in samples if row.get("condition") == condition]
            summary["by_condition"][condition] = {
                "samples": len(selected),
                "passed": sum(row["ok"] for row in selected),
                "speech_missed": sum(
                    row["action"] != "ignore" and row.get("detected_speech") is False for row in selected
                ),
                "early_commits": sum(row.get("early_commit") is True for row in selected),
            }
    conversations = {}
    for row in samples:
        if "turn_index" in row:
            conversations.setdefault(row["session_id"], []).append(row)
    if conversations:
        summary["conversations"] = {
            "sessions": len(conversations),
            "passed": sum(all(row["ok"] for row in group) for group in conversations.values()),
            "by_id": {
                session: {
                    "turns": len(group),
                    "passed": sum(row["ok"] for row in group),
                    "failed_turns": [row["turn_index"] for row in group if not row["ok"]],
                }
                for session, group in conversations.items()
            },
        }
    pauses = [row for row in samples if "pause_ms" in row]
    if pauses:
        summary["by_pause_ms"] = {}
        for pause_ms in sorted({row["pause_ms"] for row in pauses}):
            selected = [row for row in pauses if row["pause_ms"] == pause_ms]
            summary["by_pause_ms"][pause_ms] = {
                "samples": len(selected),
                "vad_endpoint_before_resume": sum(row.get("vad_endpoint_before_resume") is True for row in selected),
                "early_commits": sum(row.get("early_commit") is True for row in selected),
                "early_audio": sum(row.get("early_audio") is True for row in selected),
            }
    noise = [row for row in samples if row["action"] == "ignore" and not row.get("error")]
    if noise:
        exposure = sum(row["noise_exposure_ms"] for row in noise)
        triggers = sum(row["vad_starts"] for row in noise)
        summary["noise_only"] = {
            "samples": len(noise),
            "exposure_ms": exposure,
            "false_vad_starts": triggers,
            "false_vad_starts_per_hour": triggers * 3_600_000 / exposure,
            "false_finals": sum(bool(row["hypothesis"].strip()) for row in noise),
            "false_submissions": sum(bool(row["submitted_text"].strip()) for row in noise),
        }
    for metric in TIMING_METRICS:
        summary[metric] = {}
        for anchor in sorted({row["anchor"] for row in samples}):
            values = [row[metric] for row in samples if row["anchor"] == anchor and row.get(metric) is not None]
            summary[metric][anchor] = {
                "count": len(values),
                "p50": float(np.median(values)) if values else None,
                "p95": float(np.percentile(values, 95)) if values else None,
            }
    return summary


def attach_input_scores(samples, cases, cluster_by="auto"):
    rows = []
    en_refs, en_hyps = [], []
    for sample, case in zip(samples, cases, strict=True):
        if sample["id"] != case["id"]:
            raise ValueError("System result does not match the frozen case order")
        terms = [token for token in mixed_tokens(case["reference"]) if LATIN_WORD.fullmatch(token)]
        trace = sample["trace"][sample.get("intervention_trace_start", 0) :]
        final = [event["payload"]["text"] for event in trace if event["type"] == "asr.final"]
        submitted = [event["text"] for event in trace if event["type"] == "pi.submit"]
        sample["hypothesis"] = " ".join(final)
        sample["submitted_text"] = " ".join(submitted)
        if cluster_by != "auto":
            sample["cluster_id"] = case.get(cluster_by)
        elif case.get("source") == "ascend":
            sample["cluster_id"] = case.get("speaker_id")
        elif "turn_index" in case or case.get("anchor") == "human_reviewed":
            sample["cluster_id"] = case.get("session_id")
        else:
            sample["cluster_id"] = case.get("text_group_id") or case["reference"]
        if "turn_index" in case:
            sample["session_id"] = case["session_id"]
            sample["turn_index"] = case["turn_index"]
        for key in ("condition", "pause_ms", "noise_exposure_ms"):
            if key in case:
                sample[key] = case[key]
        starts = [event["payload"] for event in trace if event["type"] == "vad.start"]
        ends = [event["payload"]["silence_start_pts_ms"] for event in trace if event["type"] == "vad.end"]
        sample["vad_starts"] = len(starts)
        if case["action"] != "ignore":
            offset = sample.get("intervention_pts_offset_ms", 0)
            start_ms, end_ms = offset + case["speech_start_sample"] / 16, offset + case["speech_end_sample"] / 16
            if starts:
                onset = starts[0]["speech_start_pts_ms"] - start_ms
                sample["vad_input_onset_error_ms"] = onset
                sample["estimated_front_loss_ms"] = max(0, onset - starts[0]["preroll_included_ms"])
            if ends:
                sample["vad_input_tail_error_ms"] = ends[-1] - end_ms
                sample["estimated_tail_loss_ms"] = max(0, end_ms - ends[-1])
            if "pause_window_samples" in case:
                _, resume = case["pause_window_samples"]
                sample["vad_endpoint_before_resume"] = any(start_ms <= end < offset + resume / 16 for end in ends)
        first_audio = sample.get("software_first_audio_ms")
        sample["early_audio"] = first_audio is not None and first_audio < 0
        if sample["ok"] and first_audio is not None and first_audio >= 0:
            sample["software_valid_first_audio_ms"] = first_audio
        content_audio = sample.get("software_content_first_audio_ms")
        if sample["ok"] and content_audio is not None and content_audio >= 0:
            sample["software_valid_content_first_audio_ms"] = content_audio
        partials = [
            (event["at_ms"], mixed_tokens(event["payload"]["text"]))
            for event in trace
            if event["type"] == "asr.partial" and event["payload"]["text"].strip()
        ]
        if partials and sample.get("speech_start_ms") is not None:
            sample["first_partial_ms"] = partials[0][0] - sample["speech_start_ms"]
        sample["partial_updates"] = len(partials)
        sample["partial_revisions"] = sum(new[: len(old)] != old for (_, old), (_, new) in pairwise(partials))
        if case["action"] == "ignore":
            continue
        if case.get("language") == "en":
            if case["action"] in ("respond", "interrupt_then_respond"):
                en_refs.append(" ".join(mixed_tokens(case["reference"])))
                en_hyps.append(" ".join(mixed_tokens(sample["hypothesis"])))
            continue
        rows.append(
            dict(
                id=sample["id"],
                category="mixed" if terms else "zh",
                text=case["reference"],
                hypothesis=sample["hypothesis"],
                terms=terms,
            )
        )
    summary = summarize_mixed(mixed_scores(rows))
    if en_refs:
        summary["english_actionable_wer"] = wer(en_refs, en_hyps)
        summary["english_actionable_samples"] = len(en_refs)
    return summary


def gpu_memory_summary(report):
    rows = report["samples"]
    summary = {key: report[key] for key in ("pid", "status", "interval_ms")}
    if "error" in report:
        summary["error"] = report["error"]
    for metric in ("dedicated_mib", "shared_mib"):
        values = [row[metric] for row in rows if row[metric] is not None]
        summary[metric] = {"observations": len(values), "max": max(values, default=None)}
    timing = [row["collection_ms"] for row in rows]
    summary["sampling_cost_p95_ms"] = float(np.percentile(timing, 95)) if timing else None
    if summary["status"] == "sampling":
        summary["status"] = (
            "observed"
            if any(summary[key]["observations"] for key in ("dedicated_mib", "shared_mib"))
            else "no_process_counters"
        )
    return summary


def stability(samples, elapsed_ms, requested_seconds):
    summary = {
        "requested_seconds": requested_seconds,
        "elapsed_seconds": elapsed_ms / 1000,
        "completed": elapsed_ms >= requested_seconds * 1000 and all(not row.get("error") for row in samples),
    }
    for metric in ("peak_allocated_mib", "peak_reserved_mib", "device_used_mib", "process_rss_mib", "max_jitter_ms"):
        values = [row[metric] for row in samples if row.get(metric) is not None]
        summary[metric] = (
            {"observations": len(values), "first": values[0], "last": values[-1], "max": max(values)}
            if values
            else None
        )
    cpu = [row["process_cpu_seconds"] for row in samples if row.get("process_cpu_seconds") is not None]
    summary["observed_backend_cpu_seconds"] = cpu[-1] - cpu[0] if len(cpu) >= 2 else None
    segment = len(samples) // 3
    if segment:
        for name, group in (("first_third", samples[:segment]), ("last_third", samples[-segment:])):
            values = [
                row["software_valid_first_audio_ms"]
                for row in group
                if row.get("software_valid_first_audio_ms") is not None
            ]
            summary[name] = {
                "turns": len(group),
                "passed": sum(row["ok"] for row in group),
                "first_audio_samples": len(values),
                "first_audio_p50_ms": float(np.median(values)) if values else None,
                "first_audio_p95_ms": float(np.percentile(values, 95)) if values else None,
            }
    return summary


def run(
    asr,
    tts,
    technical,
    historic,
    directory,
    limit=None,
    reviewed=None,
    split="regression",
    config=None,
    language="zh",
    soak_seconds=None,
    wddm_gpu_memory=True,
    streamed_tts=False,
    cluster_by="auto",
    *,
    audio_frontend="legacy",
    turn_strategy=None,
    barge_in=None,
    playback_profile=None,
    playback_rules=False,
):
    if playback_rules and (split != "regression" or asr != "sensevoice" or turn_strategy != "hybrid"):
        raise ValueError("Playback rules require a SenseVoice hybrid regression")
    if reviewed is None and split != "regression":
        raise ValueError("Acceptance requires an explicit reviewed manifest")
    if cluster_by not in CLUSTER_BY or split == "acceptance" and cluster_by not in ACCEPTANCE_CLUSTER_BY.values():
        raise ValueError("Acceptance requires speaker or session grouping from the frozen study")
    if streamed_tts and (split != "regression" or soak_seconds is not None):
        raise ValueError("Streamed TTS uses standalone regression only")
    playback_profile = playback_profile or ("speakers" if audio_frontend == "webrtc" else "headphones")
    if split == "acceptance" and (audio_frontend != "legacy" or playback_profile != "headphones"
                                  or turn_strategy is not None or barge_in is not None):
        raise ValueError("Acceptance requires the pipeline frozen by the existing protocol")
    config_path = config.resolve() if config else REPO_ROOT / "configs/default.yaml"
    config_sha256 = sha256(config_path.read_bytes()).hexdigest()
    initial_code_sha256 = code_sha256()
    directory.mkdir(parents=True, exist_ok=False)
    cases = prepare_reviewed(reviewed, directory, split) if reviewed else prepare(technical, historic, directory)
    if streamed_tts:
        cases = [case for case in cases if case["action"] == "respond" and "turn_index" not in case]
        if not cases:
            raise ValueError("Streamed TTS needs standalone respond cases")
    if limit is not None and any("turn_index" in case for case in cases):
        raise ValueError("Run the complete conversation set without --limit")
    cases = cases if limit is None else cases[:limit]
    if any(case.get("language", language) != language for case in cases):
        raise ValueError("Replay language differs from the frozen case language")
    if soak_seconds is not None:
        cases = [case for case in cases if case["action"] == "respond" and "turn_index" not in case]
        if soak_seconds <= 0 or split != "regression" or not cases:
            raise ValueError("Soak requires positive duration and standalone respond cases in regression")
    case_path = (directory / "cases.json").resolve()
    case_path.write_text(json.dumps(cases, ensure_ascii=False, indent=2), encoding="utf-8")
    ready = (directory / "port").resolve()
    output = (directory / "samples.json").resolve()
    config_args = ["--config", str(config_path)] if config else []
    with (directory / "server.log").open("w", encoding="utf-8") as log:
        server = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "evaluation.end_to_end.serve_system_replay",
                "--asr",
                asr,
                "--tts",
                tts,
                "--ready",
                str(ready),
                "--language",
                language,
                "--audio-frontend", audio_frontend,
                *(["--turn-strategy", turn_strategy] if turn_strategy else []),
                *(["--barge-in", barge_in] if barge_in else []),
                *config_args,
                *([] if wddm_gpu_memory else ["--no-wddm-gpu-memory"]),
            ],
            cwd=REPO_ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            base = wait_ready(server, ready)
            cmd = [
                "node",
                "node_modules/vite-node/vite-node.mjs",
                "--config",
                "vitest.config.ts",
                "evaluation/end_to_end/pi_replay.ts",
                base,
                str(case_path),
                str(output),
            ]
            timeout = max(120, 70 * len(cases))
            mode = ""
            if soak_seconds is not None:
                mode = str(soak_seconds)
                timeout = soak_seconds + 240
            if streamed_tts:
                mode = "streamed-tts"
                timeout = 460 * (len(cases) + 1)
            cmd += [mode, playback_profile]
            if playback_rules:
                cmd.append("playback-rules")
            subprocess.run(cmd, cwd=REPO_ROOT, check=True, timeout=timeout)
            with urlopen(f"{base}/benchmark/gpu-memory", timeout=10) as response:
                memory = json.load(response)
            with urlopen(f"{base}/health", timeout=10) as response:
                voice_settings = json.load(response)["voice_settings"]
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait(timeout=10)
    report = json.loads(output.read_text(encoding="utf-8"))
    report["protocol"] = "pi-local-software-streamed-tts-v1" if streamed_tts else REPLAY_PROTOCOL
    report["asr"], report["tts"] = asr, tts
    report["language"] = language
    report["voice_settings"] = {**voice_settings, "playback_profile": playback_profile}
    if sha256(config_path.read_bytes()).hexdigest() != config_sha256:
        raise ValueError("Runtime config changed during replay")
    if code_sha256() != initial_code_sha256:
        raise ValueError("Benchmark or runtime code changed during replay")
    if playback_rules:
        if report.get("playback_rules") is not True or voice_settings.get("shared_tail"):
            raise ValueError("Expected controller-only playback rules")
        report["voice_settings"]["playback_rules"] = True
    report["runtime_config_sha256"] = config_sha256
    report["code_sha256"] = initial_code_sha256
    report["split"] = split
    report["cluster_by"] = cluster_by
    report["commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    report["corpus_sha256"] = sha256(
        json.dumps(
            [{key: value for key, value in row.items() if key not in ("pcm", "context_pcm")} for row in cases],
            ensure_ascii=False,
            sort_keys=True,
        ).encode()
    ).hexdigest()
    scoring_cases = cases
    if soak_seconds is not None:
        report["protocol"] = "pi-local-software-soak-v1"
        scoring_cases = [
            {**cases[index % len(cases)], "id": f"{cases[index % len(cases)]['id']}-soak-{index + 1}"}
            for index in range(len(report["samples"]))
        ]
    input_quality = attach_input_scores(report["samples"], scoring_cases, cluster_by)
    report["summary"] = summarize(report["samples"])
    report["summary"]["input_quality"] = input_quality
    report["wddm_gpu_memory"] = memory
    report["summary"]["wddm_gpu_memory"] = gpu_memory_summary(memory)
    if soak_seconds is not None:
        report["summary"]["stability"] = stability(report["samples"], report["soak_elapsed_ms"], soak_seconds)
    (directory / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asr", choices=REPLAY_ASR_ENGINES, required=True)
    parser.add_argument("--tts", choices=REPLAY_TTS_ENGINES, default="melo")
    parser.add_argument("--technical", type=Path, default=TECHNICAL_CORPUS)
    parser.add_argument("--historic", type=Path, default=Path("data/eval_sets/asr/asr-realtime-corpus"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, help="Alternate production runtime YAML to evaluate")
    parser.add_argument("--language", choices=("zh", "en"), default="zh")
    parser.add_argument("--no-wddm-gpu-memory", action="store_true", help="Disable Windows process GPU memory sampling")
    parser.add_argument(
        "--reviewed", type=Path, help="JSONL with verified audio and human or dataset speech boundaries"
    )
    parser.add_argument("--split", choices=("regression", "acceptance"), default="regression")
    parser.add_argument("--cluster-by", choices=CLUSTER_BY, default="auto")
    parser.add_argument("--limit", type=int, choices=range(1, 16), metavar="1..15")
    parser.add_argument(
        "--soak-seconds", type=int, help="Repeat standalone responses on one Pi connection for this duration"
    )
    parser.add_argument("--streamed-tts", action="store_true", help="Replay paced technical text deltas through Pi")
    parser.add_argument("--playback-rules", action="store_true",
                        help="Regression only: enable existing playback rules in the Pi controller")
    add_pipeline_arguments(parser)
    args = parser.parse_args()
    if args.split == "acceptance" and (args.reviewed is None or args.limit is not None):
        parser.error("Acceptance requires a reviewed manifest and the entire split")
    report = run(
        args.asr,
        args.tts,
        args.technical,
        args.historic,
        args.out,
        args.limit,
        args.reviewed,
        args.split,
        args.config,
        args.language,
        args.soak_seconds,
        not args.no_wddm_gpu_memory,
        args.streamed_tts,
        args.cluster_by,
        audio_frontend=args.audio_frontend,
        turn_strategy=args.turn_strategy,
        barge_in=args.barge_in,
        playback_profile=args.playback_profile,
        playback_rules=args.playback_rules,
    )
    sys.exit(bool(report["summary"]["backend_errors"] or report["warmup"].get("error")))
