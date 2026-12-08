"""Replay labeled synthetic speech through the live WS path and local capture gate."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from dataclasses import asdict
from math import gcd
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import torch
from scipy.signal import resample_poly
from starlette.testclient import TestClient

from evaluation.asr.metrics import evaluate_asr_predictions
from evaluation.turn_taking.metrics import evaluate_turn_taking
from inference.audio_io import LocalAudioDaemon
from inference.protocol import StreamKind, encode_audio_frame, make_event
from inference.runtime_manager import InferenceRuntimeManager

CASES = {
    "long_idle": ("给我重点讲讲encoder的模块", 20, False),
    "mixed": ("解释一下transformer和encoder的区别", 0.2, False),
    "homophone": ("请用繁体字写这段话", 0.2, False),
    "weak_interrupt": ("停下", 0.2, True),
    "weak_continue": ("继续说", 0.2, True),
    "weak_backchannel": ("嗯", 0.2, True),
    "pause": ("请用繁体字写这段话", 0.2, False),
}


def load_audio(directory: Path) -> dict[str, np.ndarray]:
    from inference.tts.sherpa_onnx_tts import SherpaOnnxTTS

    directory.mkdir(parents=True, exist_ok=True)
    melo = None
    audio = {}
    for name, (text, _, weak) in CASES.items():
        path = directory / f"{name}.npy"
        if not path.exists():
            if melo is None:
                melo = SherpaOnnxTTS(Path("models/tts/onnx/vits-melo-tts-zh_en"))
            pcm = melo.generate_pcm16(text.replace("encoder", " encoder ").replace("transformer", " transformer "))
            common = gcd(16000, melo.sample_rate)
            pcm = resample_poly(pcm.astype(np.float32), 16000 // common, melo.sample_rate // common)
            np.save(path, pcm)
        pcm = np.load(path)
        if name == "long_idle":
            # Keep the full phrase while making the replay exactly 2 seconds long.
            common = gcd(32000, pcm.size)
            pcm = resample_poly(pcm, 32000 // common, pcm.size // common)
        if name == "pause":
            mid = len(pcm) // 2
            pcm = np.concatenate((pcm[:mid], np.zeros(3200, dtype=np.float32), pcm[mid:]))
        audio[name] = pcm * (0.07 if weak else 0.55) / max(1.0, float(np.max(np.abs(pcm))))
    return audio


def normalize(text: str) -> str:
    return re.sub(r"[\W_]", "", text.lower())


def technical_recall(refs: list[str], hyps: list[str]) -> float:
    matches = [bool(re.search(rf"(?<![a-z]){term}(?![a-z])", hyp.lower()))
               for ref, hyp in zip(refs, hyps, strict=True)
               for term in ("encoder", "transformer") if term in ref.lower()]
    return sum(matches) / len(matches)


def replay_case(runtime: InferenceRuntimeManager, name: str, pcm: np.ndarray, *, pace: bool = False) -> dict[str, Any]:
    from inference.server import create_app

    reference, idle, playing = CASES[name]
    runtime.vad.reset()
    recorder: list[dict[str, Any]] = []
    decodes: list[dict[str, Any]] = []
    t_ends: list[int] = []
    t_frame = 0
    previous_samples = 0
    finalizing = False
    gains = []
    original = runtime.asr._run_asr_step
    original_final = runtime.asr.finalize_utterance
    original_vad = runtime.vad.score_frame

    def decode(state: Any, **kwargs: Any) -> str:
        nonlocal previous_samples
        samples = state.accumulated_samples
        start = time.perf_counter()
        text = original(state, **kwargs)
        decodes.append({
            "input_ms": samples / 16,
            "repeated_input_ms": min(samples, previous_samples) / 16,
            "elapsed_ms": round((time.perf_counter() - start) * 1000, 3),
            "final": finalizing,
        })
        previous_samples = samples
        return text

    def score(pcm_16k: np.ndarray) -> float:
        nonlocal t_frame
        t_frame += 20
        return original_vad(pcm_16k)

    def finalize(session_id: str) -> Any:
        nonlocal previous_samples, finalizing
        t_ends.append(t_frame)
        finalizing = True
        try:
            return original_final(session_id)
        finally:
            finalizing = False
            previous_samples = 0

    daemon = LocalAudioDaemon(headless=True)
    app = create_app(runtime, audio_daemon=daemon)
    with (
        patch.object(runtime.asr, "_run_asr_step", decode),
        patch.object(runtime.asr, "finalize_utterance", finalize),
        patch.object(runtime.vad, "score_frame", score),
        TestClient(app).websocket_connect("/ws/v1/voice") as ws,
    ):
        ws.send_text(make_event("session.init", name, {
            "sample_rate": 16000, "audio_mode": "local_device", "playback_profile": "headphones",
        }).model_dump_json())
        ws.receive_json()  # First cursor is emitted after the local controller is installed.
        if playing:
            daemon.enqueue_tts_pcm24k(
                np.full(240000, 16000, dtype=np.int16),
                turn_id="assistant", generation_id="assistant", generation_tag=1, char_start=0, char_end=20,
            )
            daemon.drain_software_output(480)
        samples = np.concatenate((np.zeros(round(idle * 16000), dtype=np.float32), pcm, np.zeros(20800, dtype=np.float32)))
        clock_start = time.perf_counter()
        wall_start_ms = time.time_ns() / 1e6
        for offset in range(0, samples.size, 320):
            block = samples[offset:offset + 320]
            pts_ms = (offset + 320) / 16
            if pace:
                time.sleep(max(0, clock_start + pts_ms / 1000 - time.perf_counter()))
            processed = daemon._apply_aec_attenuation(block)
            if np.any(block):
                gains.append(float(np.linalg.norm(processed) / np.linalg.norm(block)))
            ws.send_bytes(encode_audio_frame(
                stream_kind=StreamKind.MIC_INPUT, seq=offset // 320, pts_ms=pts_ms,
                sample_rate=16000, generation_tag=0, pcm16=(processed * 32767).astype(np.int16),
            ))
        ws.send_text(make_event("model.switch", name, {"target": "sentinel"}).model_dump_json())
        while True:
            ev = ws.receive_json()
            if ev["type"] == "error":
                if ev["payload"]["code"] != "MODEL_SWITCH_ERROR":
                    raise RuntimeError(ev)
                break
            recorder.append(ev)

    def events(kind: str) -> list[dict[str, Any]]:
        return [ev["payload"] for ev in recorder if ev["type"] == kind]

    starts, ends, partials, finals = (events(kind) for kind in ("vad.start", "vad.end", "asr.partial", "asr.final"))
    first_partial = next((ev for ev in recorder if ev["type"] == "asr.partial"), None)
    last_final = next((ev for ev in reversed(recorder) if ev["type"] == "asr.final"), None)
    return {
        "reference": reference, "hypothesis": " ".join(f["text"] for f in finals if f["text"]),
        "duration_s": pcm.size / 16000, "decode_ms": round(sum(row["elapsed_ms"] for row in decodes), 2),
        "first_decode_input_ms": decodes[0]["input_ms"] if decodes else 0,
        "final_decode_input_ms": decodes[-1]["input_ms"] if decodes and finals else 0,
        "decode_calls": len(decodes), "partial_events": len(partials), "decodes": decodes,
        "first_partial_ms_from_clip_start": round(first_partial["timestamp_ms"] - wall_start_ms - idle * 1000, 2)
        if pace and first_partial else None,
        "final_ms_from_clip_end": round(last_final["timestamp_ms"] - wall_start_ms - idle * 1000 - pcm.size / 16, 2)
        if pace and last_final else None,
        "preroll_ms": [s["preroll_included_ms"] for s in starts],
        "detected_turns": len(ends), "speech_duration_ms": [e["speech_duration_ms"] for e in ends],
        "vad_end_ms_after_last_vad_speech": t_ends[-1] - ends[-1]["silence_start_pts_ms"] if ends else None,
        "mid_pause_cutoff": any(t < idle * 1000 + pcm.size / 16 - 100 for t in t_ends),
        "mean_capture_gain": round(float(np.mean(gains)), 4) if gains else 0,
    }


def run(directory: Path, *, asr_engine: str | None = None, pace: bool = False) -> dict[str, Any]:
    # Only ASR is under test; don't load unrelated TTS weights into the service.
    os.environ["VOICE_AGENT_LOAD_HEAVY_MODELS"] = "0"
    os.environ["VOICE_AGENT_PRELOAD_HEAVY_MODELS"] = "0"
    os.environ["VOICE_AGENT_ASR_LANGUAGE"] = "zh"
    audio = load_audio(directory)
    runtime = InferenceRuntimeManager()
    engine = asr_engine or runtime.asr.asr_engine
    runtime.asr.switch_backend(engine, load_weights=True)
    if runtime.asr.active_backend == "unloaded":
        raise RuntimeError(f"ASR engine '{engine}' failed to load")
    if not runtime.vad.backend_name.startswith("silero"):
        raise RuntimeError("Real Silero VAD is required")
    runtime.set_turn_strategy("hybrid")
    runtime.asr.process_chunk("warmup", (audio["mixed"] * 32767).astype(np.int16), is_speech=True)
    runtime.asr.finalize_utterance("warmup")
    runtime.asr.reset_state("warmup")
    cuda = runtime.asr.device == "cuda"
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    resident_mib = torch.cuda.memory_allocated() / 2**20 if cuda else None
    rows = {name: replay_case(runtime, name, audio[name], pace=pace) for name in CASES}
    refs = [r["reference"] for r in rows.values()]
    hyps = [r["hypothesis"] for r in rows.values()]
    commands = ("weak_interrupt", "weak_continue")
    asr = evaluate_asr_predictions(
        [normalize(s) for s in refs], [normalize(s) for s in hyps],
        command_flags=[name in commands for name in CASES],
        audio_durations_s=[r["duration_s"] for r in rows.values()],
        compute_times_s=[r["decode_ms"] / 1000 for r in rows.values()],
    )
    turn = evaluate_turn_taking(
        [True] * len(rows) + [False],
        [r["detected_turns"] > 0 for r in rows.values()] + [rows["pause"]["mid_pause_cutoff"]],
        is_mid_pause=[False] * len(rows) + [True],
        decision_latencies_ms=[r["vad_end_ms_after_last_vad_speech"] for r in rows.values()
                               if r["vad_end_ms_after_last_vad_speech"] is not None],
    )
    return {
        "engine": runtime.asr.asr_engine,
        "backend": runtime.asr.active_backend, "vad": runtime.vad.backend_name, "device": runtime.asr.device,
        "paced": pace, "torch_resident_mib": resident_mib,
        "torch_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20 if cuda else None,
        "rows": rows, "asr": asdict(asr), "turn": asdict(turn), "technical_term_recall": technical_recall(refs, hyps),
        "weak_bargein_transcript_recall": asr.command_accuracy,
        "weak_backchannel_detected": rows["weak_backchannel"]["detected_turns"] > 0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("data/eval_sets/asr/asr-realtime-corpus"))
    parser.add_argument("--asr-engine", default=None, help="whisper_base | whisper_turbo | qwen3_asr | sensevoice")
    parser.add_argument("--pace", action="store_true", help="Send PCM on the 20 ms capture clock")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result = run(args.corpus, asr_engine=args.asr_engine, pace=args.pace)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(args.out)
