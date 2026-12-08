"""Replay cached speech through the local WS path and synthesize one fixed reply (no LLM or soundcard)."""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from math import gcd
from pathlib import Path
from threading import Timer
from typing import Any

import numpy as np
import torch
from scipy.signal import resample_poly
from starlette.testclient import TestClient

from evaluation.asr.replay_realtime import load_audio, normalize
from evaluation.tts.metrics import evaluate_tts_samples
from inference.audio_io import LocalAudioDaemon
from inference.protocol import StreamKind, encode_audio_frame, make_event
from inference.runtime_manager import InferenceRuntimeManager

REPLY = "我来看看报错。"


def one_trial(runtime: InferenceRuntimeManager, audio: np.ndarray, engine: str | None) -> dict[str, Any]:
    from inference.server import create_app

    torch.manual_seed(0)
    runtime.vad.reset()
    daemon = LocalAudioDaemon(headless=True)
    counts: dict[str, int] = defaultdict(int)
    with (
        TestClient(create_app(runtime, audio_daemon=daemon)).websocket_connect("/ws/v1/voice") as ws,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        def send(event: str, payload: dict[str, Any]) -> None:
            ws.send_text(make_event(event, "reply", payload, turn_id="turn", generation_id="reply").model_dump_json())

        init: dict[str, Any] = {"sample_rate": 16000, "audio_mode": "local_device", "playback_profile": "headphones"}
        if engine is not None:
            init["tts_engine"] = engine
        send("session.init", init)
        ws.receive_json()
        pcm = np.pad((audio * 32767).astype(np.int16), (4800, 22400))
        stop_at_sample = audio.size + 4800
        start = time.perf_counter()

        def feed() -> None:
            for pos in range(0, pcm.size, 320):
                pts = (pos + 320) / 16000
                time.sleep(max(0, start + pts - time.perf_counter()))
                ws.send_bytes(encode_audio_frame(
                    stream_kind=StreamKind.MIC_INPUT, seq=pos // 320, pts_ms=pts * 1000,
                    sample_rate=16000, generation_tag=0, pcm16=pcm[pos:pos + 320],
                ))

        sender = pool.submit(feed)
        deadline = Timer(75, send, args=("model.switch", {"target": "deadline"}))
        deadline.start()
        requested = False
        heard_ms = None
        ttfa_ms = None
        tts_started = 0.0
        tts_rtf = None
        chunks = []
        spoken_ms = 0.0
        sr = runtime.active_tts.sample_rate
        try:
            while True:
                event = ws.receive_json()
                data = event["payload"]
                counts[event["type"]] += 1
                if event["type"] == "asr.final" and data["text"] and not requested:
                    requested = True
                    tts_started = time.perf_counter()
                    send("tts.synthesize", {"text": REPLY, "char_end": len(REPLY), "generation_tag": 1})
                elif event["type"] == "tts.chunk":
                    if ttfa_ms is None:
                        ttfa_ms = data["ttfa_ms"]
                    chunk_ms = data["duration_ms"]
                    out = daemon.drain_software_output(round(chunk_ms * daemon._out_sample_rate / 1000))
                    chunks.append(out)
                    nonzero = np.flatnonzero(np.abs(out) > 0.005)
                    if heard_ms is None and nonzero.size:
                        # The first chunk is measured at arrival; only its leading quiet samples are added.
                        heard_ms = (time.perf_counter() - start - stop_at_sample / 16000) * 1000
                        heard_ms += spoken_ms + int(nonzero[0]) * 1000 / daemon._out_sample_rate
                    spoken_ms += chunk_ms
                    if data["char_end"] == len(REPLY):
                        tts_rtf = (time.perf_counter() - tts_started) / (spoken_ms / 1000)
                        sr = daemon._out_sample_rate
                        break
                elif event["type"] == "error":
                    raise RuntimeError(event)
            sender.result()
        finally:
            deadline.cancel()
            deadline.join()
    common = gcd(sr, 16000)
    pcm16 = np.clip(resample_poly(np.concatenate(chunks), 16000 // common, sr // common) * 32767, -32768, 32767).astype(np.int16)
    runtime.asr.process_chunk("tts_eval", pcm16, is_speech=True, extract_features=False)
    try:
        transcript = runtime.asr.finalize_utterance("tts_eval").partial_text
    finally:
        runtime.asr.reset_state("tts_eval")
    return {"engine": runtime.tts_engine, "ttfa_ms": ttfa_ms, "e2e_ms": heard_ms, "tts_rtf": tts_rtf,
            "tts_transcript": transcript, "events": dict(counts)}


def run(engine: str | None) -> dict[str, Any]:
    os.environ["VOICE_AGENT_LOAD_HEAVY_MODELS"] = "0"
    os.environ.pop("VOICE_AGENT_DEFAULT_TTS_ENGINE", None)
    os.environ["VOICE_AGENT_LOAD_MELO_TTS"] = "1"
    os.environ.setdefault("VOICE_AGENT_MELO_TTS_DIR", str(Path("models/tts/onnx/vits-melo-tts-zh_en").resolve()))
    runtime = InferenceRuntimeManager()
    runtime.asr._load_hf_whisper(runtime.asr.model_id)
    if not runtime.asr.active_backend.startswith("transformers:") or runtime.melo_tts is None:
        raise RuntimeError("Requires cached Whisper and Melo models")
    if not runtime.tts.ensure_loaded() or not runtime.vad.backend_name.startswith("silero"):
        raise RuntimeError("Requires local real Qwen3 and Silero models")
    audio = load_audio(Path("data/eval_sets/asr/asr-realtime-corpus"))
    torch.cuda.empty_cache()
    one_trial(runtime, audio["homophone"], engine)
    torch.cuda.reset_peak_memory_stats()
    trials = [one_trial(runtime, audio[name], engine) for name in ("homophone", "mixed", "long_idle")]
    latencies = [row["e2e_ms"] for row in trials]
    if any(latency is None for latency in latencies):
        raise RuntimeError("No audible PCM returned")
    return {
        "tts": asdict(evaluate_tts_samples(
            [normalize(REPLY)] * len(trials), [normalize(row["tts_transcript"]) for row in trials],
            ttfa_ms_list=[row["ttfa_ms"] for row in trials], rtf_list=[row["tts_rtf"] for row in trials],
        )),
        "e2e_p50_ms": float(np.percentile(latencies, 50)), "e2e_p95_ms": float(np.percentile(latencies, 95)),
        "peak_vram_mib": torch.cuda.max_memory_allocated() / 2**20, "trials": trials,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("melo", "qwen3"), help="omit to honor the backend default")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(run(args.engine), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
