"""Run the production WebSocket with measured headless playback on loopback."""

import argparse
import asyncio
import os
import socket
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import uvicorn

from evaluation.asr.build_qwen3_corpus import sha256
from evaluation.end_to_end import REPLAY_ASR_ENGINES, REPLAY_TTS_ENGINES
from evaluation.end_to_end.windows_gpu_memory import INTERVAL_SECONDS
from evaluation.end_to_end.windows_gpu_memory import collect as collect_gpu_memory
from inference.audio_io import SoftwarePlaybackSpan


async def serve(asr_engine, tts_engine, ready_path, config=None, language="zh", wddm_gpu_memory=True,
                audio_frontend="legacy", turn_strategy=None, barge_in=None):
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        VOICE_AGENT_HEADLESS_AUDIO="1",
        VOICE_AGENT_PRELOAD_HEAVY_MODELS="0",
        VOICE_AGENT_LOAD_HEAVY_MODELS="0",
        VOICE_AGENT_ASR_ENGINE=asr_engine,
        VOICE_AGENT_DEFAULT_TTS_ENGINE=tts_engine,
        VOICE_AGENT_ASR_LANGUAGE=language,
        VOICE_AGENT_SENSEVOICE_LANGUAGE="auto",
    )
    os.environ.pop("VOICE_AGENT_LOAD_MELO_TTS", None)
    from inference.runtime_manager import InferenceRuntimeManager
    from inference.server import app, create_app

    if config is not None:
        app = create_app(InferenceRuntimeManager(config_path=config))

    # The desktop catch-all would shadow later benchmark routes.
    app.router.routes[:] = [route for route in app.router.routes if route.name != "desktop_ui"]
    runtime = app.state.runtime
    daemon = app.state.audio_daemon
    daemon.set_audio_frontend(audio_frontend)
    if turn_strategy is not None:
        runtime.set_turn_strategy(turn_strategy)
    if barge_in is not None:
        runtime.barge_in = barge_in
    runtime.asr.switch_backend(asr_engine, load_weights=True)
    if runtime.asr.asr_engine != asr_engine or runtime.asr.active_backend == "unloaded":
        raise RuntimeError(f"ASR engine not loaded: {asr_engine}")
    if not runtime.vad.backend_name.startswith("silero"):
        raise RuntimeError("Real Silero VAD is required")
    if tts_engine == "melo":
        runtime._try_load_melo_tts()
    if tts_engine == "qwen3" and not runtime.tts.ensure_loaded():
        raise RuntimeError("Qwen3 TTS did not load")
    runtime.set_tts_engine(tts_engine)
    if runtime.tts_engine != tts_engine or (tts_engine == "melo" and runtime.melo_tts is None):
        raise RuntimeError(f"TTS engine not loaded: {tts_engine}")

    # Each non-silent frame carries its measured time and playback generation.
    # shortcut: software endpoint only; use a calibrated device recording for physical stop latency.
    audio_events = []
    audio_lock = threading.Lock()
    stop_playback = threading.Event()
    memory_report = {
        "pid": os.getpid(),
        "status": "disabled" if not wddm_gpu_memory else "unavailable" if sys.platform != "win32" else "starting",
        "interval_ms": INTERVAL_SECONDS * 1000,
        "samples": [],
    }
    try:
        import psutil

        process = psutil.Process()
    except ImportError:
        process = None

    @app.get("/benchmark/clock")
    async def clock():
        return {"ms": time.perf_counter_ns() / 1e6}

    @app.get("/benchmark/gpu-memory")
    async def gpu_memory():
        return {**memory_report, "samples": memory_report["samples"][:]}

    @app.get("/benchmark/audio-ready")
    async def audio_ready(generation: str | None = None, sentence: int | None = None):
        deadline = time.perf_counter() + (25 if sentence is not None else 4)
        while time.perf_counter() < deadline:
            with audio_lock:
                if any(
                    (generation is None or frame["generation_id"] == generation)
                    and (sentence is None or frame["sentence_index"] == sentence)
                    for frame in audio_events
                ):
                    return {"ready": True}
            await asyncio.sleep(0.02)
        return {"ready": False}

    @app.post("/benchmark/observations")
    async def observations(reset_peak: bool = False):
        checkpoint = runtime.turn_adapter.checkpoint_path
        if checkpoint and runtime.turn_adapter.backend_name == "onnx":
            checkpoint = Path(checkpoint).with_suffix(".onnx")
        active_models = runtime.models_info()
        with audio_lock:
            audio = audio_events[:]
            audio_events.clear()
        free, total = torch.cuda.mem_get_info() if torch.cuda.is_initialized() else (0, 0)
        obs = {
            "audio": audio,
            "models": active_models,
            "turn_checkpoint_sha256": sha256(Path(checkpoint)) if checkpoint else None,
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else None,
            "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20 if torch.cuda.is_available() else None,
            "device_used_mib": (total - free) / 2**20 if total else None,
            "process_rss_mib": process.memory_info().rss / 2**20 if process is not None else None,
            "process_cpu_seconds": time.process_time(),
        }
        if reset_peak and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        return obs

    def playback():
        # Device playback advances independently of the WebSocket and synchronous TTS work.
        next_frame = time.perf_counter() + 0.02
        while not stop_playback.wait(max(0, next_frame - time.perf_counter())):
            rate = daemon._out_sample_rate
            spans: list[SoftwarePlaybackSpan] = []
            pcm = daemon.drain_software_output(rate // 50, spans=spans)
            now = time.perf_counter()
            next_frame = max(next_frame + 0.02, now)
            frames = []
            for span in spans:
                audible = np.flatnonzero(np.abs(pcm[span.start : span.stop]) > 0.005)
                if audible.size:
                    frames.append(
                        {
                            "first_ms": now * 1000 + (span.start + audible[0]) * 1000 / rate,
                            "last_ms": now * 1000 + (span.start + audible[-1]) * 1000 / rate,
                            "generation_id": span.generation_id,
                            "sentence_index": span.sentence_index,
                        }
                    )
            if frames:
                with audio_lock:
                    audio_events.extend(frames)

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
        port = listener.getsockname()[1]
        worker = threading.Thread(target=playback, daemon=True, name="benchmark-playback")
        worker.start()
        memory_worker = None
        if memory_report["status"] == "starting":
            memory_worker = threading.Thread(
                target=collect_gpu_memory, args=(stop_playback, memory_report), daemon=True, name="benchmark-gpu-memory"
            )
            memory_worker.start()
        ready_path.write_text(str(port), encoding="ascii")
        try:
            await server.serve(sockets=[listener])
        finally:
            stop_playback.set()
            worker.join(timeout=1)
            if memory_worker is not None:
                memory_worker.join(timeout=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asr", choices=REPLAY_ASR_ENGINES, required=True)
    parser.add_argument("--tts", choices=REPLAY_TTS_ENGINES, required=True)
    parser.add_argument("--ready", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--language", choices=("zh", "en"), default="zh")
    parser.add_argument("--no-wddm-gpu-memory", action="store_true")
    parser.add_argument("--audio-frontend", choices=("legacy", "webrtc"), default="legacy")
    parser.add_argument("--turn-strategy")
    parser.add_argument("--barge-in", choices=("partial", "final"))
    args = parser.parse_args()
    asyncio.run(serve(args.asr, args.tts, args.ready, args.config, args.language, not args.no_wddm_gpu_memory,
                      args.audio_frontend, args.turn_strategy, args.barge_in))
