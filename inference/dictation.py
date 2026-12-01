"""Standalone Record Voice (dictation) controller decoupled from TurnGRU and TTS."""

from __future__ import annotations

import threading
import time
from typing import Any

import numpy as np

from inference.audio_io import LocalAudioDaemon
from inference.runtime_manager import InferenceRuntimeManager, wav_bytes_to_pcm16_16k


class DictationController:
    """Toggle-style speech-to-text capture: start -> buffer 16kHz PCM -> stop -> transcribe."""

    def __init__(self, runtime: InferenceRuntimeManager, daemon: LocalAudioDaemon) -> None:
        self._runtime = runtime
        self._daemon = daemon
        self._lock = threading.Lock()
        self._active = False
        self._chunks: list[np.ndarray] = []
        self._total_samples = 0
        self._max_samples = 16000 * 60  # Cap single dictation clip to 60 seconds.

    @property
    def active(self) -> bool:
        with self._lock:
            return self._active

    def start(self, *, input_device: int | str | None = None) -> dict[str, Any]:
        with self._lock:
            self._chunks.clear()
            self._total_samples = 0
            self._active = True

        def _on_frame(pcm16: np.ndarray, _pts_ms: float, _rms_db: float) -> None:
            with self._lock:
                if not self._active:
                    return
                if self._total_samples < self._max_samples:
                    self._chunks.append(pcm16.copy())
                    self._total_samples += int(pcm16.size)

        ok = self._daemon.start_capture(_on_frame, input_device=input_device)
        if not ok:
            with self._lock:
                self._active = False
            raise RuntimeError("Unable to open host microphone for dictation")
        return {"recording": True}

    def cancel(self) -> dict[str, Any]:
        with self._lock:
            was_active = self._active
            self._active = False
            self._chunks.clear()
            self._total_samples = 0
        if was_active:
            self._daemon.stop_capture()
        return {"recording": False, "cancelled": was_active}

    def stop(self) -> np.ndarray:
        with self._lock:
            was_active = self._active
            self._active = False
        if was_active:
            self._daemon.stop_capture()
        with self._lock:
            chunks = list(self._chunks)
            self._chunks.clear()
            self._total_samples = 0

        return np.concatenate(chunks) if chunks else np.empty(0, dtype=np.int16)

    def transcribe_raw(self, raw_audio: bytes) -> dict[str, Any]:
        pcm_16k = wav_bytes_to_pcm16_16k(raw_audio)
        return self.transcribe_pcm16(pcm_16k)

    def transcribe_pcm16(self, pcm_16k: np.ndarray) -> dict[str, Any]:
        if pcm_16k.size == 0:
            return {
                "text": "",
                "duration_ms": 0.0,
                "compute_ms": 0.0,
                "model_id": self._runtime.active_ids.get("asr", "asr-base-default"),
            }
        duration_ms = round((pcm_16k.size / 16000.0) * 1000.0, 1)
        sess_id = f"__dictation_{time.time_ns()}"
        t0 = time.perf_counter()
        try:
            self._runtime.asr.process_chunk(
                sess_id, pcm_16k, is_speech=True, extract_features=False
            )
            out = self._runtime.asr.finalize_utterance(sess_id)
        finally:
            self._runtime.asr.reset_state(sess_id)
        compute_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "text": out.partial_text.strip(),
            "duration_ms": duration_ms,
            "compute_ms": compute_ms,
            "model_id": self._runtime.active_ids.get("asr", "asr-base-default"),
        }
