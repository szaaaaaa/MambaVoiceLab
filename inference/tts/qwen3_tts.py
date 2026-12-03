"""Streaming Qwen3-TTS 0.6B backend with instant cancel support & offline test synthesizer."""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from collections.abc import AsyncIterator
from typing import Any

import numpy as np

from inference.model_hub import HF_LOAD_LOCK, resolve_local_hf_snapshot, should_load_heavy_models
from inference.tts.base import TTSChunk

logger = logging.getLogger(__name__)


class Qwen3StreamingTTS:
    """
    Streaming TTS backend targeting `Qwen/Qwen3-TTS-12Hz-0.6B-Base` / `CustomVoice`.
    Supports cooperative `asyncio.Event` cancellation between every emitted PCM chunk
    so barge-in immediately frees GPU compute and stops audio emission.
    """

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        *,
        sample_rate: int = 24000,
        chunk_ms: int = 120,
        device: str | None = None,
        load_heavy_model: bool = False,
        defer_heavy_load: bool = False,
    ) -> None:
        self.model_id = os.getenv("VOICE_AGENT_HF_TTS_MODEL") or model_id
        self.sample_rate = sample_rate
        self.chunk_samples = int(sample_rate * chunk_ms / 1000)
        self._device_arg = device
        self._resolved_device: str | None = device
        self.checkpoint_path: str | None = None
        self.force_fast_mode: bool = False
        self._model: Any = None
        self._load_lock = threading.Lock()

        if not defer_heavy_load and should_load_heavy_models(load_heavy_model):
            self._try_load_qwen3(self.model_id)

    @property
    def device(self) -> str:
        if self._resolved_device is None:
            import torch

            self._resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
        return self._resolved_device

    def ensure_loaded(self) -> bool:
        if self._model is not None:
            return True
        with self._load_lock:
            if self._model is not None:
                return True
            self._try_load_qwen3(self.model_id)
            return self._model is not None

    def _try_load_qwen3(self, model_ref: str) -> None:
        resolved_ref, is_local = resolve_local_hf_snapshot(model_ref)
        if is_local:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        try:
            import torch
            from qwen_tts import Qwen3TTSModel  # type: ignore[import-not-found]

            dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
            with HF_LOAD_LOCK:
                try:
                    self._model = Qwen3TTSModel.from_pretrained(
                        resolved_ref,
                        dtype=dtype,
                        device_map=self.device,
                        attn_implementation="sdpa",
                        local_files_only=is_local,
                    )
                except TypeError:
                    self._model = Qwen3TTSModel.from_pretrained(
                        resolved_ref,
                        dtype=dtype,
                        device_map=self.device,
                        local_files_only=is_local,
                    )
        except Exception as exc:
            logger.warning("Failed to load Qwen3-TTS from %s: %s", resolved_ref, exc)
            self._model = None

    def load_checkpoint(self, checkpoint_path: str | None) -> None:
        self.checkpoint_path = checkpoint_path
        if checkpoint_path and self._model is not None and os.path.exists(checkpoint_path):
            import torch

            state = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
            self._model.load_state_dict(state, strict=False)

    async def synthesize_stream(
        self,
        text: str,
        *,
        base_char_start: int = 0,
        speaker_profile: str = "default",
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[TTSChunk]:
        cleaned = text.strip()
        if not cleaned:
            return
        t0 = time.perf_counter()

        if self._model is not None and not self.force_fast_mode:
            wav = await asyncio.to_thread(self._generate_qwen3_wav, cleaned, speaker_profile)
        else:
            # shortcut: harmonic envelope PCM generator when Qwen3-TTS weights are not loaded;
            # real neural synthesis runs automatically once `qwen-tts` & weights are present.
            wav = self._synthesize_harmonic_pcm(cleaned)

        total_samples = wav.size
        total_chars = len(cleaned)
        chunk_idx = 0
        offset = 0

        while offset < total_samples:
            if cancel_event is not None and cancel_event.is_set():
                return
            end = min(total_samples, offset + self.chunk_samples)
            piece = wav[offset:end]
            char_start = base_char_start + int((offset / total_samples) * total_chars)
            char_end = base_char_start + int((end / total_samples) * total_chars)
            duration_ms = (piece.size / self.sample_rate) * 1000.0
            ttfa_ms = (time.perf_counter() - t0) * 1000.0 if chunk_idx == 0 else 0.0

            yield TTSChunk(
                chunk_index=chunk_idx,
                pcm16=piece,
                sample_rate=self.sample_rate,
                char_start=char_start,
                char_end=max(char_start, char_end),
                duration_ms=duration_ms,
                ttfa_ms=ttfa_ms,
            )
            chunk_idx += 1
            offset = end
            # Yield control back to event loop so `generation.cancel` interrupts promptly.
            await asyncio.sleep(0)

    def _generate_qwen3_wav(self, text: str, speaker_profile: str) -> np.ndarray:
        speaker = "Vivian" if speaker_profile == "default" else speaker_profile
        language = os.getenv("VOICE_AGENT_TTS_LANGUAGE", "Chinese")
        # 12.5 Hz codec (~12.5 tokens/sec); cap max_new_tokens so missed EOS never stalls the queue.
        max_new_tokens = max(96, min(400, len(text) * 8 + 48))
        import torch

        with torch.no_grad():
            if hasattr(self._model, "generate_custom_voice"):
                wavs, sr = self._model.generate_custom_voice(
                    text=text,
                    language=language,
                    speaker=speaker,
                    max_new_tokens=max_new_tokens,
                )
            else:
                wavs, sr = self._model.generate(text=text)
        if isinstance(sr, int) and sr > 0:
            self.sample_rate = sr
        arr = np.asarray(wavs[0], dtype=np.float32)
        return np.clip(arr * 32767.0, -32768, 32767).astype("<i2")

    def _synthesize_harmonic_pcm(self, text: str) -> np.ndarray:
        # Approximate realistic speech duration (~65ms per char, bounded 240ms..6s).
        duration_s = min(6.0, max(0.24, len(text) * 0.055))
        n = int(self.sample_rate * duration_s)
        t = np.arange(n, dtype=np.float32) / self.sample_rate
        base_f0 = 190.0 + (sum(ord(c) for c in text) % 45)
        sig = 0.18 * np.sin(2.0 * np.pi * base_f0 * t) + 0.08 * np.sin(4.0 * np.pi * base_f0 * t)
        fade = min(n // 8, int(self.sample_rate * 0.02))
        if fade > 0:
            env = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            sig[:fade] *= env
            sig[-fade:] *= env[::-1]
        return np.clip(sig * 32767.0, -32768, 32767).astype("<i2")
