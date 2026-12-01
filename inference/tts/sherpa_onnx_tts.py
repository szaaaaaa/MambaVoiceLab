"""Pure ONNX local Chinese+English TTS backend via sherpa-onnx (zero PyTorch dependency)."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from pathlib import Path

import numpy as np
import sherpa_onnx

from inference.tts.base import TTSChunk


class SherpaOnnxTTS:
    """Fast offline ONNX TTS engine (e.g. vits-melo-tts-zh_en) with instant cancel support."""

    def __init__(
        self,
        model_dir: str | Path = "models/tts/onnx/vits-melo-tts-zh_en",
        *,
        use_int8: bool = False,
        num_threads: int = 8,
        chunk_ms: int = 120,
        speed: float = 1.0,
    ) -> None:
        self.model_dir = Path(model_dir)
        model_file = self.model_dir / ("model.int8.onnx" if use_int8 else "model.onnx")
        if not model_file.exists():
            model_file = self.model_dir / "model.onnx"
        if not model_file.exists():
            raise FileNotFoundError(f"ONNX TTS model not found under {self.model_dir}")

        rule_fsts = ",".join(
            str(self.model_dir / name)
            for name in ("phone.fst", "date.fst", "number.fst", "new_heteronym.fst")
            if (self.model_dir / name).exists()
        )
        tts_config = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                    model=str(model_file),
                    lexicon=str(self.model_dir / "lexicon.txt"),
                    tokens=str(self.model_dir / "tokens.txt"),
                ),
                provider="cpu",
                num_threads=num_threads,
            ),
            rule_fsts=rule_fsts,
            max_num_sentences=1,
        )
        if not tts_config.validate():
            raise ValueError(f"Invalid sherpa-onnx TTS config for {self.model_dir}")

        self._tts = sherpa_onnx.OfflineTts(tts_config)
        self.sample_rate: int = int(self._tts.sample_rate)
        self.chunk_samples: int = int(self.sample_rate * chunk_ms / 1000)
        self.speed = speed
        self.model_file = model_file

    def generate_pcm16(self, text: str, *, speaker_id: int = 0) -> np.ndarray:
        audio = self._tts.generate(text, sid=speaker_id, speed=self.speed)
        samples = np.asarray(audio.samples, dtype=np.float32)
        return np.clip(samples * 32767.0, -32768, 32767).astype("<i2")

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
        wav = await asyncio.to_thread(self.generate_pcm16, cleaned)

        total_samples = wav.size
        if total_samples == 0:
            return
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
            await asyncio.sleep(0)
