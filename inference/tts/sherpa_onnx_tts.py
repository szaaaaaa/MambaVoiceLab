"""Pure ONNX local Chinese+English TTS backend via sherpa-onnx (zero PyTorch dependency)."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator
from pathlib import Path

import numpy as np
import sherpa_onnx

from inference.tts.base import TTSChunk, chunk_pcm16
from inference.tts.melo_cuda import MeloCudaWorker


class SherpaOnnxTTS:
    """Fast offline ONNX TTS engine (e.g. vits-melo-tts-zh_en) with instant cancel support."""

    def __init__(
        self,
        model_dir: str | Path = "models/tts/onnx/vits-melo-tts-zh_en",
        *,
        use_int8: bool = False,
        num_threads: int = 8,
        provider: str = "cpu",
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
                provider=provider,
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
        self.provider = provider
        self.worker: MeloCudaWorker | None = None
        self.model_file = model_file

    def enable_cuda(self) -> None:
        try:
            self.worker = MeloCudaWorker(self.model_dir, self.sample_rate)
            self.provider = "cuda"
        except Exception as exc:
            logging.getLogger(__name__).warning("Melo CUDA initialization failed, using CPU: %r", exc)

    def close(self) -> None:
        if self.worker:
            self.worker.close()
            self.worker = None
            self.provider = "cpu"

    def generate_pcm16(self, text: str, *, speaker_id: int = 0) -> np.ndarray:
        if self.worker:
            try:
                return self.worker.generate(text, speaker_id)
            except Exception as exc:
                logging.getLogger(__name__).warning("Melo CUDA failed, retrying on CPU: %r", exc)
                self.close()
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

        async for chunk in chunk_pcm16(
            wav, self.sample_rate, self.chunk_samples, len(cleaned), base_char_start, t0, cancel_event,
        ):
            yield chunk
