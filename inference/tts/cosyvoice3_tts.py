"""Local Fun-CosyVoice3-0.5B with the reference voice provided by upstream."""

from __future__ import annotations

import asyncio
import os
import sys
import threading
import time
from collections.abc import AsyncIterator
from contextlib import nullcontext
from importlib.util import find_spec
from typing import Any

import numpy as np

from inference.model_hub import HF_LOAD_LOCK, MODELS_ROOT
from inference.tts.base import TTSChunk, chunk_pcm16

MODEL_ID = "FunAudioLLM/Fun-CosyVoice3-0.5B-2512"
MODEL_DIR = MODELS_ROOT / "tts" / MODEL_ID.split("/")[1]
RUNTIME_DIR = MODELS_ROOT / "tts" / "CosyVoice-runtime"
MATCHA_DIR = RUNTIME_DIR / "third_party" / "Matcha-TTS"
PROMPT_WAV = RUNTIME_DIR / "asset" / "zero_shot_prompt.wav"
PROMPT_TEXT = "You are a helpful assistant.<|endofprompt|>希望你以后能够做的比我还好呦。"


def _extend_qwen_cache_mask(_module: Any, _args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
    cache = kwargs.get("past_key_values")
    mask = kwargs.get("attention_mask")
    if cache is None or mask is None:
        return
    cached_tokens = cache.get_seq_length() if hasattr(cache, "get_seq_length") else cache[0][0].shape[-2]
    missing = cached_tokens + kwargs["inputs_embeds"].shape[1] - mask.shape[-1]
    if missing > 0:
        from torch.nn.functional import pad

        # CosyVoice supplies only the new token's mask; Transformers otherwise pads cached positions with zeros.
        kwargs["attention_mask"] = pad(mask, (missing, 0), value=True)


def cosyvoice3_available() -> bool:
    return all(path.is_file() for path in (
        RUNTIME_DIR / "cosyvoice" / "cli" / "cosyvoice.py",
        MATCHA_DIR / "matcha" / "models" / "components" / "decoder.py",
        PROMPT_WAV,
        *(MODEL_DIR / name for name in (
            "cosyvoice3.yaml", "llm.pt", "flow.pt", "hift.pt", "campplus.onnx", "speech_tokenizer_v3.onnx",
            "CosyVoice-BlankEN/config.json", "CosyVoice-BlankEN/model.safetensors", "CosyVoice-BlankEN/tokenizer_config.json",
        )),
    )) and all(find_spec(name) is not None for name in (
        "hyperpyyaml", "modelscope", "whisper", "x_transformers", "pyworld", "matplotlib", "wget",
    ))


class CosyVoice3TTS:
    model_id = MODEL_ID
    checkpoint_path = None

    def __init__(self) -> None:
        if not cosyvoice3_available():
            raise FileNotFoundError("CosyVoice 3 权重或推理依赖不完整，请检查 models/tts")
        for path in (RUNTIME_DIR, MATCHA_DIR):
            if str(path) not in sys.path:
                sys.path.append(str(path))

        import torch
        from cosyvoice.cli.cosyvoice import CosyVoice3

        with HF_LOAD_LOCK:
            self._model = CosyVoice3(str(MODEL_DIR), fp16=torch.cuda.is_available())
        self._model.model.llm.llm.model.register_forward_pre_hook(_extend_qwen_cache_mask, with_kwargs=True)
        self.sample_rate = int(self._model.sample_rate)
        self.device = str(self._model.model.device)
        self._synthesis_lock = threading.Lock()
        # Reuse the one bundled reference instead of re-encoding it for each sentence.
        with self._ffmpeg_libraries():
            self._model.add_zero_shot_spk(PROMPT_TEXT, str(PROMPT_WAV), "default")

    @staticmethod
    def _ffmpeg_libraries():
        if os.name == "nt":
            for dll in (MODELS_ROOT / "tts" / "CosyVoice-ffmpeg").glob("*/bin/avcodec-62.dll"):
                return os.add_dll_directory(str(dll.parent))
        return nullcontext()

    def _generate(self, text: str) -> np.ndarray:
        with self._synthesis_lock:
            # shortcut: synthesize each queued sentence before emitting PCM until native streaming supports safe cancellation.
            samples = [
                item["tts_speech"].squeeze(0).numpy()
                for item in self._model.inference_zero_shot(text, "", "", zero_shot_spk_id="default")
            ]
        if not samples:
            raise RuntimeError("CosyVoice 3 未生成语音")
        return np.clip(np.concatenate(samples) * 32767.0, -32768, 32767).astype("<i2")

    async def synthesize_stream(
        self,
        text: str,
        *,
        base_char_start: int = 0,
        speaker_profile: str = "default",
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[TTSChunk]:
        cleaned = text.strip()
        if not cleaned or (cancel_event is not None and cancel_event.is_set()):
            return
        started = time.perf_counter()
        pcm = await asyncio.to_thread(self._generate, cleaned)
        async for chunk in chunk_pcm16(
            pcm, self.sample_rate, self.sample_rate * 120 // 1000, len(cleaned),
            base_char_start, started, cancel_event,
        ):
            yield chunk
