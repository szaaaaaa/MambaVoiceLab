"""Streaming multi-backend ASR (Whisper / Qwen3-ASR / SenseVoice ONNX) + Silero VAD wrapper."""

from __future__ import annotations

import gc
import importlib.util
import logging
import os
import re
import sys
import threading
import time
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import torch

from inference.asr.base import ASRStepOutput, FeatureSource
from inference.asr import qwen_gguf
from inference.model_hub import (
    HF_LOAD_LOCK,
    MODELS_ROOT,
    configure_local_model_caches,
    default_hf_home,
    resolve_local_hf_snapshot,
    should_load_heavy_models,
)

logger = logging.getLogger(__name__)

DEFAULT_WHISPER_MODEL = "openai/whisper-base"
WHISPER_LARGE_V3_TURBO_MODEL = "openai/whisper-large-v3-turbo"
QWEN3_ASR_0_6B_MODEL = "Qwen/Qwen3-ASR-0.6B"
QWEN3_ASR_REPEAT_INTERVAL_MS = 640
SENSEVOICE_ONNX_DIR_NAME = "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
X_ASR_MODEL = "sherpa-onnx-x-asr-160ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05"
X_ASR_FILES = ("tokens.txt", "encoder.int8.onnx", "decoder.onnx", "joiner.int8.onnx")
VALID_ASR_ENGINES = ("whisper_base", "whisper_turbo", "qwen3_asr", "sensevoice", "x_asr", "qwen3_gguf")
DEFAULT_ZH_SIMPLIFIED_PROMPT = "以下是普通话的简体中文句子。"
_HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")

ASR_ENGINE_DEFAULT_MODELS: dict[str, str] = {
    "whisper_base": DEFAULT_WHISPER_MODEL,
    "whisper_turbo": WHISPER_LARGE_V3_TURBO_MODEL,
    "qwen3_asr": QWEN3_ASR_0_6B_MODEL,
    "qwen3_gguf": qwen_gguf.MODEL.stem,
    "sensevoice": "sensevoice-small-onnx",
    "x_asr": X_ASR_MODEL,
}


def resolve_sensevoice_dir() -> Path | None:
    """Finds the local Sherpa-ONNX SenseVoice-Small directory when present on disk."""
    env_dir = os.getenv("VOICE_AGENT_SENSEVOICE_DIR")
    candidates: list[Path] = []
    if env_dir:
        candidates.append(Path(env_dir))
    onnx_root = MODELS_ROOT / "asr" / "onnx"
    candidates.append(onnx_root / SENSEVOICE_ONNX_DIR_NAME)
    if onnx_root.is_dir():
        for child in sorted(onnx_root.iterdir()):
            if child.is_dir() and "sense" in child.name.lower() and child not in candidates:
                candidates.append(child)
    for cand in candidates:
        if (cand / "tokens.txt").is_file() and (
            (cand / "model.onnx").is_file() or (cand / "model.int8.onnx").is_file()
        ):
            return cand
    return None


def is_hf_model_cached(repo_id: str) -> bool:
    _, is_local = resolve_local_hf_snapshot(repo_id)
    return is_local


def resolve_x_asr_dir() -> Path | None:
    path = MODELS_ROOT / "asr" / X_ASR_MODEL
    return path if all((path / name).is_file() for name in X_ASR_FILES) else None


def available_asr_engines() -> list[str]:
    """Lists ASR engines whose weights are currently cached locally under `<repo>/models`."""
    found: list[str] = []
    if is_hf_model_cached(QWEN3_ASR_0_6B_MODEL):
        found.append("qwen3_asr")
    if is_hf_model_cached(WHISPER_LARGE_V3_TURBO_MODEL):
        found.append("whisper_turbo")
    if resolve_sensevoice_dir() is not None:
        found.append("sensevoice")
    if resolve_x_asr_dir() is not None:
        found.append("x_asr")
    if qwen_gguf.MODEL.is_file() and qwen_gguf.WORKER.is_file():
        found.append("qwen3_gguf")
    if is_hf_model_cached(DEFAULT_WHISPER_MODEL):
        found.append("whisper_base")
    return found


def infer_asr_engine_from_model_id(model_id: str) -> str:
    lowered = model_id.strip().lower()
    if lowered == qwen_gguf.MODEL.stem.lower():
        return "qwen3_gguf"
    if "x-asr" in lowered:
        return "x_asr"
    if "sense" in lowered and "voice" in lowered:
        return "sensevoice"
    if "qwen3-asr" in lowered or "qwen_asr" in lowered:
        return "qwen3_asr"
    if "whisper-large-v3-turbo" in lowered or "whisper_turbo" in lowered:
        return "whisper_turbo"
    return "whisper_base"


def normalize_asr_text(text: str, *, language: str | None = None) -> str:
    """Normalizes ASR transcript text, enforcing Simplified Chinese when language is `zh`."""
    cleaned = text.strip()
    if not cleaned:
        return ""
    lang = (language if language is not None else os.getenv("VOICE_AGENT_ASR_LANGUAGE", "zh")).lower()
    if lang.startswith("zh") and os.getenv("VOICE_AGENT_ASR_SIMPLIFIED_ZH", "1") != "0":
        try:
            import zhconv  # type: ignore[import-untyped]

            cleaned = str(zhconv.convert(cleaned, "zh-hans"))
        except Exception:
            pass
    return cleaned


class _PureOnnxSileroVAD:
    """Runs `silero_vad.onnx` directly via onnxruntime + numpy (zero PyTorch import at boot)."""

    def __init__(self, onnx_path: Path) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(onnx_path), providers=["CPUExecutionProvider"], sess_options=opts
        )
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, 64), dtype=np.float32)

    def reset_states(self) -> None:
        self._state.fill(0.0)
        self._context.fill(0.0)

    def score(self, frame_512: np.ndarray, sample_rate: int = 16000) -> float:
        x = np.concatenate([self._context, frame_512.reshape(1, 512)], axis=1)
        out, state = self._session.run(
            None,
            {
                "input": x,
                "state": self._state,
                "sr": np.array(sample_rate, dtype=np.int64),
            },
        )
        self._state = state
        self._context = x[:, -64:]
        return float(out[0, 0])


def _find_silero_onnx_path() -> Path | None:
    try:
        spec = importlib.util.find_spec("silero_vad")
    except Exception:
        return None
    if spec is None or not spec.origin:
        return None
    cand = Path(spec.origin).parent / "data" / "silero_vad.onnx"
    return cand if cand.is_file() else None


class StreamingVAD:
    """Silero VAD v5/v6 wrapper with 512-sample sliding window and zero-torch ONNX fast path."""

    def __init__(self, sample_rate: int = 16000, use_silero: bool = True) -> None:
        self.sample_rate = sample_rate
        self.backend_name = "heuristic"
        self._onnx_vad: _PureOnnxSileroVAD | None = None
        self._silero_model: Any = None
        self._window = np.zeros(512, dtype=np.float32)
        if use_silero:
            onnx_path = _find_silero_onnx_path()
            if onnx_path is not None:
                try:
                    self._onnx_vad = _PureOnnxSileroVAD(onnx_path)
                    self.backend_name = "silero-vad-onnx"
                    return
                except Exception:
                    self._onnx_vad = None
            try:
                from silero_vad import load_silero_vad  # type: ignore[import-not-found]

                self._silero_model = load_silero_vad(onnx=True)
                self.backend_name = "silero-vad-onnx"
            except Exception:
                try:
                    from silero_vad import load_silero_vad  # type: ignore[import-not-found]

                    self._silero_model = load_silero_vad(onnx=False)
                    self.backend_name = "silero-vad-torch"
                except Exception:
                    self._silero_model = None

    def reset(self) -> None:
        self._window.fill(0.0)
        if self._onnx_vad is not None:
            self._onnx_vad.reset_states()
        if self._silero_model is not None and hasattr(self._silero_model, "reset_states"):
            self._silero_model.reset_states()

    def score_frame(self, pcm_16k: np.ndarray) -> float:
        if pcm_16k.size == 0:
            return 0.0
        audio_f32 = pcm_16k.astype(np.float32) / 32768.0
        if self._onnx_vad is not None or self._silero_model is not None:
            if audio_f32.size >= 512:
                self._window = audio_f32[-512:].copy()
            else:
                shift = audio_f32.size
                self._window[:-shift] = self._window[shift:]
                self._window[-shift:] = audio_f32
            if self._onnx_vad is not None:
                return self._onnx_vad.score(self._window, self.sample_rate)
            import torch

            with torch.inference_mode():
                tensor = torch.from_numpy(self._window)
                return float(self._silero_model(tensor, self.sample_rate).item())

        # shortcut: calibrated RMS + zero-crossing heuristic when silero_vad package is absent;
        # real neural Silero VAD activates automatically once `silero-vad` is installed.
        rms = float(np.sqrt(np.mean(audio_f32 * audio_f32) + 1e-12))
        zcr = float(np.mean(np.abs(np.diff(np.signbit(audio_f32)))))
        energy_score = np.clip((rms - 0.008) / 0.045, 0.0, 1.0)
        zcr_penalty = 0.55 if zcr > 0.45 else 1.0
        return float(np.clip(energy_score * zcr_penalty, 0.0, 1.0))


@dataclass
class _SessionASRState:
    buffer: list[np.ndarray] = field(default_factory=list)
    accumulated_samples: int = 0
    preroll: deque[np.ndarray] = field(default_factory=deque)
    preroll_samples: int = 0
    realtime_speech_samples: int = 0
    last_realtime_decode_samples: int = 0
    realtime_voiced_samples: int = 0
    last_decode_voiced_samples: int = 0
    speech_chunks: int = 0
    last_partial: str = ""
    pending: Future[str] | None = None
    last_voice_end: int = 0
    x_asr_stream: Any = None
    x_asr_pending: list[np.ndarray] = field(default_factory=list)


class NemotronStreamingASR:
    """
    Multi-backend streaming ASR (Whisper BF16, Qwen3-ASR-0.6B BF16, SenseVoice-Small ONNX)
    with realtime pre-roll, throttled partials, and encoder/acoustic taps for CausalTurnGRU.
    Fails loudly when weights cannot be loaded—never falls back silently to placeholder text.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_WHISPER_MODEL,
        *,
        chunk_size_ms: int = 80,
        feature_dim: int = 128,
        feature_source: FeatureSource = "asr_encoder",
        device: str | None = None,
        load_heavy_model: bool = False,
        preroll_ms: int = 300,
        asr_engine: str | None = None,
        language: str = "zh",
    ) -> None:
        configure_local_model_caches()
        env_engine = (asr_engine or os.getenv("VOICE_AGENT_ASR_ENGINE") or "").strip().lower()
        env_model = os.getenv("VOICE_AGENT_HF_ASR_MODEL") or os.getenv("VOICE_AGENT_ASR_MODEL")
        if env_engine in VALID_ASR_ENGINES:
            self.asr_engine = env_engine
            self.model_id = env_model or ASR_ENGINE_DEFAULT_MODELS[env_engine]
        else:
            self.model_id = env_model or model_id
            self.asr_engine = infer_asr_engine_from_model_id(self.model_id)
        self.chunk_size_ms = chunk_size_ms
        self.language = language
        self.chunk_samples = int(16000 * chunk_size_ms / 1000)
        self._preroll_samples = max(0, preroll_ms) * 16
        self.feature_dim = feature_dim
        self.feature_source: FeatureSource = feature_source
        self._device_arg = device
        self._resolved_device: str | None = device
        self.checkpoint_path: str | None = None
        self._sessions: dict[str, _SessionASRState] = {}
        self._model_lock = threading.RLock()
        self._hf_asr_model: Any = None
        self._hf_asr_processor: Any = None
        self._hf_prompt_ids: Any = None
        self._hf_prompt_key: tuple[str, str] | None = None
        self._qwen_asr_model: Any = None
        self._gguf: qwen_gguf.QwenGGUF | None = None
        self._sensevoice_recognizer: Any = None
        self._sensevoice_zh: Any = None
        self._sensevoice_dir: Path | None = None
        self._x_asr_recognizer: Any = None
        self._preloaded_cache: dict[str, Any] = {}
        self._preload_locks: dict[str, threading.Lock] = {
            eng: threading.Lock() for eng in VALID_ASR_ENGINES
        }
        self.active_backend = "unloaded"
        self._encoder_hook_outputs: list[Any] = []

        if should_load_heavy_models(load_heavy_model):
            self.switch_backend(self.asr_engine, load_weights=True, model_ref=self.model_id)

    @property
    def device(self) -> str:
        if self._resolved_device is None:
            import torch

            self._resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
        return self._resolved_device

    @device.setter
    def device(self, value: str) -> None:
        self._resolved_device = value

    @property
    def _has_loaded_backend(self) -> bool:
        return (
            self._hf_asr_model is not None
            or self._qwen_asr_model is not None
            or self._gguf is not None
            or self._sensevoice_recognizer is not None
            or self._x_asr_recognizer is not None
        )

    def _stash_active_to_cpu_cache(self) -> None:
        """Moves the active GPU ASR model back to CPU RAM cache so VRAM is freed for instant re-switch."""
        if self._hf_asr_model is not None and self._hf_asr_processor is not None:
            try:
                if hasattr(self._hf_asr_model, "to"):
                    self._hf_asr_model.to("cpu")
                self._preloaded_cache[self.asr_engine] = (
                    "hf_whisper",
                    self.model_id,
                    self._hf_asr_processor,
                    self._hf_asr_model,
                )
            except Exception:
                pass
        elif self._qwen_asr_model is not None:
            try:
                import torch

                inner = getattr(self._qwen_asr_model, "model", None)
                if inner is not None and hasattr(inner, "to"):
                    inner.to("cpu")
                self._qwen_asr_model.device = torch.device("cpu")
                self._preloaded_cache["qwen3_asr"] = (
                    "qwen_asr",
                    self.model_id,
                    self._qwen_asr_model,
                )
            except Exception:
                pass
        elif self._sensevoice_recognizer is not None and self._sensevoice_dir is not None:
            self._preloaded_cache["sensevoice"] = (
                "sensevoice",
                self._sensevoice_dir,
                self._sensevoice_recognizer,
                self._sensevoice_zh,
            )

    def unload_models(self, *, keep_in_cpu_cache: bool = False, clear_cpu_cache: bool = False) -> None:
        """Releases currently loaded ASR weights and frees CUDA cache before hot-swapping."""
        with self._model_lock:
            if keep_in_cpu_cache:
                self._stash_active_to_cpu_cache()
            self._hf_asr_model = None
            self._hf_asr_processor = None
            self._hf_prompt_ids = None
            self._hf_prompt_key = None
            self._qwen_asr_model = None
            if self._gguf is not None:
                self._gguf.close()
                self._gguf = None
                self._sessions.clear()
            self._sensevoice_recognizer = None
            self._sensevoice_zh = None
            self._sensevoice_dir = None
            self._x_asr_recognizer = None
            if clear_cpu_cache:
                self._preloaded_cache.clear()
            self.active_backend = "unloaded"
            gc.collect()
            torch_mod = sys.modules.get("torch")
            if torch_mod is not None and torch_mod.cuda.is_available():
                torch_mod.cuda.empty_cache()

    def preload_backend(
        self,
        engine: str,
        *,
        stop_event: threading.Event | None = None,
    ) -> bool:
        """Preloads an ASR model into host CPU RAM (0 MB VRAM) in the background for sub-second hot-swap."""
        normalized = engine.strip().lower()
        if normalized not in VALID_ASR_ENGINES:
            return False
        if stop_event is not None and stop_event.is_set():
            return False
        lock = self._preload_locks[normalized]
        with lock:
            if stop_event is not None and stop_event.is_set():
                return False
            if normalized in self._preloaded_cache or (
                self._has_loaded_backend and self.asr_engine == normalized
            ):
                return True
            configure_local_model_caches()
            if normalized in ("whisper_base", "whisper_turbo"):
                repo = ASR_ENGINE_DEFAULT_MODELS[normalized]
                resolved_repo, is_local = resolve_local_hf_snapshot(repo)
                if not is_local:
                    return False
                os.environ.setdefault("HF_HUB_OFFLINE", "1")
                os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
                import torch
                from transformers import (  # type: ignore[import-untyped]
                    AutoModelForSpeechSeq2Seq,
                    AutoProcessor,
                )

                dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
                processor = AutoProcessor.from_pretrained(resolved_repo, local_files_only=True)
                with HF_LOAD_LOCK:
                    model = AutoModelForSpeechSeq2Seq.from_pretrained(
                        resolved_repo, dtype=dtype, local_files_only=True
                    ).eval()
                if stop_event is not None and stop_event.is_set():
                    return False
                self._preloaded_cache[normalized] = ("hf_whisper", repo, processor, model)
                return True
            if normalized == "qwen3_asr":
                repo = QWEN3_ASR_0_6B_MODEL
                resolved_repo, is_local = resolve_local_hf_snapshot(repo)
                if not is_local:
                    return False
                os.environ.setdefault("HF_HUB_OFFLINE", "1")
                os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
                import torch
                from qwen_asr import Qwen3ASRModel  # type: ignore[import-untyped]

                dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
                with HF_LOAD_LOCK:
                    wrapper = Qwen3ASRModel.from_pretrained(
                        resolved_repo,
                        dtype=dtype,
                        max_new_tokens=256,
                        local_files_only=True,
                    )
                if hasattr(wrapper, "model") and hasattr(wrapper.model, "eval"):
                    wrapper.model.eval()
                if stop_event is not None and stop_event.is_set():
                    return False
                self._preloaded_cache["qwen3_asr"] = ("qwen_asr", repo, wrapper)
                return True
            if normalized == "sensevoice":
                sv_dir = resolve_sensevoice_dir()
                if sv_dir is None:
                    return False
                self._preloaded_cache["sensevoice"] = ("sensevoice", sv_dir, *self._build_sensevoice_recognizers(sv_dir))
                return True
            return False

    def _activate_from_cpu_cache(self, normalized: str) -> bool:
        entry = self._preloaded_cache.pop(normalized, None)
        if entry is None:
            return False
        kind = entry[0]
        if kind == "hf_whisper":
            _, repo, processor, model = entry
            self._hf_asr_processor = processor
            self._hf_asr_model = model.to(self.device).eval()
            self._hf_prompt_ids = None
            self._hf_prompt_key = None
            self.model_id = repo
            self.asr_engine = normalized
            self.active_backend = f"transformers:{repo}"
            return True
        if kind == "qwen_asr":
            import torch

            _, repo, wrapper = entry
            target_dev = "cuda:0" if self.device == "cuda" else self.device
            if hasattr(wrapper, "model") and hasattr(wrapper.model, "to"):
                wrapper.model.to(target_dev).eval()
            wrapper.device = torch.device(target_dev)
            self._qwen_asr_model = wrapper
            self.model_id = repo
            self.asr_engine = "qwen3_asr"
            self.active_backend = f"qwen-asr:{repo}"
            return True
        if kind == "sensevoice":
            _, sv_dir, self._sensevoice_recognizer, self._sensevoice_zh = entry
            self._sensevoice_dir = sv_dir
            self.model_id = "sensevoice-small-onnx"
            self.asr_engine = "sensevoice"
            self.active_backend = f"sherpa-onnx:{sv_dir.name}"
            return True
        return False

    def switch_backend(
        self,
        engine: str,
        *,
        load_weights: bool = True,
        model_ref: str | None = None,
    ) -> None:
        """Hot-swaps the active ASR backend (Whisper / Qwen3-ASR / SenseVoice ONNX) with rollback."""
        normalized = engine.strip().lower()
        if normalized not in VALID_ASR_ENGINES:
            raise ValueError(f"Invalid ASR engine '{engine}'. Expected one of {VALID_ASR_ENGINES}")

        # Wait if a background preload thread is currently loading this exact engine.
        with self._preload_locks[normalized]:
            with self._model_lock:
                prev_engine = self.asr_engine
                prev_model_id = self.model_id
                prev_loaded = self._has_loaded_backend
                target_ref = model_ref or ASR_ENGINE_DEFAULT_MODELS[normalized]

                if not load_weights:
                    if prev_loaded:
                        self.unload_models()
                    self.asr_engine = normalized
                    self.model_id = target_ref
                    self._sessions.clear()
                    return

                if prev_loaded:
                    self.unload_models(keep_in_cpu_cache=True)

                try:
                    used_cache = model_ref is None and self._activate_from_cpu_cache(normalized)
                    if not used_cache:
                        if normalized in ("whisper_base", "whisper_turbo"):
                            self._load_hf_whisper(target_ref)
                            self.asr_engine = normalized
                            self.model_id = target_ref
                        elif normalized == "qwen3_asr":
                            self._load_qwen_asr(target_ref)
                        elif normalized == "qwen3_gguf":
                            self._load_gguf()
                        elif normalized == "sensevoice":
                            sv_path = Path(target_ref) if Path(target_ref).is_dir() else None
                            self._load_sensevoice_onnx(sv_path)
                        elif normalized == "x_asr":
                            self._load_x_asr()
                    self._sessions.clear()
                except Exception:
                    self.unload_models()
                    self.asr_engine = prev_engine
                    self.model_id = prev_model_id
                    if prev_loaded and prev_engine != normalized:
                        try:
                            if not self._activate_from_cpu_cache(prev_engine):
                                if prev_engine in ("whisper_base", "whisper_turbo"):
                                    self._load_hf_whisper(prev_model_id)
                                elif prev_engine == "qwen3_asr":
                                    self._load_qwen_asr(prev_model_id)
                                elif prev_engine == "qwen3_gguf":
                                    self._load_gguf()
                                elif prev_engine == "sensevoice":
                                    self._load_sensevoice_onnx()
                                elif prev_engine == "x_asr":
                                    self._load_x_asr()
                        except Exception as rb_exc:
                            logger.warning(
                                "Failed to roll back ASR backend to %s: %s", prev_engine, rb_exc
                            )
                    raise

    def _load_hf_whisper(self, model_ref: str | None = None) -> None:
        """Loads multilingual CUDA BF16 Whisper strictly from `<repo>/models/hf_cache` (fail-loud)."""
        configure_local_model_caches()
        repo: str = model_ref or self.model_id or DEFAULT_WHISPER_MODEL
        resolved_repo, is_local = resolve_local_hf_snapshot(repo)
        if is_local:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        try:
            import torch
            from transformers import (  # type: ignore[import-untyped]
                AutoModelForSpeechSeq2Seq,
                AutoProcessor,
            )

            dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
            self._hf_asr_processor = AutoProcessor.from_pretrained(
                resolved_repo, local_files_only=is_local
            )
            with HF_LOAD_LOCK:
                self._hf_asr_model = (
                    AutoModelForSpeechSeq2Seq.from_pretrained(
                        resolved_repo, dtype=dtype, local_files_only=is_local
                    )
                    .to(self.device)
                    .eval()
                )
            self._hf_prompt_ids = None
            self._hf_prompt_key = None
            self.model_id = repo
            self.asr_engine = infer_asr_engine_from_model_id(repo)
            self.active_backend = f"transformers:{repo}"
        except Exception as exc:
            self._hf_asr_model = None
            self._hf_asr_processor = None
            self.active_backend = "unloaded"
            raise RuntimeError(
                f"Failed to load Whisper ASR model '{repo}' from {default_hf_home()}: {exc}"
            ) from exc

    def _load_qwen_asr(self, model_ref: str | None = None) -> None:
        """Loads Qwen3-ASR-0.6B strictly from `<repo>/models/hf_cache` via `qwen-asr` (fail-loud)."""
        configure_local_model_caches()
        repo: str = model_ref or QWEN3_ASR_0_6B_MODEL
        resolved_repo, is_local = resolve_local_hf_snapshot(repo)
        if is_local:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        try:
            import torch
            from qwen_asr import Qwen3ASRModel  # type: ignore[import-untyped]

            dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
            device_map = "cuda:0" if self.device == "cuda" else self.device
            with HF_LOAD_LOCK:
                self._qwen_asr_model = Qwen3ASRModel.from_pretrained(
                    resolved_repo,
                    dtype=dtype,
                    device_map=device_map,
                    max_new_tokens=256,
                    local_files_only=is_local,
                )
            if hasattr(self._qwen_asr_model, "model") and hasattr(self._qwen_asr_model.model, "eval"):
                self._qwen_asr_model.model.eval()
            self.model_id = repo
            self.asr_engine = "qwen3_asr"
            self.active_backend = f"qwen-asr:{repo}"
        except Exception as exc:
            self._qwen_asr_model = None
            self.active_backend = "unloaded"
            raise RuntimeError(
                f"Failed to load Qwen3-ASR model '{repo}' from {default_hf_home()}: {exc}"
            ) from exc

    def _build_sensevoice_recognizers(self, sv_dir: Path) -> tuple[Any, Any]:
        prefer_int8 = os.getenv("VOICE_AGENT_SENSEVOICE_INT8", "0") == "1"
        primary = sv_dir / ("model.int8.onnx" if prefer_int8 else "model.onnx")
        fallback = sv_dir / ("model.onnx" if prefer_int8 else "model.int8.onnx")
        model_file = primary if primary.is_file() else fallback
        tokens_file = sv_dir / "tokens.txt"
        if not model_file.is_file() or not tokens_file.is_file():
            raise RuntimeError(f"SenseVoice-Small ONNX files incomplete under {sv_dir}")
        import sherpa_onnx  # type: ignore[import-untyped]

        num_threads = max(2, min(4, os.cpu_count() or 4))

        def build(path: Path, language: str) -> Any:
            return sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=str(path), tokens=str(tokens_file), num_threads=num_threads,
                provider="cpu", language=language, use_itn=True,
            )

        override = os.getenv("VOICE_AGENT_SENSEVOICE_LANGUAGE", "").strip()
        primary_recognizer = build(model_file, override or "auto")
        language = os.getenv("VOICE_AGENT_ASR_LANGUAGE", self.language).strip().lower()
        if override or not language.startswith("zh"):
            return primary_recognizer, None
        # SenseVoice fixes the language at load time. Keep auto for code-switching.
        compact = sv_dir / "model.int8.onnx"
        try:
            return primary_recognizer, build(compact if compact.is_file() else model_file, "zh")
        except Exception:
            logger.warning("SenseVoice Mandarin retry unavailable", exc_info=True)
            return primary_recognizer, None

    def _load_sensevoice_onnx(self, model_dir: str | Path | None = None) -> None:
        """Loads local Sherpa-ONNX SenseVoice-Small (zero VRAM, CPU ONNX Runtime)."""
        sv_dir = Path(model_dir) if model_dir is not None else resolve_sensevoice_dir()
        if sv_dir is None or not sv_dir.is_dir():
            raise RuntimeError(
                f"SenseVoice-Small ONNX weights not found under {MODELS_ROOT / 'asr' / 'onnx'}. "
                "Run `python -m scripts.download_asr_model --sensevoice` first."
            )
        try:
            self._sensevoice_recognizer, self._sensevoice_zh = self._build_sensevoice_recognizers(sv_dir)
            self._sensevoice_dir = sv_dir
            self.model_id = "sensevoice-small-onnx"
            self.asr_engine = "sensevoice"
            self.active_backend = f"sherpa-onnx:{sv_dir.name}"
        except Exception as exc:
            self._sensevoice_recognizer = None
            self._sensevoice_zh = None
            self._sensevoice_dir = None
            self.active_backend = "unloaded"
            raise RuntimeError(f"Failed to load SenseVoice-Small ONNX from {sv_dir}: {exc}") from exc

    def reset_state(self, session_id: str) -> None:
        state = self._sessions.pop(session_id, None)
        if state and state.pending:
            state.pending.cancel()

    def _load_gguf(self) -> None:
        device = os.getenv("VOICE_AGENT_QWEN_ASR_DEVICE", "cpu")
        self._gguf = qwen_gguf.QwenGGUF(device, self.language)
        self.asr_engine = "qwen3_gguf"
        self.model_id = qwen_gguf.MODEL.stem
        self.active_backend = "speech.cpp:q4_k_" + self._gguf.device.lower()

    def _gguf_step(self, state: _SessionASRState, *, final: bool) -> tuple[str, bool]:
        """Keep one job per utterance. Coalesce newer frames and never commit a stale tail."""
        assert self._gguf is not None
        text, fresh = state.last_partial, False
        if state.pending is not None:
            if not final and not state.pending.done():
                return text, False
            text = normalize_asr_text(state.pending.result(timeout=18), language=self.language)
            state.pending = None
            fresh = True
        elapsed = state.realtime_speech_samples - state.last_realtime_decode_samples
        silent = state.realtime_speech_samples - state.last_voice_end
        more = state.realtime_voiced_samples > state.last_decode_voiced_samples
        interval = 960 if self._gguf.device.lower() == "cpu" else 480
        # Include a little trailing context for quiet final consonants and syllables.
        due = more and (silent >= 960 or (not silent and elapsed >= interval * 16))
        if (final and (more or not text or not state.realtime_speech_samples)) or (not final and due):
            pcm = np.concatenate(state.buffer).astype("<i2", copy=False).tobytes()
            state.pending = self._gguf.submit(pcm, text)
            state.last_realtime_decode_samples = state.realtime_speech_samples
            state.last_decode_voiced_samples = state.realtime_voiced_samples
            if final:
                text = normalize_asr_text(state.pending.result(timeout=18), language=self.language)
                state.pending = None
                fresh = True
        return text, fresh

    def load_checkpoint(self, checkpoint_path: str | None) -> None:
        self.checkpoint_path = checkpoint_path
        if checkpoint_path and self._hf_asr_model is not None and os.path.exists(checkpoint_path):
            import torch

            state = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
            self._hf_asr_model.load_state_dict(state, strict=False)

    def _load_x_asr(self) -> None:
        import sherpa_onnx

        directory = resolve_x_asr_dir()
        if directory is None:
            raise FileNotFoundError(f"X-ASR INT8 模型未下载到 models/asr/{X_ASR_MODEL}")
        tokens, encoder, decoder, joiner = (str(directory / name) for name in X_ASR_FILES)
        self._x_asr_recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=tokens, encoder=encoder, decoder=decoder, joiner=joiner, model_type="zipformer2",
        )
        self.model_id = X_ASR_MODEL
        self.asr_engine = "x_asr"
        self.active_backend = "x-asr-onnx-int8"

    def begin_realtime_utterance(self, session_id: str) -> float:
        """Move idle audio into the new streaming utterance and report the actual pre-roll in ms."""
        state = self._sessions.get(session_id)
        if state is None or not state.preroll_samples:
            return 0.0
        samples = state.preroll_samples
        state.buffer.extend(state.preroll)
        if self._x_asr_recognizer is not None:
            state.x_asr_pending.extend(state.preroll)
        state.accumulated_samples += samples
        state.preroll.clear()
        state.preroll_samples = 0
        return samples / 16

    def _buffer_preroll(self, state: _SessionASRState, samples: np.ndarray) -> None:
        if not self._preroll_samples:
            return
        audio = samples[-self._preroll_samples :].copy()
        state.preroll.append(audio)
        state.preroll_samples += int(audio.size)
        while state.preroll_samples > self._preroll_samples:
            excess = state.preroll_samples - self._preroll_samples
            first = state.preroll.popleft()
            discarded = min(int(first.size), excess)
            if discarded < first.size:
                state.preroll.appendleft(first[discarded:])
            state.preroll_samples -= discarded

    def process_chunk(
        self,
        session_id: str,
        pcm_16k: np.ndarray,
        *,
        is_speech: bool,
        extract_features: bool = True,
        realtime: bool = False,
        speech_frame: bool | None = None,
    ) -> ASRStepOutput:
        t0 = time.perf_counter()
        self._encoder_hook_outputs.clear()
        voiced = is_speech if speech_frame is None else speech_frame
        state = self._sessions.setdefault(session_id, _SessionASRState())
        samples = np.asarray(pcm_16k, dtype=np.int16).reshape(-1)
        has_backend = self._has_loaded_backend
        realtime_asr = realtime and has_backend

        if realtime_asr and not is_speech:
            if samples.size:
                self._buffer_preroll(state, samples)
        elif samples.size > 0:
            state.buffer.append(samples)
            if self._x_asr_recognizer is not None:
                state.x_asr_pending.append(samples)
            state.accumulated_samples += int(samples.size)
            # Cap rolling audio buffer per session to 30 seconds to prevent memory bloat.
            max_samples = 16000 * 30
            while state.accumulated_samples > max_samples and len(state.buffer) > 1:
                dropped = state.buffer.pop(0)
                state.accumulated_samples -= int(dropped.size)

        if is_speech:
            state.speech_chunks += 1
            if realtime_asr:
                state.realtime_speech_samples += int(samples.size)
                if voiced:
                    state.realtime_voiced_samples += int(samples.size)
                    state.last_voice_end = state.realtime_speech_samples

        partial = state.last_partial
        decoded = False
        partial_interval_ms = 160 if self._x_asr_recognizer is not None else 320
        if self._qwen_asr_model is not None and partial and state.last_realtime_decode_samples >= 16 * 640:
            # Keep the early partials used to detect short interruption commands.
            partial_interval_ms = QWEN3_ASR_REPEAT_INTERVAL_MS
        if self._gguf is not None:
            if realtime_asr and is_speech:
                partial, decoded = self._gguf_step(state, final=False)
        elif (
            has_backend
            and is_speech
            and (
                (
                    state.realtime_speech_samples - state.last_realtime_decode_samples >= 16 * partial_interval_ms
                    and state.realtime_voiced_samples > state.last_decode_voiced_samples
                )
                if realtime_asr
                else state.accumulated_samples >= 8000 and state.speech_chunks % 4 == 0
            )
        ):
            partial = self._run_asr_step(state, extract_features=extract_features and voiced)
            state.last_realtime_decode_samples = state.realtime_speech_samples
            state.last_decode_voiced_samples = state.realtime_voiced_samples
            decoded = True

        taps: Any = None
        active_source: FeatureSource = self.feature_source
        if extract_features and samples.size > 0:
            if voiced and self.feature_source == "asr_encoder" and self._encoder_hook_outputs:
                import torch

                stacked = torch.stack(self._encoder_hook_outputs, dim=1)
                taps = stacked[..., : self.feature_dim]
            else:
                active_source = "acoustic_logmel"
                taps = self._extract_causal_features(samples)

        self._encoder_hook_outputs.clear()
        stability = None
        if partial and (decoded or partial != state.last_partial):
            prefix_len = len(os.path.commonprefix((state.last_partial, partial)))
            stability = prefix_len / max(len(state.last_partial), len(partial))
        state.last_partial = partial
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ASRStepOutput(
            partial_text=partial,
            is_final=False,
            encoder_taps=taps,
            compute_time_ms=elapsed_ms,
            feature_source=active_source,
            partial_stability=stability,
            decoded=decoded,
            covers_voice=self._gguf is None or (
                state.pending is None and state.realtime_voiced_samples == state.last_decode_voiced_samples
            ),
        )

    def finalize_utterance(self, session_id: str) -> ASRStepOutput:
        t0 = time.perf_counter()
        state = self._sessions.get(session_id)
        decoded = False
        if state is not None and self._has_loaded_backend and state.accumulated_samples > 0:
            # Reuse the last partial only when strictly zero new voiced speech arrived since that decode.
            if self._gguf is not None:
                state.last_partial, decoded = self._gguf_step(state, final=True)
            elif self._x_asr_recognizer is not None:
                with self._model_lock:
                    state.last_partial = self._run_x_asr_step(state, final=True)
                    decoded = True
            elif not (
                state.last_realtime_decode_samples
                and state.last_partial
                and state.realtime_voiced_samples == state.last_decode_voiced_samples
            ):
                state.last_partial = self._run_asr_step(state, extract_features=False)
                decoded = True
        text = state.last_partial if state else ""
        if state is not None:
            state.buffer.clear()
            state.accumulated_samples = 0
            state.speech_chunks = 0
            state.realtime_speech_samples = 0
            state.last_realtime_decode_samples = 0
            state.realtime_voiced_samples = 0
            state.last_voice_end = 0
            state.last_decode_voiced_samples = 0
            state.last_partial = ""
            state.x_asr_stream = None
            state.x_asr_pending.clear()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ASRStepOutput(
            partial_text=text,
            is_final=True,
            decoded=decoded,
            encoder_taps=None,
            compute_time_ms=elapsed_ms,
        )

    def _run_asr_step(self, state: _SessionASRState, *, extract_features: bool = True) -> str:
        with self._model_lock:
            if self._hf_asr_model is not None:
                return self._run_hf_whisper_step(state, extract_features=extract_features)
            if self._qwen_asr_model is not None:
                return self._run_qwen_asr_step(state)
            if self._gguf is not None:
                return self._gguf_step(state, final=True)[0]
            if self._sensevoice_recognizer is not None:
                return self._run_sensevoice_step(state)
            if self._x_asr_recognizer is not None:
                return self._run_x_asr_step(state)
            return state.last_partial

    def _run_x_asr_step(self, state: _SessionASRState, *, final: bool = False) -> str:
        recognizer = self._x_asr_recognizer
        if recognizer is None:
            return state.last_partial
        if state.x_asr_stream is None:
            state.x_asr_stream = recognizer.create_stream()
        stream = state.x_asr_stream
        if state.x_asr_pending:
            stream.accept_waveform(16000, np.concatenate(state.x_asr_pending).astype(np.float32) / 32768.0)
            state.x_asr_pending.clear()
        if final:
            # Match the model's reference decoder padding to flush the encoder's right context.
            stream.accept_waveform(16000, np.zeros(16000, dtype=np.float32))
            stream.input_finished()
        while recognizer.is_ready(stream):
            recognizer.decode_stream(stream)
        return normalize_asr_text(recognizer.get_result(stream))

    def _run_qwen_asr_step(self, state: _SessionASRState) -> str:
        if self._qwen_asr_model is None or not state.buffer:
            return state.last_partial
        audio = np.concatenate(state.buffer).astype(np.float32) / 32768.0
        asr_lang = os.getenv("VOICE_AGENT_ASR_LANGUAGE", "zh")
        qwen_lang = (os.getenv("VOICE_AGENT_QWEN_ASR_LANGUAGE") or "").strip() or None
        results = self._qwen_asr_model.transcribe(audio=(audio, 16000), language=qwen_lang)
        if not results:
            return state.last_partial
        raw_text = str(getattr(results[0], "text", "") or "")
        return normalize_asr_text(raw_text, language=asr_lang)

    def _run_sensevoice_step(self, state: _SessionASRState) -> str:
        if self._sensevoice_recognizer is None or not state.buffer:
            return state.last_partial
        audio = np.concatenate(state.buffer).astype(np.float32) / 32768.0

        def decode(recognizer: Any) -> str:
            stream = recognizer.create_stream()
            stream.accept_waveform(16000, audio)
            recognizer.decode_stream(stream)
            return str(getattr(stream.result, "text", "") or "")

        raw_text = decode(self._sensevoice_recognizer)
        if self._sensevoice_zh is not None and not _HAN.search(raw_text) and re.search(r"[A-Za-zぁ-ヿ가-힣]", raw_text):
            try:
                candidate = decode(self._sensevoice_zh)
                if _HAN.search(candidate):
                    raw_text = candidate
            except Exception:
                logger.warning("SenseVoice Mandarin retry failed", exc_info=True)
        asr_lang = os.getenv("VOICE_AGENT_ASR_LANGUAGE", self.language)
        return normalize_asr_text(raw_text, language=asr_lang)

    def _get_hf_prompt_ids(self, asr_lang: str) -> torch.Tensor | None:
        """Builds and caches Whisper prompt_ids to bias decoding toward Simplified Chinese."""
        if self._hf_asr_processor is None or not hasattr(self._hf_asr_processor, "get_prompt_ids"):
            return None
        custom_prompt = os.getenv("VOICE_AGENT_ASR_INITIAL_PROMPT")
        if custom_prompt is not None:
            prompt_text = custom_prompt.strip()
        elif asr_lang.lower().startswith("zh") and os.getenv("VOICE_AGENT_ASR_SIMPLIFIED_ZH", "1") != "0":
            prompt_text = DEFAULT_ZH_SIMPLIFIED_PROMPT
        else:
            prompt_text = ""

        key = (asr_lang.lower(), prompt_text)
        if key == self._hf_prompt_key:
            return self._hf_prompt_ids

        self._hf_prompt_key = key
        if not prompt_text:
            self._hf_prompt_ids = None
            return None
        try:
            import torch

            raw_ids = self._hf_asr_processor.get_prompt_ids(prompt_text, return_tensors="pt")
            self._hf_prompt_ids = torch.as_tensor(raw_ids, dtype=torch.long, device=self.device)
        except Exception as exc:
            logger.warning("Failed to build Whisper prompt_ids: %s", exc)
            self._hf_prompt_ids = None
        return self._hf_prompt_ids

    def _run_hf_whisper_step(
        self, state: _SessionASRState, *, extract_features: bool = True
    ) -> str:
        if self._hf_asr_model is None or self._hf_asr_processor is None:
            return state.last_partial
        import torch

        audio = np.concatenate(state.buffer).astype(np.float32) / 32768.0
        dtype = next(self._hf_asr_model.parameters()).dtype
        inputs = self._hf_asr_processor(
            audio, sampling_rate=16000, return_tensors="pt", return_attention_mask=True
        )
        input_features = inputs.input_features.to(device=self.device, dtype=dtype)
        attention_mask = (
            inputs.attention_mask.to(device=self.device)
            if getattr(inputs, "attention_mask", None) is not None
            else None
        )
        with torch.inference_mode():
            if extract_features:
                enc_out = self._hf_asr_model.model.encoder(
                    input_features, output_hidden_states=True
                )
                hidden_states = enc_out.hidden_states
                if hidden_states and len(hidden_states) >= 2:
                    mid = hidden_states[len(hidden_states) // 2][:, -1:, :].float()
                    top = hidden_states[-1][:, -1:, :].float()
                    self._encoder_hook_outputs = [mid, top]
            asr_lang = os.getenv("VOICE_AGENT_ASR_LANGUAGE", "zh")
            gen_kwargs: dict[str, Any] = {
                "language": asr_lang,
                "task": "transcribe",
                "max_new_tokens": 256,
            }
            if attention_mask is not None:
                gen_kwargs["attention_mask"] = attention_mask
            prompt_ids = self._get_hf_prompt_ids(asr_lang)
            if prompt_ids is not None:
                gen_kwargs["prompt_ids"] = prompt_ids
            pred_ids = self._hf_asr_model.generate(input_features, **gen_kwargs)
        decoded = self._hf_asr_processor.batch_decode(pred_ids, skip_special_tokens=True)
        return normalize_asr_text(str(decoded[0]), language=asr_lang) if decoded else state.last_partial

    def _extract_causal_features(self, pcm_16k: np.ndarray) -> Any:
        """
        Extracts strictly causal log-magnitude spectral features of shape (1, 1, feature_dim)
        using only samples present in the current chunk (zero future lookahead).
        """
        audio = pcm_16k.astype(np.float32) / 32768.0
        n_fft = max(256, self.feature_dim * 2)
        if audio.size < n_fft:
            padded = np.zeros(n_fft, dtype=np.float32)
            padded[-audio.size :] = audio
        else:
            padded = audio[-n_fft:]
        window = np.hanning(n_fft).astype(np.float32)
        spec = np.abs(np.fft.rfft(padded * window))[: self.feature_dim]
        log_spec = np.log1p(spec).astype(np.float32)
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None:
            return torch_mod.from_numpy(log_spec).view(1, 1, self.feature_dim)
        return log_spec.reshape(1, 1, self.feature_dim)
