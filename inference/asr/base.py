"""Abstract interfaces for streaming VAD and ASR backends with encoder feature taps."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol

import numpy as np

if TYPE_CHECKING:
    import torch

FeatureSource = Literal["asr_encoder", "acoustic_logmel"]


@dataclass(slots=True)
class StreamingEncoderCache:
    """Cache tensors carried across streaming FastConformer/Nemotron chunks (zero re-encoding)."""

    cache_last_channel: torch.Tensor | None = None
    cache_last_time: torch.Tensor | None = None
    cache_last_channel_len: torch.Tensor | None = None


@dataclass(slots=True)
class ASRStepOutput:
    partial_text: str
    is_final: bool
    encoder_taps: Any  # Shape: (1, frames, dim) or (1, taps, frames, dim), causal tensor or ndarray
    compute_time_ms: float
    feature_source: FeatureSource = "asr_encoder"
    partial_stability: float | None = None  # None means no fresh hypothesis on this step.
    decoded: bool = False
    covers_voice: bool = True  # False while newer voiced frames are awaiting recognition.


class StreamingASRBackend(Protocol):
    model_id: str
    feature_dim: int

    def reset_state(self, session_id: str) -> None: ...

    def process_chunk(
        self,
        session_id: str,
        pcm_16k: np.ndarray,
        *,
        is_speech: bool,
        extract_features: bool = True,
        realtime: bool = False,
        speech_frame: bool | None = None,
    ) -> ASRStepOutput: ...

    def finalize_utterance(self, session_id: str) -> ASRStepOutput: ...

    def load_checkpoint(self, checkpoint_path: str | None) -> None: ...
