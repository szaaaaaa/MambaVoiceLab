"""Stateful streaming inference wrapper for CausalTurnGRU (ONNX fast-path + PyTorch fallback)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import torch

    from inference.turn_adapter.model import CausalTurnGRU, TurnAdapterConfig


@dataclass(slots=True)
class TurnAdapterPrediction:
    p_completion: float
    p_floor_taking: float
    p_non_floor_feedback: float
    inference_time_ms: float
    adapter_version: str


def _resolve_companion_onnx(checkpoint_path: str | None) -> Path | None:
    if not checkpoint_path:
        return None
    p = Path(checkpoint_path)
    cand = p if p.suffix.lower() == ".onnx" else p.with_suffix(".onnx")
    if cand.is_file() and cand.with_suffix(".onnx.json").is_file():
        return cand
    return None


class TurnAdapterPredictor:
    def __init__(
        self,
        config: TurnAdapterConfig | None = None,
        *,
        checkpoint_path: str | None = None,
        device: str | None = None,
        prefer_onnx: bool = False,
    ) -> None:
        self._config: TurnAdapterConfig | None = config
        self._device_arg = device
        self._device: torch.device | None = None
        self.adapter_version = "turn-gru-untrained"
        self.checkpoint_path = checkpoint_path
        self.backend_name = "torch"
        self._states: dict[str, Any] = {}
        self._onnx: Any = None
        self._torch_model: CausalTurnGRU | None = None

        if prefer_onnx:
            onnx_path = _resolve_companion_onnx(checkpoint_path)
            if onnx_path is not None:
                try:
                    from inference.turn_adapter.onnx_predictor import OnnxTurnAdapterPredictor

                    self._onnx = OnnxTurnAdapterPredictor(onnx_path)
                    self.adapter_version = self._onnx.adapter_version
                    self.backend_name = "onnx"
                    return
                except Exception:
                    self._onnx = None

        self._init_torch_model(checkpoint_path)

    @property
    def device(self) -> torch.device:
        if self._device is None:
            import torch

            self._device = torch.device(
                self._device_arg or ("cuda" if torch.cuda.is_available() else "cpu")
            )
        return self._device

    def _init_torch_model(self, checkpoint_path: str | None) -> None:
        from inference.turn_adapter.model import CausalTurnGRU, TurnAdapterConfig

        self._onnx = None
        self.backend_name = "torch"
        if checkpoint_path and Path(checkpoint_path).exists():
            self._torch_model, meta = CausalTurnGRU.from_checkpoint(
                checkpoint_path, device=self.device
            )
            self.adapter_version = str(meta.get("version", Path(checkpoint_path).stem))
        else:
            cfg = self._config or TurnAdapterConfig()
            self._torch_model = CausalTurnGRU(cfg).to(self.device).eval()
            self.adapter_version = "turn-gru-untrained"

    @property
    def model(self) -> CausalTurnGRU:
        if self._torch_model is None:
            self._init_torch_model(self.checkpoint_path)
        assert self._torch_model is not None
        return self._torch_model

    @model.setter
    def model(self, value: CausalTurnGRU) -> None:
        self._onnx = None
        self.backend_name = "torch"
        self._torch_model = value

    def parameter_count(self) -> int:
        if self._torch_model is not None:
            return self._torch_model.parameter_count()
        if self._onnx is not None:
            # Closed-form CausalTurnGRU parameter count (zero PyTorch import required).
            in_dim = int(self._onnx.encoder_feature_dim) + 1
            h = int(self._onnx.hidden_dim)
            layers = int(self._onnx.num_layers)
            num_taps = max(1, int(self._onnx.meta.get("num_encoder_taps", 1)))
            return (
                num_taps
                + (2 * in_dim)
                + (in_dim * h + h)
                + (layers * 6 * h * (h + 1))
                + (2 * h)
                + (h * 3 + 3)
            )
        return self.model.parameter_count()

    def reset_state(self, session_id: str) -> None:
        self._states.pop(session_id, None)
        if self._onnx is not None:
            self._onnx.reset_state(session_id)

    def load_checkpoint(self, checkpoint_path: str | None) -> None:
        self.checkpoint_path = checkpoint_path
        self._states.clear()
        if self._onnx is not None:
            self._onnx._states.clear()
        onnx_path = _resolve_companion_onnx(checkpoint_path) if self.backend_name == "onnx" else None
        if onnx_path is not None:
            from inference.turn_adapter.onnx_predictor import OnnxTurnAdapterPredictor

            self._onnx = OnnxTurnAdapterPredictor(onnx_path)
            self.adapter_version = self._onnx.adapter_version
            self.backend_name = "onnx"
            self._torch_model = None
            return
        self._init_torch_model(checkpoint_path)

    def step(
        self,
        session_id: str,
        encoder_taps: Any,
        assistant_speaking: bool,
    ) -> TurnAdapterPrediction:
        if self._onnx is not None:
            if isinstance(encoder_taps, np.ndarray):
                arr = encoder_taps.astype(np.float32, copy=False)
            elif hasattr(encoder_taps, "detach"):
                arr = encoder_taps.detach().cpu().float().numpy()
            else:
                arr = np.asarray(encoder_taps, dtype=np.float32)
            if arr.ndim == 4:
                arr = arr[:, -1]
            pred = self._onnx.step(session_id, arr, assistant_speaking=assistant_speaking)
            return TurnAdapterPrediction(
                p_completion=pred.p_completion,
                p_floor_taking=pred.p_floor_taking,
                p_non_floor_feedback=pred.p_non_floor_feedback,
                inference_time_ms=pred.inference_time_ms,
                adapter_version=pred.adapter_version,
            )

        import torch

        t0 = time.perf_counter()
        torch_model = self.model
        model_dtype = next(torch_model.parameters()).dtype
        feats = (
            encoder_taps
            if isinstance(encoder_taps, torch.Tensor)
            else torch.as_tensor(encoder_taps)
        ).to(device=self.device, dtype=model_dtype)
        if feats.ndim == 2:
            feats = feats.unsqueeze(0)
        if feats.ndim == 4:
            # ASR can provide more taps than the active checkpoint was trained to fuse.
            feats = feats[:, -torch_model.config.num_encoder_taps :]
        batch, seq_len = feats.shape[0], feats.shape[-2]
        playback_tensor = torch.full(
            (batch, seq_len, 1),
            1.0 if assistant_speaking else 0.0,
            device=self.device,
            dtype=model_dtype,
        )
        prev_hidden = self._states.get(session_id)

        with torch.inference_mode():
            logits, next_hidden = torch_model(feats, playback_tensor, prev_hidden)
            probs = torch.sigmoid(logits[:, -1, :].float()).squeeze(0).cpu().tolist()

        self._states[session_id] = next_hidden.detach()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return TurnAdapterPrediction(
            p_completion=float(probs[0]),
            p_floor_taking=float(probs[1]),
            p_non_floor_feedback=float(probs[2]),
            inference_time_ms=elapsed_ms,
            adapter_version=self.adapter_version,
        )
