"""Pure ONNX Runtime streaming inference wrapper for CausalTurnGRU (zero PyTorch dependency)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort


@dataclass(slots=True)
class OnnxTurnAdapterPrediction:
    p_completion: float
    p_floor_taking: float
    p_non_floor_feedback: float
    inference_time_ms: float
    adapter_version: str


class OnnxTurnAdapterPredictor:
    """Runs exported CausalTurnGRU .onnx models using only onnxruntime + numpy."""

    def __init__(
        self,
        onnx_path: str | Path,
        *,
        providers: list[str] | None = None,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        meta_path = self.onnx_path.with_suffix(".onnx.json")
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing companion metadata file: {meta_path}")

        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.adapter_version = str(self.meta.get("version", self.onnx_path.stem))
        self.num_layers = int(self.meta["num_layers"])
        self.hidden_dim = int(self.meta["hidden_dim"])
        self.encoder_feature_dim = int(self.meta["encoder_feature_dim"])
        self.output_name = str(self.meta.get("output_name", "probs"))
        self.include_sigmoid = bool(self.meta.get("include_sigmoid", True))
        self.thresholds = dict(self.meta.get("thresholds", {}))

        self.session = ort.InferenceSession(
            str(self.onnx_path),
            providers=providers or ["CPUExecutionProvider"],
        )
        self._states: dict[str, np.ndarray] = {}

    def reset_state(self, session_id: str) -> None:
        self._states.pop(session_id, None)

    def step(
        self,
        session_id: str,
        encoder_features: np.ndarray,
        assistant_speaking: bool,
    ) -> OnnxTurnAdapterPrediction:
        t0 = time.perf_counter()
        feats = np.asarray(encoder_features, dtype=np.float32)
        if feats.ndim == 2:
            feats = feats[None, :, :]
        batch, seq_len, _ = feats.shape

        playback = np.full(
            (batch, seq_len, 1),
            1.0 if assistant_speaking else 0.0,
            dtype=np.float32,
        )
        hidden_in = self._states.get(session_id)
        if hidden_in is None:
            hidden_in = np.zeros((self.num_layers, batch, self.hidden_dim), dtype=np.float32)

        raw_out, hidden_out = self.session.run(
            [self.output_name, "hidden_out"],
            {
                "encoder_features": feats,
                "assistant_playback": playback,
                "hidden_in": hidden_in,
            },
        )
        self._states[session_id] = hidden_out

        last_step = raw_out[0, -1, :]
        if not self.include_sigmoid:
            last_step = 1.0 / (1.0 + np.exp(-last_step))

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return OnnxTurnAdapterPrediction(
            p_completion=float(last_step[0]),
            p_floor_taking=float(last_step[1]),
            p_non_floor_feedback=float(last_step[2]),
            inference_time_ms=elapsed_ms,
            adapter_version=self.adapter_version,
        )
