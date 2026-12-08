"""Pipecat Smart Turn v3.2 inference on the server's 16 kHz microphone PCM."""

from pathlib import Path

import numpy as np
from transformers.audio_utils import mel_filter_bank, spectrogram, window_function

from inference.model_hub import REPO_ROOT


SMART_TURN_MODEL = REPO_ROOT / "models/turn_adapter/smart-turn-v3.2-cpu.onnx"
SMART_TURN_SAMPLES = 8 * 16000


class SmartTurnV3:
    def __init__(self, path: Path = SMART_TURN_MODEL) -> None:
        if not path.is_file():
            raise FileNotFoundError(f"找不到 Smart Turn 模型：{path}")
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self._model = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        self._window = window_function(400, "hann")
        self._mel_filters = mel_filter_bank(201, 80, 0, 8000, 16000, norm="slaney", mel_scale="slaney")

    def predict_completion(self, pcm16: bytes) -> float:
        samples = np.frombuffer(pcm16, dtype="<i2")[-SMART_TURN_SAMPLES:]
        audio = samples.astype(np.float32) / 32768.0
        audio = np.pad(audio, (SMART_TURN_SAMPLES - audio.size, 0))
        audio = (audio - audio.mean()) / np.sqrt(audio.var() + 1e-7)
        # Use the NumPy Whisper features to keep CPU turn inference out of the Torch thread pool.
        log_mel = spectrogram(
            audio, self._window, frame_length=400, hop_length=160, power=2.0,
            mel_filters=self._mel_filters, log_mel="log10",
        )[:, :-1]
        features = ((np.maximum(log_mel, log_mel.max() - 8.0) + 4.0) / 4.0)[None, ...]
        return float(self._model.run(None, {"input_features": features})[0].item())
