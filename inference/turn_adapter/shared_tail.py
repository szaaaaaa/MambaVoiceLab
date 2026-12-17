"""Causal endpoint evidence from the same log spectrum used by the turn adapter."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from inference.asr.base import ASRStepOutput


@dataclass
class SharedTail:
    """One utterance at a time. A missing or incompatible frame removes early eligibility."""

    voice_peak: float = 0.0
    voiced_ms: float = 0.0
    quiet_ms: float = 0.0
    covered_ms: float = 0.0
    text: str = ""
    repeated: bool = False

    def _invalidate(self) -> None:
        self.quiet_ms = self.covered_ms = 0
        self.repeated = False
        self.text = ""

    def observe(self, step: ASRStepOutput, voiced: bool, duration_ms: float) -> None:
        if (
            step.feature_source != "acoustic_logmel" or step.encoder_taps is None
            or getattr(step.encoder_taps, "is_cuda", False)
        ):
            self._invalidate()
            return
        # The GGUF backend exposes log1p FFT magnitudes on CPU, not Qwen hidden states.
        spectrum = np.asarray(step.encoder_taps)
        if spectrum.shape != (1, 1, 128) or not 0 < duration_ms <= 40:
            self._invalidate()
            return
        band = spectrum[0, 0, 2:64]
        power = float(band @ band)
        if not np.isfinite(power):
            self._invalidate()
            return
        if voiced:
            self.voiced_ms += duration_ms
            self.voice_peak = max(power, self.voice_peak)
        quiet = not voiced and 0 <= power < self.voice_peak * 0.01
        self.quiet_ms = self.quiet_ms + duration_ms if quiet else 0
        text = step.partial_text.strip()
        if text != self.text:
            self.covered_ms = 0
            self.repeated = False
            self.text = text
        elif step.decoded:
            self.repeated = True
        self.covered_ms = self.covered_ms + duration_ms if step.covers_voice and not voiced else 0

    def may_continue(self) -> bool:
        # ASR often adds final punctuation before a missing noun or a list.
        stem = self.text.rstrip("。！？.!?")
        return (len(stem) >= 6 and stem.endswith("的")) or stem.endswith(("在哪些", "从哪些", "向哪些", "属于什么"))

    def ready(self) -> bool:
        return (
            self.voiced_ms >= 400
            and self.quiet_ms >= 200
            and self.covered_ms >= 120
            and len(self.text) >= 5
            and (self.text.endswith(("？", "?")) or (self.repeated and self.text.endswith(("。", "！"))))
        )
