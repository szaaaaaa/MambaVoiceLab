"""E13 layer sweep using E12's frozen three forwards and pooling rule."""

from contextlib import ExitStack

import numpy as np
import torch

from evaluation.asr import rush_alignment

BRANCHES = ("text", "base", "rush")


@torch.inference_mode()
def extract(model, text: str, audio: np.ndarray) -> np.ndarray:
    """Return [branch, layer, channel] with blocks 1–24 followed by the final norm."""
    layers = model.lm.layers
    if len(layers) != 24:
        raise ValueError("Expected 24 Rush decoder layers")
    start = len(model.prefix)
    pooled: list[torch.Tensor] = []

    def capture(layer, _args, output):
        if layer is not layers[len(pooled) % 24] or output.ndim != 3 or output.shape[0] != 1:
            raise ValueError("Unexpected decoder order or batch shape")
        pooled.append(rush_alignment._mean(output[0, start:-1]))

    with ExitStack() as hooks:
        for layer in layers:
            hooks.enter_context(layer.register_forward_hook(capture))
        reference = rush_alignment.extract(model, text, audio)

    if len(pooled) != len(BRANCHES) * 24:
        raise ValueError("Expected three complete decoder passes")
    # Copy all pooled blocks in one transfer, then append E12's normalized output.
    blocks = torch.stack(pooled).view(3, 24, 1024).cpu().numpy()
    if not np.array_equal(blocks[:, 11], np.stack([reference[f"{b}_mid"] for b in BRANCHES])):
        raise ValueError("Layer 12 differs from E12")
    last = np.stack([reference[f"{b}_last"] for b in BRANCHES])
    result = np.concatenate((blocks, last[:, None, :]), axis=1)
    if result.shape != (3, 25, 1024) or result.dtype != np.float32 or not np.isfinite(result).all():
        raise ValueError("Invalid E13 features")
    return result
