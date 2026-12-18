"""E12 offline, single-worker Rush probes. Run with .venv-rush."""

import os

import numpy as np
import torch

from inference.experiments.rush import CONTROL, SPEAK, Rush, _DualFFN


def load() -> Rush:
    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("E12 requires CUDA with BF16 support")
    model = Rush()
    if len(model.lm.layers) != 24 or not all(isinstance(layer.mlp, _DualFFN) for layer in model.lm.layers):
        raise RuntimeError("Expected the 24-layer Rush-0.8B adapter")
    return model


def _mean(states: torch.Tensor, width: int = 1024) -> torch.Tensor:
    if states.ndim != 2 or not len(states) or states.shape[1] != width:
        raise ValueError(f"Expected nonempty sequence of width {width}, got {tuple(states.shape)}")
    return states.float().mean(dim=0)


@torch.inference_mode()
def extract(model: Rush, text: str, audio: np.ndarray) -> dict[str, np.ndarray]:
    """Compare text, projected audio and adapted audio under the same prefix and SPEAK marker."""
    ids = model.tokenizer.encode(text, add_special_tokens=False).ids
    if not text.strip() or not ids or "<|" in text or max(ids) >= CONTROL:
        raise ValueError("Expected plain nonempty text without control tokens")
    if audio.ndim != 1 or audio.dtype != np.float32 or not 0 < audio.size <= 30 * 16000:
        raise ValueError("Expected 0–30 seconds of nonempty mono float32 audio at 16 kHz")
    if not np.isfinite(audio).all() or np.abs(audio).max() > 1:
        raise ValueError("Expected finite audio in [-1, 1]")

    vectors: dict[str, torch.Tensor] = {}
    prefix = model.emb(model.prefix)
    speak = model.emb.weight[SPEAK : SPEAK + 1]

    def capture_asr(_module, _args, output):
        vectors["asr"] = _mean(output, 896)

    with model.encoder.ln_post.register_forward_hook(capture_asr):
        projected = model._features(audio)

    def probe(name: str, content: torch.Tensor):
        def capture_mid(_module, _args, output):
            vectors[f"{name}_mid"] = _mean(output[0, len(prefix) : -1])

        vectors[f"{name}_in"] = _mean(content)
        inputs = torch.cat((prefix, content, speak)).unsqueeze(0)
        with model.lm.layers[11].register_forward_hook(capture_mid):
            out = model.lm(inputs_embeds=inputs, use_cache=False)
        vectors[f"{name}_last"] = _mean(out.last_hidden_state[0, len(prefix) : -1])

    # Keep the learned projector fixed. Only Rush applies the audio FFN residuals.
    layers = model.lm.layers
    adapters = [layer.mlp for layer in layers]
    try:
        for layer, adapter in zip(layers, adapters, strict=True):
            layer.mlp = adapter.text
        probe("text", model.emb(torch.tensor(ids, device=model.device)))
        probe("base", projected)
    finally:
        for layer, adapter in zip(layers, adapters, strict=True):
            layer.mlp = adapter
    probe("rush", projected)
    result = {key: value.cpu().numpy() for key, value in vectors.items()}
    if len(result) != 10 or not all(np.isfinite(v).all() for v in result.values()):
        raise RuntimeError("Incomplete or non-finite E12 features")
    return result
