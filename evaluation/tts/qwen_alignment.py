"""Offline E12 features from the Qwen3-TTS CustomVoice text path and Talker."""

import os

import numpy as np
import torch

from inference.model_hub import MODELS_ROOT

TTS = (
    MODELS_ROOT
    / "hf_cache/hub/models--Qwen--Qwen3-TTS-12Hz-0.6B-CustomVoice/snapshots"
    / "85e237c12c027371202489a0ec509ded67b5e4b5"
)


def load():
    if not TTS.is_dir():
        raise FileNotFoundError(TTS)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    from qwen_tts import Qwen3TTSModel

    model = Qwen3TTSModel.from_pretrained(
        str(TTS), local_files_only=True, device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    model.model.eval()
    return model


@torch.inference_mode()
def extract(model, text: str) -> dict[str, np.ndarray]:
    """Mean-pool only the spoken text positions, excluding role, voice and termination tokens."""
    from faster_qwen3_tts.model import FasterQwen3TTS

    if not text.strip():
        raise ValueError("Expected nonempty TTS text")
    ids = model._tokenize_texts([model._build_assistant_text(text)])
    talker = model.model.talker
    # Same non-streaming prompt as Qwen3TensorRTTTS._prepare_prompt, with all PyTorch layers intact.
    prompt, mask, _, _ = FasterQwen3TTS._build_talker_inputs_local(
        None,
        m=model.model,
        input_ids=ids,
        ref_ids=[None],
        voice_clone_prompt=None,
        languages=["Chinese"],
        speakers=["Vivian"],
        non_streaming_mode=True,
        instruct_ids=[None],
    )
    body = ids[0][:, 3:-5]
    projected = talker.text_projection(talker.get_text_embeddings()(body))
    # Three role positions, six language/voice positions, then text, TTS EOS and codec BOS.
    span = slice(9, -2)
    pad = talker.get_input_embeddings().weight[talker.config.codec_pad_id]
    if not body.shape[1] or not torch.equal(prompt[:, span], projected + pad):
        raise ValueError("Unexpected Vivian/Chinese prompt layout")
    states = talker.model(
        inputs_embeds=prompt, attention_mask=mask, use_cache=False, output_hidden_states=True, return_dict=True
    ).hidden_states
    if len(states) != 29 or projected.shape != (1, body.shape[1], 1024):
        raise ValueError("Expected 28 Talker layers and 1024-dimensional text features")
    features = torch.stack((projected, states[14][:, span], states[-1][:, span]))
    pooled = features[:, 0].float().mean(dim=1).cpu().numpy()
    if not np.isfinite(pooled).all():
        raise ValueError("Nonfinite TTS features")
    return dict(zip(("tts_in", "tts_mid", "tts_last"), pooled, strict=True))
