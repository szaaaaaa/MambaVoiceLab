"""Rush-0.8B LS-MOPD v0.2.0, single-utterance speech QA on Windows/CUDA.

Port of Shiyao-Huang/rush (Apache-2.0), rush-live/tests/ref08b.py and
rushlive/encoder.py. Only safetensors are loaded, no upstream service code.
"""
from __future__ import annotations

import json
import re
from collections.abc import Iterator

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file
from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream
from torch import nn

from inference.model_hub import MODELS_ROOT, configure_local_model_caches

RUSH = MODELS_ROOT / "local-voice/Rush-0.8B"
ASR = MODELS_ROOT / "hf_cache/hub/models--Qwen--Qwen3-ASR-0.6B/snapshots/5eb144179a02acc5e5ba31e748d22b0cf3e303b0"
PREFIX = "你是一个全双工语音助手，按160ms节拍监听并直接用自然简洁的语言回答用户问题。\n"
TICK = 2560
CONTROL, SPEAK, EOT = 248300, 248306, 248307
SENTENCE_END = re.compile(r"[。！？!?]+[”」』]?")


class _DualFFN(nn.Module):
    """Apply the speech residual only at contiguous audio positions before <|speak|>."""

    def __init__(self, text: nn.Module, weights: dict, index: int, start: int):
        super().__init__()
        self.text, self.start = text, start
        self.register_buffer("gate_up", weights[f"ffns.{index}.gate_up.weight"])
        self.register_buffer("down", weights[f"ffns.{index}.down.weight"])

    def forward(self, x):
        y = self.text(x)
        if x.shape[1] > 1:
            audio = x[:, self.start:-1]
            gate, up = F.linear(audio, self.gate_up).chunk(2, dim=-1)
            y[:, self.start:-1] += F.linear(F.silu(gate) * up, self.down)
        return y


class _QwenBase:
    @torch.inference_mode()
    def __init__(self) -> None:
        configure_local_model_caches()
        from transformers import Qwen3_5ForConditionalGeneration  # type: ignore[attr-defined]  # .venv-rush uses Transformers 5.7
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        base = RUSH / "base"
        self.tokenizer = Tokenizer.from_file(str(base / "tokenizer.json"))
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            str(base), dtype=self.dtype, local_files_only=True, use_safetensors=True,
        )
        self.lm = model.model.language_model
        self.emb = self.lm.embed_tokens

    def _decode(self, x: torch.Tensor) -> Iterator[tuple[str, str]]:
        decoder = DecodeStream(skip_special_tokens=True)
        cache = None
        for _ in range(96):
            out = self.lm(inputs_embeds=x.unsqueeze(0), past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            logits = F.linear(out.last_hidden_state[0, -1], self.emb.weight)
            logits[CONTROL:EOT] = -torch.inf
            logits[EOT + 1:CONTROL + 20] = -torch.inf
            token = int(logits.argmax())
            if token in (EOT, 248044, 248046):
                break
            chunk = decoder.step(self.tokenizer, token)
            if chunk:
                yield "text", chunk
            x = self.emb.weight[token:token + 1]


class QwenText(_QwenBase):
    """SenseVoice transcript control with the native Qwen3.5 non-thinking chat format."""

    text_input = True
    concise = True

    @torch.inference_mode()
    def __init__(self) -> None:
        super().__init__()
        self.lm.eval().to(self.device, dtype=self.dtype)

    @torch.inference_mode()
    def reply(self, text: str) -> Iterator[tuple[str, str]]:
        if not text.strip() or "<|" in text:
            raise ValueError("无效的语音转写")
        system = PREFIX.rstrip()
        if self.concise:
            system += ("只用一两句简短的口语回答，不要列表或排版。你不能操作设备或查询外部状态，"
                       "不要声称已执行任务。听不懂的词请用户确认，信息不足时简短追问。")
        prompt = (f"<|im_start|>system\n{system}<|im_end|>\n"
                  f"<|im_start|>user\n{text.strip()}<|im_end|>\n"
                  "<|im_start|>assistant\n<think>\n\n</think>\n\n")
        ids = self.tokenizer.encode(prompt, add_special_tokens=False).ids
        length = 0
        for kind, chunk in self._decode(self.emb(torch.tensor(ids, device=self.device))):
            if self.concise:
                # Stop at a sentence boundary, leaving room for a short opening acknowledgment.
                end = SENTENCE_END.search(chunk, max(0, 23 - length))
                if end:
                    yield kind, chunk[:end.end()]
                    return
                length += len(chunk)
            yield kind, chunk


class Rush(_QwenBase):
    @torch.inference_mode()
    def __init__(self) -> None:
        super().__init__()
        from transformers import WhisperFeatureExtractor
        from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
            Qwen3OmniMoeAudioEncoder,
            Qwen3OmniMoeAudioEncoderConfig,
        )

        asr = ASR if (ASR / "model.safetensors").is_file() else RUSH / "asr"
        self.extractor = WhisperFeatureExtractor.from_pretrained(str(asr), local_files_only=True)
        cfg = json.loads((asr / "config.json").read_text(encoding="utf-8"))["thinker_config"]["audio_config"]
        # The ASR audio tower uses the same architecture as Qwen3-Omni. Rush takes
        # the 896-wide ln_post output, before the original ASR text projections.
        self.encoder = Qwen3OmniMoeAudioEncoder(Qwen3OmniMoeAudioEncoderConfig.from_dict(cfg))
        with safe_open(str(asr / "model.safetensors"), framework="pt") as data:
            prefix = "thinker.audio_tower."
            self.encoder.load_state_dict({k[len(prefix):]: data.get_tensor(k)
                                          for k in data.keys() if k.startswith(prefix)}, strict=True)
        for name in ("proj1", "act", "proj2"):
            self.encoder.set_submodule(name, nn.Identity())
        self.encoder.eval().to(self.device, dtype=self.dtype)

        prefix_ids = self.tokenizer.encode(PREFIX, add_special_tokens=False).ids
        self.prefix = torch.tensor(prefix_ids, device=self.device)
        weights = load_file(str(RUSH / "adapter/ls_mopd_08b_adapter.safetensors"))
        self.project = nn.Sequential(nn.LayerNorm(3584), nn.Linear(3584, 2048, bias=False),
                                     nn.SiLU(), nn.LayerNorm(2048), nn.Linear(2048, 1024, bias=False))
        for idx, name in ((0, "ln0"), (1, "fc1"), (3, "ln3"), (4, "fc4")):
            prefix = f"projector.{name}."
            self.project[idx].load_state_dict({k[len(prefix):]: w for k, w in weights.items() if k.startswith(prefix)})
        self.project.eval().to(self.device, dtype=self.dtype)
        for i, layer in enumerate(self.lm.layers):
            layer.mlp = _DualFFN(layer.mlp, weights, i, len(prefix_ids))
        self.lm.eval().to(self.device, dtype=self.dtype)
        self.emb.weight[CONTROL:CONTROL + 12].copy_(weights["rows"][:12])

    def _features(self, audio: np.ndarray) -> torch.Tensor:
        ticks = max(2, (audio.size + TICK - 1) // TICK)
        wav = np.pad(audio, (0, ticks * TICK - audio.size))
        features = self.extractor(wav, sampling_rate=16000, padding="do_not_pad", truncation=False,
                                  return_tensors="pt").input_features[0].to(self.device, dtype=self.dtype)
        h = self.encoder(features, feature_lens=torch.tensor([features.shape[1]], device=self.device)).last_hidden_state
        if h.shape[0] % 2:
            h = F.pad(h, (0, 0, 0, 1))
        mic = h.reshape(-1, 1792)[:ticks]
        # No assistant playback reference during a single-utterance QA request.
        return self.project(torch.cat((mic, torch.zeros_like(mic)), dim=-1))

    @torch.inference_mode()
    def reply(self, audio: np.ndarray) -> Iterator[tuple[str, str]]:
        if audio.ndim != 1 or not 0 < audio.size <= 30 * 16000:
            raise ValueError("Rush 需要 16 kHz 单声道音频，长度大于 0 且不超过 30 秒。")
        if audio.dtype != np.float32 or not np.isfinite(audio).all() or np.abs(audio).max() > 1:
            raise ValueError("Rush 输入必须为 [-1, 1] 内的 float32 采样。")
        x = torch.cat((self.emb(self.prefix), self._features(audio), self.emb.weight[SPEAK:SPEAK + 1]))
        yield from self._decode(x)
