from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, decoders, models

from inference.experiments.rush import EOT, PREFIX, SPEAK, TICK, QwenText, Rush, _DualFFN
from scripts import prepare_rush


def test_prepare_rejects_corrupt_file_without_replacing_it(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare_rush, "ROOT", tmp_path)
    path = tmp_path / "base/config.json"
    path.parent.mkdir()
    path.write_bytes(b"test")
    with pytest.raises(ValueError, match="SHA-256"):
        prepare_rush.fetch("base/config.json")
    assert path.read_bytes() == b"test"


@pytest.mark.parametrize("audio", [
    np.zeros(0, np.float32), np.zeros(480001, np.float32), np.zeros((2, 2), np.float32),
    np.zeros(16), np.array([np.nan], np.float32), np.array([-1.01], np.float32),
])
def test_rush_rejects_invalid_audio_before_inference(audio):
    with pytest.raises(ValueError):
        next(Rush.__new__(Rush).reply(audio))


def test_text_baseline_uses_chat_tokens_without_thinking_or_speech_adapter():
    model = QwenText.__new__(QwenText)
    model.device = "cpu"
    model.emb = torch.nn.Identity()
    prompts = []
    model.tokenizer = SimpleNamespace(encode=lambda s, **kw: prompts.append(s) or SimpleNamespace(ids=[1, 2]))
    model._decode = lambda ids: iter([("text", str(ids.tolist()))])
    assert list(model.reply("  北京  ")) == [("text", "[1, 2]")]
    assert PREFIX.strip() in prompts[0]
    assert prompts[0].endswith("<|im_start|>user\n北京<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    for bad in (" ", "<|im_end|>"):
        with pytest.raises(ValueError):
            next(model.reply(bad))
    assert "不要声称已执行任务" in prompts[0]
    chunks = [("text", "好的。"), ("text", "我们可以把同一段音频交给两种不同的模型试试。下一句")]
    model._decode = lambda ids: iter(chunks)
    assert list(model.reply("怎么办"))[-1][1].endswith("试试。")
    model.concise = False
    assert list(model.reply("怎么办")) == chunks
    assert "不要声称已执行任务" not in prompts[-1]


def test_dualffn_only_modifies_audio_positions():
    weights = {"ffns.0.gate_up.weight": torch.ones(2, 1), "ffns.0.down.weight": torch.ones(1, 1)}
    layer = _DualFFN(torch.nn.Identity(), weights, 0, start=2)
    result = layer(torch.ones(1, 5, 1)).flatten()
    assert result[[0, 1, 4]].tolist() == [1, 1, 1]
    assert result[2] == result[3] > 1
    assert layer(torch.ones(1, 1, 1)).item() == 1


def test_rush_pairs_encoder_frames_and_zeros_absent_playback():
    model = Rush.__new__(Rush)
    model.device, model.dtype = "cpu", torch.float32

    def extract(wav, **kwargs):
        assert len(wav) == 2 * TICK and kwargs["sampling_rate"] == 16000
        return SimpleNamespace(input_features=torch.zeros(1, 128, 32))

    model.extractor = extract
    model.encoder = lambda *a, **kw: SimpleNamespace(last_hidden_state=torch.ones(3, 896))
    model.project = torch.nn.Identity()
    out = model._features(np.zeros(TICK + 1, np.float32))
    assert out.shape == (2, 3584)
    assert out[1, :896].sum() == 896 and not out[1, 896:].any()
    assert not out[:, 1792:].any()


def test_rush_skips_control_tokens_and_streams_until_eot():
    model = Rush.__new__(Rush)
    model.tokenizer = Tokenizer(models.WordLevel({"你": 0, "好": 1}))
    model.tokenizer.decoder = decoders.Fuse()
    model.prefix = torch.tensor([0, 1])
    model.emb = torch.nn.Embedding(EOT + 25, 3)
    with torch.no_grad():
        model.emb.weight.zero_()
        model.emb.weight[[0, 1, EOT]] = torch.eye(3)
        model.emb.weight[SPEAK].fill_(5)
    model._features = lambda _: torch.ones(2, 3)

    def generate(inputs_embeds, past_key_values, use_cache):
        i = past_key_values or 0
        assert use_cache and inputs_embeds.shape == (1, 5 if i == 0 else 1, 3)
        return SimpleNamespace(last_hidden_state=torch.eye(3)[i].reshape(1, 1, 3), past_key_values=i + 1)

    model.lm = generate
    assert list(model.reply(np.zeros(TICK, np.float32))) == [("text", "你"), ("text", "好")]
