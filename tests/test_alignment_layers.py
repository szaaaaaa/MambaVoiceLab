from types import SimpleNamespace

import numpy as np
import pytest
import torch

from evaluation.asr import alignment_layers as sweep


def fake_model():
    return SimpleNamespace(prefix=[0, 1], lm=SimpleNamespace(layers=[torch.nn.Identity() for _ in range(24)]))


def test_layer_order_body_pooling_and_norm(monkeypatch):
    model = fake_model()

    def probe(model, text, audio):
        refs = {}
        for index, name in enumerate(("text", "base", "rush")):
            offset = 50 * index
            for depth, layer in enumerate(model.lm.layers, 1):
                value = offset + depth
                states = torch.tensor([900, 900, value - 1, value + 1, 900], dtype=torch.bfloat16)
                layer(states.view(1, -1, 1).expand(1, -1, 1024))
            refs[name + "_mid"] = np.full(1024, offset + 12, dtype=np.float32)
            refs[name + "_last"] = np.full(1024, -offset - 24, dtype=np.float32)
        return refs

    monkeypatch.setattr(sweep.rush_alignment, "extract", probe)
    values = sweep.extract(model, "正文", np.empty(0))
    assert values.shape == (3, 25, 1024) and values.dtype == np.float32
    np.testing.assert_array_equal(values[:, :24, 0], np.arange(1, 25) + np.arange(3)[:, None] * 50)
    np.testing.assert_array_equal(values[:, 24, -1], [-24, -74, -124])
    assert not any(layer._forward_hooks for layer in model.lm.layers)


@pytest.mark.parametrize("fault", ["missing", "bad_width", "nan", "mid", "exception"])
def test_layer_sweep_rejects_invalid_capture_and_removes_hooks(monkeypatch, fault):
    model = fake_model()

    def probe(model, text, audio):
        states = torch.zeros(1, 4, 1023 if fault == "bad_width" else 1024)
        for _ in range(2 if fault == "missing" else 3):
            for i, layer in enumerate(model.lm.layers):
                layer(states + float("nan") if i == 5 and fault == "nan" else states)
                if fault == "exception":
                    raise RuntimeError("forward failed")
        refs = {f"{b}_{k}": np.zeros(1024, dtype=np.float32) for b in sweep.BRANCHES for k in ("mid", "last")}
        if fault == "mid":
            refs["base_mid"][0] = 1
        return refs

    monkeypatch.setattr(sweep.rush_alignment, "extract", probe)
    with pytest.raises(RuntimeError if fault == "exception" else ValueError):
        sweep.extract(model, "正文", np.empty(0))
    assert not any(layer._forward_hooks for layer in model.lm.layers)
