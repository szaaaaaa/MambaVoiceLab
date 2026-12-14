from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from inference.experiments import edgein


def test_edgein_requires_complete_reviewed_source(tmp_path, monkeypatch):
    model = tmp_path / "EdgeIn"
    model.mkdir()
    monkeypatch.setattr(edgein, "MODEL", model)
    monkeypatch.setattr(edgein, "REVIEW", tmp_path / "EdgeIn.reviewed.sha256")
    with pytest.raises(FileNotFoundError, match="config.json"):
        edgein.EdgeIn()
    for name in ("config.json", "processing_edgeinstant.py", "modeling_edgeinstant.py",
                 "model.safetensors.index.json", *(f"model-{i:05}-of-00003.safetensors" for i in range(1, 4))):
        (model / name).write_bytes(b"test")
    with pytest.raises(RuntimeError, match="未审阅"):
        edgein.EdgeIn()
    edgein.REVIEW.write_text(edgein._fingerprint(), encoding="ascii")
    edgein._check_review()
    (model / "generation.py").write_bytes(b"new code")
    with pytest.raises(RuntimeError, match="已变更"):
        edgein.EdgeIn()


@pytest.mark.parametrize("audio", [
    np.zeros(0, np.float32), np.zeros(480001, np.float32), np.zeros((2, 2), np.float32),
    np.zeros(16), np.array([np.nan], np.float32), np.array([-1.01], np.float32),
])
def test_edgein_bad_input(audio):
    with pytest.raises(ValueError):
        list(object.__new__(edgein.EdgeIn).reply(audio))


def test_edgein_stream_events_without_downloading_weights():
    torch = pytest.importorskip("torch")
    runner = object.__new__(edgein.EdgeIn)
    runner.processor = Mock()
    runner.processor.return_value.to.return_value = {}
    runner.processor.decode.side_effect = ["\ufffd", "你", "你好"]
    runner.model = SimpleNamespace(stream_generate=lambda: iter([
        {"type": "text", "token_id": 10}, {"type": "text", "token_id": 20},
        {"type": "audio", "audio": torch.tensor([[1.2, 0.5, -0.5]])},
        {"type": "text", "token_id": 30}, {"type": "done"},
    ]))
    audio = np.zeros(480000, np.float32)
    first, chunk, last = runner.reply(audio)
    runner.processor.assert_called_once_with(audio=audio, sampling_rate=16000)
    assert (first, last) == (("text", "你"), ("text", "好"))
    assert chunk[0] == "audio" and chunk[1].dtype == np.float32 and runner.sample_rate == 24000
    np.testing.assert_array_equal(chunk[1], [1, 0.5, -0.5])
