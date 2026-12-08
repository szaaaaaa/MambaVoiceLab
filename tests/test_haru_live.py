import numpy as np
import pytest

from inference import haru_live


def test_selected_microphone_feeds_haru(monkeypatch, tmp_path):
    calls = []
    mic_frame = np.arange(960, dtype=np.int16)

    class Audio:
        def __init__(self, **settings):
            assert settings["input_sample_rate"] == 48000

        def ensure_output_stream(self, *, output_device=None):
            return True

        def start_capture(self, capture, *, input_device):
            calls.append(input_device)
            capture(mic_frame, 0, -30)
            return True

        def close(self):
            calls.append("closed")

    class Dialogue:
        def __init__(self, *_args):
            pass

        def start(self):
            calls.append("dialogue started")

        def push(self, frame):
            assert frame is mic_frame
            return False

    monkeypatch.setattr(haru_live, "input_devices", lambda: {"Array": 1, "Headset": 7})
    monkeypatch.setattr(haru_live, "LocalAudioDaemon", Audio)
    monkeypatch.setattr(haru_live, "HaruDialogue", Dialogue)

    haru_live.run(tmp_path / "speech.dll", tmp_path / "haru.gguf", "Headset")
    assert calls == ["dialogue started", 7, "closed"]

    with pytest.raises(RuntimeError, match="找不到麦克风"):
        haru_live.run(tmp_path / "speech.dll", tmp_path / "haru.gguf", "Disconnected")
    assert calls == ["dialogue started", 7, "closed"]
