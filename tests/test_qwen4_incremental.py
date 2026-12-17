import numpy as np

from evaluation.tts import qwen4_incremental as probe


def test_paced_tail_releases_eos_with_last_token(monkeypatch):
    now = [10.0]

    def advance(seconds):
        assert seconds > 0
        now[0] += seconds

    monkeypatch.setattr(probe, "time", type("Clock", (), {"sleep": advance, "perf_counter": lambda: now[0]}))
    vectors = np.arange(4).reshape(1, 4, 1)
    paced = probe.PacedTail(vectors, now[0], 0.125)
    for i, deadline in enumerate([10.125, 10.250, 10.375, 10.375]):
        assert paced[:, i:i+1, :].item() == i
        assert now[0] == deadline
    now[0] = 11.0
    assert paced[:, 2:3, :].item() == 2
    assert now[0] == 11.0
