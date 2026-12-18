import numpy as np
import pytest

from evaluation.end_to_end import layer_metrics as metrics


def synthetic(monkeypatch, voices):
    monkeypatch.setattr(metrics, "WIDTH", 24)
    rows = [dict(sample_id=f"a{i}", group_id=f"fit{i}", text=f"fit{i}", speaker="a") for i in range(100)]
    rows.extend(
        dict(sample_id=f"{s}-{i}", group_id=str(i), text=f"query{i}", speaker=str(s))
        for s in range(voices)
        for i in range(24)
    )
    targets = np.eye(24)[np.r_[np.arange(100) % 24, np.tile(np.arange(24), voices)]]
    features = np.tile(targets[:, None, None, :], (1, 3, 25, 1))
    features[:, 2] *= -1  # Only the audio-trained map can undo the sign change.
    return rows, features, targets


def test_scan_prioritizes_worst_voice_and_excludes_final(monkeypatch):
    rows, x, tts = synthetic(monkeypatch, 2)
    x[100:, 2, :24] *= -1
    x[100:139, 2, 4] *= -1  # 24 + 15 beats 18 + 18 on total alone.
    for layer in (6, 8):
        for start in (100, 124):
            x[start : start + 18, 2, layer - 1] *= -1
    summary, samples = metrics.evaluate(rows, x, tts)
    assert summary["candidate"] == 6
    arms = summary["arms"]
    assert arms["6_audio_fit"]["by_voice"] == [18, 18]
    assert arms["final_audio_fit"]["hits"] == arms["final_base_fit"]["hits"] == 48
    assert arms["final_text_fit"]["hits"] == arms["final_adapter"]["hits"] == 0
    assert all(a["shuffle_p95_hits"] is None for a in arms.values())
    assert len(samples) == len({(s["sample_id"], s["arm"], s["repeat"]) for s in samples}) == 48 * 25 * 5


@pytest.mark.parametrize(("layer", "bad", "expected"), [(12, 24, "保留"), (5, 4, "退化"), (24, None, "证据不足")])
def test_confirmation_never_reselects(monkeypatch, layer, bad, expected):
    rows, x, tts = synthetic(monkeypatch, 4)
    if bad is not None:
        x[100:, 2, bad] *= -1
    summary, samples = metrics.evaluate(rows, x, tts, layer)
    assert summary["candidate"] == layer and summary["decision"] == expected
    assert len(samples) == 96 * len({12, 24, "final", layer}) * 5
    assert summary["comparisons"][f"{layer}_audio_fit"]["baseline"] == "final_audio_fit"
    for name, arm in summary["arms"].items():
        assert (arm["shuffle_p95_hits"] is not None) == name.endswith("_audio_fit")


def test_no_promotion_if_one_speaker_loses(monkeypatch):
    rows, x, tts = synthetic(monkeypatch, 4)
    x[100:172, 2, 24] *= -1
    x[172, 2, 11] *= -1
    summary, _ = metrics.evaluate(rows, x, tts, 12)
    assert summary["comparisons"]["12_audio_fit"]["ci95_pp"][0] > 0
    assert summary["decision"] == "证据不足"


def test_changed_targets_missing_features_and_invalid_lock_fail_closed(monkeypatch):
    rows, x, tts = synthetic(monkeypatch, 4)
    with pytest.raises(ValueError, match="layer"):
        metrics.evaluate(rows, x, tts, 25)
    with pytest.raises(ValueError, match="shape"):
        metrics.evaluate(rows, x[:, :, :-1], tts, 12)
    with pytest.raises(ValueError, match="order"):
        metrics.evaluate(rows[:-2] + rows[-2:][::-1], x, tts, 12)
    tts[-1] = tts[-2]
    with pytest.raises(ValueError, match="target"):
        metrics.evaluate(rows, x, tts, 12)
    x[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        metrics.evaluate(rows, x, tts, 12)
