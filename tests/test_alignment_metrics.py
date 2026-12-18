import numpy as np
import pytest

from evaluation.end_to_end.alignment_metrics import centered, evaluate, paired_delta, ranks
from evaluation.end_to_end.qwen_alignment import execute


def diagnostic():
    rng = np.random.default_rng(17)
    rows = []
    for split, speaker, count in (("fit", "a", 40), ("probe", "b", 12), ("probe", "c", 12)):
        for i in range(count):
            rows.append(
                dict(split=split, speaker=speaker, group_id=str(i), keyword=str(i % 2), sample_id=f"{speaker}{i}")
            )
    data = rng.standard_normal((52, 6))
    data = np.concatenate([data, data[-12:]])
    features = {f"{kind}_{layer}": data.copy() for kind in ("text", "base", "rush") for layer in ("in", "mid", "last")}
    features["asr"] = data[:, :4]
    for layer in ("in", "mid", "last"):
        features[f"tts_{layer}"] = -data
    return rows, features


def test_alignment_and_pairing():
    rows, features = diagnostic()
    stats, samples = evaluate(rows, features)
    arms = stats["arms"]
    assert arms["adapter"]["hits"] == 24
    assert arms["direct"]["hits"] == 0
    assert arms["mapped"]["hits"] == 12 > arms["mapped"]["shuffle_p95_hits"]
    assert stats["comparisons"]["mapped"]["ci95_pp"] == [100, 100]
    assert arms["chain_rush"]["by_voice"] == [12, 12]
    assert len({(x["sample_id"], x["arm"], x["repeat"]) for x in samples}) == len(samples)
    assert len(samples) == sum(a["total"] for a in arms.values())


def test_no_probe_leak_or_tie_win():
    x = np.arange(36).reshape(6, 6).astype(float)
    ref = centered(x, 4)
    x[4:] += 400
    np.testing.assert_array_equal(ref[:4], centered(x, 4)[:4])
    assert ranks(np.ones((2, 2)), np.array([0, 1])).tolist() == [2, 2]
    with pytest.raises(ValueError):
        centered(np.ones((5, 4)), 3)
    assert paired_delta(np.zeros((2, 6)), np.ones((2, 6)))["ci95_pp"] is None


def test_fail_closed_on_mismatched_conditions(tmp_path):
    rows, features = diagnostic()
    features["text_last"][-1] += 1
    with pytest.raises(ValueError, match="changed across voices"):
        evaluate(rows, features)
    rows, features = diagnostic()
    features["base_in"][0] *= -1
    with pytest.raises(ValueError, match="Projector mismatch"):
        evaluate(rows, features)
    with pytest.raises(FileExistsError):
        execute(tmp_path)
