import numpy as np
import pytest

from evaluation.turn_taking.resume_probe import HOP, RATE, acoustic, keywords, pause, pitch_hz, predict, summarize


def signal(delay):
    pcm = np.zeros(252 * HOP, np.int16)
    pcm[:200 * HOP] = 4000
    pcm[(218 + delay) * HOP:] = 1000
    return pcm


def test_prefix_and_timing_boundaries():
    immediate, quiet = signal(0), signal(32)
    assert pause(immediate) == (218, 0)
    assert pause(signal(31)) == (218, 31)
    assert pause(quiet) == (218, 32)
    assert pause(immediate[:-1]) == (218, None)
    assert pause(np.zeros_like(immediate)) is None
    assert acoustic(immediate[:218 * HOP]) == acoustic(quiet[:218 * HOP])
    quiet[220 * HOP:222 * HOP] = 1000
    assert pause(quiet) == (218, 32)  # Two frames do not qualify.
    with pytest.raises(ValueError):
        acoustic(immediate[:217 * HOP])


def test_pitch_and_word_controls():
    t = np.arange(640) / RATE
    assert pitch_hz(np.zeros(640)) == 0
    for f in (100, 200, 320):
        assert pitch_hz(np.sin(2 * np.pi * f * t)) == pytest.approx(f, abs=2)
    assert keywords("今天，然后。") == [1, 0, 0]
    assert keywords("嗯……") == [0, 1, 0]
    assert keywords("这样吗？") == [0, 0, 1]
    assert keywords("然后再做") == keywords("") == [0, 0, 0]


def test_score_stays_out_of_speaker_fold():
    rows = [dict(group_id=g, resume_ms=50 if i else None, level=[i], tempo=[i], pitch=[i], words=[i])
            for g in range(4) for i in (0, 1)]
    y, groups, scores = predict(rows)
    result = summarize(y, groups, scores)
    assert result["results"]["A"]["auc"] == .5
    assert result["results"]["E"]["auc"] == 1.
    assert result["results"]["E"]["vs_energy"]["ci"] is None
    assert not result["passed"]
    rows[0]["resume_ms"] = 0
    np.testing.assert_allclose(predict(rows)[2]["E"][:2], scores["E"][:2])
