import numpy as np
import pytest

from evaluation.asr.qwen_pause_probe import pause_pair, probe_scores


def test_pause_pair_preserves_speech_and_excludes_future():
    x = np.arange(40000, dtype=np.float32) + 1
    short, long = pause_pair(x)
    assert short.shape == long.shape == (25600,)
    np.testing.assert_array_equal(short[short != 0], long[long != 0])
    np.testing.assert_array_equal(short[-5120:], x[20000:25120])
    np.testing.assert_array_equal(short[-5120:], long[-5120:])
    assert np.count_nonzero(short[-8320:-5120]) == np.count_nonzero(long[-17920:-5120]) == 0
    unpadded, same_long = pause_pair(x, pad=False)
    np.testing.assert_array_equal(same_long, long)
    np.testing.assert_array_equal(unpadded[9600:], short[9600:])
    np.testing.assert_array_equal(unpadded[:9600], x[2720:12320])
    x[25120:] = -1
    np.testing.assert_array_equal(pause_pair(x), [short, long])


def test_probe_controls_and_invalid_inputs():
    x = np.tile(np.array([[0.0], [1.0]]), (4, 1, 1))
    assert probe_scores(x, 2) == {"accuracy": 1.0, "swapped": 0.5, "sentence_ci95": [1.0, 1.0]}
    assert probe_scores(np.zeros_like(x), 2)["accuracy"] == 0.5
    for n in (0, 1, 4):
        with pytest.raises(ValueError):
            probe_scores(x, n)
    for bad in (np.ones(8000), np.zeros(20000), np.ones((20000, 2))):
        with pytest.raises(ValueError):
            pause_pair(bad)
