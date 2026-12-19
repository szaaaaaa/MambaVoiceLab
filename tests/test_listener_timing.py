import numpy as np
import pytest

from evaluation.interruption.listener_timing import SPM, decide, frames, score

WRONG = "每天100块，按30天算，一个月3万，那我就按这个数"
PREFIX = np.ones(320 * 150, dtype=np.int16)
CLIPS = {"check": np.ones(300 * SPM)}


def test_check_needs_two_real_updates_and_yields_to_correction():
    updates = {2400: WRONG, 2720: WRONG + "算全年"}
    assert decide(frames(PREFIX, 0, updates), False) == (None, None, None)
    assert decide(frames(PREFIX, 0, updates), True) == ("check", 2740, None)
    updates[2800] = WRONG + "不对"
    assert decide(frames(PREFIX, 0, updates), True) == ("check", 2740, 2820)
    for second in (None, WRONG.replace("100", "200"), WRONG.replace("3万", "3千")):
        assert decide(frames(PREFIX, 0, {2400: WRONG, 2720: second}), True)[0] is None


@pytest.mark.parametrize(("gap", "played"), [(160, 0), (180, 20), (320, 160), (500, 300)])
def test_resume_first_frame_and_no_future_hypothesis(gap, played):
    updates = {2500: WRONG, 2980: WRONG, 3000 + gap: "不对"}
    event = decide(frames(PREFIX, gap, updates), False)
    result = score(event, CLIPS, 3000, gap)
    assert result["played_ms"] == played
    assert result["residual_ms"] == (20 if 0 < played < 300 else 0)
    assert result["complete"] == (played == 300)


def test_overlap_distinguishes_continuous_voice_from_resume():
    assert score(("check", 2800, None), CLIPS, 3000, 0)["overlap_ms"] == 300
    assert score(("check", 2800, None), CLIPS, 3000, 120)["overlap_ms"] == 200
    assert score(("check", 2800, None), CLIPS, 3000, 0)["residual_ms"] is None
