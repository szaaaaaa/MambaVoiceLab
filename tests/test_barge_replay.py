import numpy as np
import pytest

from evaluation.interruption.barge_replay import KEEP, decisions, decode, run


def trace(text, final):
    return dict(updates=[dict(text=text, at=640, speech=620)], final=final, duration=900, end=1520)


def test_partial_cancel_survives_revision():
    stop, resume, change, empty = decisions([
        trace("别说了", "嗯"), trace("嗯嗯", "嗯嗯"), trace("等一下", "等一下，换个说法"), trace("", ""),
    ])
    assert stop["final"]["action"] == KEEP
    assert stop["partial"]["at"] == 640
    assert resume["partial"]["action"] == KEEP
    assert change["partial"]["action"] == "interrupt_then_respond"
    assert change["partial"]["source"] == "lexical_cue"
    assert empty["partial"]["action"] == KEEP


def test_final_only_and_no_future_time():
    stop, later = decisions([trace("", "停"), trace("嗯", "先停一下")])
    assert stop["partial"] == stop["final"]
    assert later["partial"]["action"] == "stop"
    assert later["partial"]["at"] == 1520
    with pytest.raises(ValueError, match="update time"):
        decisions([dict(trace("", ""), end=200)])


def test_window_and_output_protection(tmp_path):
    with pytest.raises(ValueError, match="speech range"):
        decode(None, np.zeros(320), 20, 321)
    with pytest.raises(FileExistsError):
        run(tmp_path, tmp_path)


def test_existing_playback_rules_keep_followup():
    polite, task, ack = decisions([
        trace("可以停下吗", "可以停下吗"),
        trace("先停一下", "先停一下，重新解释这段"),
        trace("没错", "没错"),
    ], playback_rules=True)
    assert polite["partial"]["action"] == "stop"
    assert task["partial"]["action"] == "interrupt_then_respond"
    assert ack["partial"]["action"] == KEEP
