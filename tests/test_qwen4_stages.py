import json

import pytest

from evaluation.end_to_end.qwen4_stages import report, stages


def test_stages_only_credits_adopted_audio_and_excludes_cancelled_work():
    row = dict(
        id="a",
        complete=True,
        errors=[],
        failure=None,
        finals=["问题"],
        prepared=True,
        drafts=[[-400, -250, -200], [-100, 200, None]],
        token=200,
        prepare=[["回答", -220], ["回答", 420]],
        final=650,
        audio=820,
        spans=[dict(text="回答", at=660, begin=820, end=2800)],
    )
    result = stages([row, dict(row, id="b", prepared=False, audio=1020)])
    assert result["ms_p50_p95"]["first_request"] == [540, 648]
    assert result["ms_p50_p95"]["prompt_to_text"] == [300, 300]
    assert result["prepared"] == result["under_1s"] == 1
    for invalid in [dict(row, prepare=[]), dict(row, complete=False), dict(row, errors=["error"])]:
        with pytest.raises(ValueError):
            stages([invalid])


def test_comparison_pairs_only_identical_transcripts_and_spoken_text(tmp_path):
    path = tmp_path / "run.json"
    row = dict(
        id="a",
        complete=True,
        errors=[],
        failure=None,
        finals=["提问"],
        prepared=False,
        drafts=[[100, 240, None]],
        token=240,
        final=630,
        asked="提问",
        spoken="回答",
        audio=920,
        spans=[dict(text="回答", at=700, begin=920, end=1800)],
    )
    other = dict(row, id="b")
    path.write_text(json.dumps([row, row, dict(other, spoken="不同")]), encoding="utf-8")
    (tmp_path / "run-gpu.csv").write_text("start,1100,2\nend,3400,50\n", encoding="utf-8")
    (tmp_path / "run-ram.csv").write_text("rss_mib\n2400\n", encoding="utf-8")
    result = report(path, [row, other], [dict(row, audio=940), other])
    assert result["same_transcript"] == 2 and result["same_transcript_and_spoken"] == 1
    assert result["matched_faster"] == 1 and result["matched_median_delta_ms"] == -20
    assert result["gpu_delta_mib"] == 2300 and result["rss_mib"] == 2400
    with pytest.raises(ValueError, match="ordered replay"):
        report(path, [other, row], [other, row])
