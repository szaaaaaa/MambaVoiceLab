import pytest

from evaluation.turn_taking.resume_shadow import candidate, collision, decide, replay


def test_semantic_stability_and_shadow_only():
    prefix = "今天我们把这个声音问题都处理完了，然后"
    assert candidate(prefix, prefix) == "ack"
    assert candidate("之前的版本", prefix) is None
    assert candidate(prefix, "先让我说完，" + prefix) is None
    assert not any(decide("clarify", {"ack": 260}, 0.1).values())


def test_risk_veto_and_clip_end():
    lengths = {"check": 312}
    assert decide("check", lengths, .5) == {"listener": True, "with_veto": False}
    assert all(decide("check", lengths, .49).values())
    assert collision("check", True, lengths, 310)
    assert not collision("check", True, lengths, 312)
    assert not collision("check", True, lengths, None)
    assert not collision(None, False, lengths, 10)



def test_replay_rejects_changed_source_and_existing_output(tmp_path):
    from evaluation.turn_taking.resume_probe import MANIFEST

    split = tmp_path / MANIFEST
    split.parent.mkdir(parents=True)
    split.write_text("changed")
    output = tmp_path / "native"
    with pytest.raises(ValueError, match="Source split changed"):
        replay(tmp_path, tmp_path, output)
    with pytest.raises(FileExistsError):
        replay(tmp_path, tmp_path, output)
