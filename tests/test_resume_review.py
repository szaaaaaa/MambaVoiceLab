from evaluation.turn_taking.resume_review import versions


def test_yield_uses_one_frame_and_omits_identical_versions():
    baseline = [("quiet", 0), ("full", 260.875)]
    for onset in (None, 260, 300):
        assert list(versions({"resume_ms": onset}, 260.875)) == baseline
    assert list(versions({"resume_ms": 20}, 260.875)) == baseline + [("yield", 40)]
    assert list(versions({"resume_ms": 0}, 260.875)) == baseline + [("yield", 20)]
