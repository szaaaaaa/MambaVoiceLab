import numpy as np
import pytest

from evaluation.end_to_end import layer_probe as probe


def test_old_output_and_orphan_features_block_reuse(tmp_path, monkeypatch):
    monkeypatch.setattr(probe, "FEATURES", tmp_path / "features")
    run = tmp_path / "old"
    run.mkdir()
    with pytest.raises(FileExistsError):
        probe.run_probe("scan", run)
    (probe.FEATURES / "other").mkdir(parents=True)
    with pytest.raises(FileExistsError):
        probe.run_probe("matched", tmp_path / "other")


def test_cached_checks_digest_before_loading(tmp_path, monkeypatch):
    monkeypatch.setattr(probe, "FEATURES", tmp_path)
    path = tmp_path / "run"
    path.mkdir()
    array = path / "rush.npy"
    np.save(array, [1.0])
    probe.write(path / "rush.json", dict(sha256=probe.sha256(array)))
    assert probe.cached(path, "rush").tolist() == [1.0]
    np.save(array, [0.0])
    with pytest.raises(ValueError, match="digest"):
        probe.cached(path, "rush")


def test_candidate_must_come_from_scan_summary(tmp_path, monkeypatch):
    split = tmp_path / "split.jsonl"
    probe.lines(split, [{"sample_id": "sentinel"}])
    monkeypatch.setattr(probe, "parent_data", lambda parent, matched: (probe.read_rows(split), 7))
    cfg = dict(part="matched", parent="scan", split=str(split), candidate=7)
    probe.verify_inputs(cfg)
    with pytest.raises(ValueError, match="candidate"):
        probe.verify_inputs(dict(cfg, candidate=12))
