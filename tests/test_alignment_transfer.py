import numpy as np
import pytest

from evaluation.end_to_end import alignment_transfer as t


def test_transfer_scores_one_query_per_recording(tmp_path, monkeypatch):
    split = tmp_path / "manifest.jsonl"
    monkeypatch.setattr(t, "SPLIT", split)
    t.v1.lines(split, [{"id": str(i), "speaker_id": i // 8} for i in range(24)])
    rng = np.random.default_rng(1217)
    fit, run = tmp_path / "fit", tmp_path / "probe"
    for folder, n in ((fit, 100), (run, 24)):
        folder.mkdir()
        features = rng.normal(size=(n, 10))
        for stage in ("rush", "tts"):
            path = folder / f"{stage}.npz"
            keys = (
                ("tts_in",)
                if stage == "tts"
                else ("base_mid", "base_last", "rush_last", "text_mid", "text_last", "rush_in", "base_in")
            )
            np.savez(
                path, ids=[str(i) for i in range(n)], **{k: features if stage == "rush" else -features for k in keys}
            )
            t.v1.write(folder / f"{stage}.json", dict(features=str(path), sha256=t.sha256(path)))
    summary, samples = t.score(run, fit)
    assert len(samples) == 24 * 8
    assert summary["arms"]["audio_fit"]["by_speaker"] == [8, 8, 8]
    assert summary["comparisons"]["mapped"]["fixed"] == 24
    assert summary["comparisons"]["audio_fit"]["ci95_pp"] is None
    (run / "tts.npz").write_bytes(b"broken")
    with pytest.raises(ValueError, match="digest"):
        t.score(run, fit)


def test_transfer_never_uses_acceptance_split(monkeypatch):
    monkeypatch.setattr(t, "read_rows", lambda _: [dict(source_split="test")])
    monkeypatch.setattr(t, "verify_ascend", lambda *_: None)
    with pytest.raises(ValueError, match="validation"):
        t.select()
