from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from evaluation.asr import build_public_corpus
from evaluation.asr.build_qwen3_corpus import cases, sha256, verify
from evaluation.asr.mixed_metrics import (
    mixed_scores,
    mixed_tokens,
    paired_mer,
    paired_technical_recall,
    summarize_mixed,
)
from evaluation.asr.qwen3_benchmark import compare, keyword_scores, summary


def test_frozen_corpus_rejects_changed_audio(tmp_path: Path):
    samples = list(cases())
    assert len({r["text"] for r in samples}) == 100
    assert len({r["id"] for r in samples}) == 300
    case = samples[0]
    wav = tmp_path / (case["id"] + ".wav")
    sf.write(wav, np.ones(512) * 0.1, 16000)
    row = dict(case, wav=wav.name, samples=512, sha256=sha256(wav))
    verify(tmp_path, [row], complete=False)
    with pytest.raises(ValueError, match="number"):
        verify(tmp_path, [row])
    sf.write(wav, np.ones(512) * 0.2, 16000)
    with pytest.raises(ValueError, match="content changed"):
        verify(tmp_path, [row], complete=False)


def test_scores_use_word_boundaries_and_keep_failures():
    common = dict(samples=16000, decode_ms=50, error=None)
    rows = [
        dict(common, category="en", text="Read it again.", hypothesis="read again"),
        dict(common, category="mixed", text="讲讲 encoder", hypothesis="讲讲 encoderX"),
        dict(common, category="command", text="停下", hypothesis="停下。"),
        dict(common, category="command", text="继续", hypothesis="", error="failure", decode_ms=None),
    ]
    scores = summary(rows)
    assert scores["english_wer"] == pytest.approx(1 / 3, abs=1e-5)
    assert scores["term_hits"] == 0 and scores["term_total"] == 1
    assert scores["command_accuracy"] == 0.5 and scores["failed"] == 1
    assert scores["rtf"] == 0.05


def test_pair_only_identical_corpora():
    row = dict(id="001", text="停下", hypothesis="停下", error=None)
    before = dict(
        engine="base",
        commit="abc",
        asr_source_sha256="source",
        corpus_sha256="frozen",
        protocol="v1",
        rows=[row],
        summary={"zh_mixed_cer": 0.0},
    )
    after = dict(before, rows=[dict(row, hypothesis="停")], summary={"zh_mixed_cer": 0.5})
    change = compare(before, after)
    assert change["delta"]["zh_mixed_cer"] == 0.5
    assert change["changes"][0]["id"] == "001"
    with pytest.raises(ValueError, match="corpus_sha256"):
        compare(before, dict(after, corpus_sha256="other"))


def test_public_corpus_checks_quotas_and_audio(tmp_path, monkeypatch):
    monkeypatch.setattr(build_public_corpus, "verify", lambda directory, rows: None)
    monkeypatch.setattr(build_public_corpus, "QUOTAS", {"librispeech": 1})
    dataset = build_public_corpus.DATASETS["librispeech"]
    wav = tmp_path / "librispeech-42.wav"
    sf.write(wav, np.ones(512) * 0.1, 16000)
    row = dict(
        id=wav.stem,
        wav=wav.name,
        samples=512,
        sha256=sha256(wav),
        text="A test phrase.",
        source="librispeech",
        source_id="42",
        source_revision=dataset.revision,
        language="English",
    )
    build_public_corpus.verify_benchmark_corpus(tmp_path, [row])
    with pytest.raises(ValueError, match="duplicate sample IDs"):
        build_public_corpus.verify_benchmark_corpus(tmp_path, [row, row])
    sf.write(wav, np.ones(512) * 0.2, 16000)
    with pytest.raises(ValueError, match="content changed"):
        build_public_corpus.verify_benchmark_corpus(tmp_path, [row])


def test_technical_suite_pairs_targets_by_prompt():
    suite = list(cases(technical=True))
    assert len({row["text"] for row in suite}) == 24
    assert len({row["id"] for row in suite}) == 72
    assert {item["keyword"] for item in suite} >= {"encoder", "transformer", "database"}
    rows = [dict(row, hypothesis="先检查 databases", error=None) for row in suite if row["keyword"] == "database"][:3]
    candidate = [dict(row, hypothesis="先检查 Database") for row in rows]
    base = dict(engine="a", commit="abc", asr_source_sha256="sha", corpus_sha256="frozen", protocol="test", summary={})
    change = compare(dict(base, rows=rows), dict(base, rows=candidate))["keywords"]
    assert keyword_scores(rows)["database"] == {"hits": 0, "total": 3}
    assert change["candidate"]["database"] == {"hits": 3, "total": 3}
    assert change["gained_sample_ids"] == [row["id"] for row in rows]
    assert change["lost_sample_ids"] == []
    assert change["prompt_count"] == 1
    assert change["recall_delta_ci95"] == [1.0, 1.0]


def test_mixed_metrics_count_repeated_terms_and_negative_false_positives():
    rows = [
        dict(id="a", category="mixed", keyword="encoder", text="比較 encoder 和 decoder", hypothesis="比较 decoder"),
        dict(id="b", category="mixed", keyword="encoder", text="用 encoder 再用 encoder", hypothesis="用 encoder 再用"),
        dict(id="c", category="zh", text="看输出", hypothesis="看 encoder"),
    ]
    scores = mixed_scores(rows)
    summary = summarize_mixed(scores)
    assert mixed_tokens("輸出 ＣＵＤＡ 12.8") == ["输", "出", "cuda", "12.8"]
    assert summary["technical_correct"] == 2
    assert summary["technical_reference"] == 4
    assert summary["technical_false_positives"] == 1
    assert summary["negative_false_positive_rate"] == 1
    perfect = mixed_scores([dict(row, hypothesis=row["text"]) for row in rows])
    assert paired_mer(scores, perfect)["delta"] == -summary["mer"]
    assert paired_technical_recall(scores, perfect) == {"delta": 0.5, "groups": 2, "ci95": [0.5, 0.5]}
