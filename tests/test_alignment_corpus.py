import pytest

from evaluation.asr import alignment_corpus as corpus


@pytest.fixture
def sources(monkeypatch):
    hashes = {corpus.DEFAULT_CORPUS: corpus.FIT_SHA256, corpus.TECHNICAL_CORPUS: corpus.PROBE_SHA256}
    checked = []

    def read(path):
        technical = path.parent == corpus.TECHNICAL_CORPUS
        result = []
        for i in range(1, 25 if technical else 101):
            group = ("tech-" if technical else "") + f"{i:03}"
            for speaker in ("Vivian", "Ryan", "Uncle_Fu"):
                key = f"{group}-{speaker}"
                row = dict(id=key, speaker=speaker, text=group, wav=key + ".wav", sha256=key)
                if technical:
                    row["keyword"] = "encoder"
                result.append(row)
        return result

    monkeypatch.setattr(corpus, "sha256", lambda path: hashes[path.parent])
    monkeypatch.setattr(corpus, "read_rows", read)
    monkeypatch.setattr(
        corpus, "verify", lambda directory, entries, *, technical: checked.append((len(entries), technical))
    )
    return checked


def test_rows_verify_full_sources_before_filtering(sources):
    samples = corpus.rows()
    assert sources == [(300, False), (72, True)]
    assert samples[0]["keyword"] == ""
    assert samples[99]["sample_id"] == "100-Vivian"
    assert samples[100]["sample_id"] == "tech-001-Ryan"
    assert samples[124]["group_id"] == "tech-001"
    assert samples[-1]["keyword"] == "encoder"
    assert samples[-1]["wav"] == "data/eval_sets/asr/qwen3-asr-technical-v1/tech-024-Uncle_Fu.wav"


def test_reject_changed_manifest(monkeypatch):
    monkeypatch.setattr(corpus, "sha256", lambda path: "changed")
    with pytest.raises(ValueError, match="manifest changed"):
        corpus.rows()


def test_reject_incomplete_pairing(sources):
    with pytest.raises(ValueError, match="two sets of 24 probes"):
        corpus.validate(corpus.rows()[:-1])


@pytest.mark.parametrize(
    ("index", "field", "value", "error"),
    [
        (99, "text", "tech-001", "Duplicate text"),
        (0, "text", "002", "Duplicate text"),
        (100, "sha256", "001-Vivian", "Duplicate E12 audio"),
        (124, "group_id", "tech-002", "order"),
        (124, "speaker", "Ryan", "order"),
        (124, "text", "tech-002", "Probe targets differ"),
        (147, "keyword", "decoder", "Probe targets differ"),
    ],
)
def test_reject_unpaired_or_leaking_rows(sources, index, field, value, error):
    samples = corpus.rows()
    samples[index][field] = value
    with pytest.raises(ValueError, match=error):
        corpus.validate(samples)
