import json
import sys
import wave
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest

from training import prepare_alignment_speech as speech

SHARD = next(iter(speech.SHARDS))


def clip(i, text, *, language="zh", frames=8000, rate=16000, speaker=1):
    buffer = BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", "PCM"))
        wav.writeframes(i.to_bytes(2, "little") * frames)
    return dict(
        id=f"{i:05}",
        original_speaker_id=speaker,
        session_id=2,
        language=language,
        audio={"bytes": buffer.getvalue()},
        transcription=text,
    )


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fake = SimpleNamespace(
        key=lambda t: t.casefold().replace(" ", ""),
        family=lambda t: t,
        target_keys=lambda: {"拟合句"},
        protected_texts=lambda: {"回归句"},
    )
    monkeypatch.setitem(sys.modules, "training.alignment_corpus", fake)
    old = clip(9, "旧句")
    path = Path("prior.wav")
    path.write_bytes(old["audio"]["bytes"])
    prior = dict(
        id="ascend-train-00009",
        source_revision=speech.REVISION,
        source_split="train",
        source_shard=SHARD,
        path=str(path),
        samples=8000,
        text="旧句",
        sha256=speech.sha256(path),
        speaker_id=1,
        session_id=2,
    )
    monkeypatch.setattr(speech, "prior_rows", lambda: {prior["id"]: prior})
    examples = [
        clip(1, "旧 句"),
        clip(2, "新句"),
        clip(3, "中文ASR", language="mixed"),
        clip(4, "拟合句"),
        clip(5, "回归句"),
        clip(6, "含有[UNK]"),
        clip(7, "短句", frames=7999),
        clip(8, "嗯"),
        old,
        clip(10, "English", language="en"),
        clip(11, "验收句"),
        clip(12, "验收音频"),
    ]
    blocked = speech.candidate(SHARD, examples[-1], {})
    monkeypatch.setattr(speech, "read_rows", lambda _: [dict(text="验收句", sha256=blocked["sha256"])])
    monkeypatch.setattr(speech, "verify_ascend", lambda *_: None)
    monkeypatch.setattr(speech, "records", lambda: ((SHARD, row) for row in examples))
    return examples


def test_train_only_and_reuse_verified_audio(inputs):
    rows = speech.build()
    assert [r["text"] for r in rows] == ["旧句", "新句", "中文ASR"]
    assert rows[0]["wav"] == "prior.wav"
    assert rows[0]["session_id"] == "ascend-speaker-1-session-2"
    assert len(list(speech.AUDIO.glob("*.wav"))) == 2
    assert speech.verify() == rows
    snapshot = json.loads(speech.SNAPSHOT.read_bytes())
    assert snapshot["reused"] == 1
    assert snapshot["excluded"] == {
        "other_language": 1,
        "unknown_or_no_chinese": 1,
        "duration_or_length": 2,
        "protected_audio": 1,
        "protected_text": 3,
        "duplicate_train": 1,
    }
    speech.MANIFEST.write_bytes(b"changed")
    with pytest.raises(ValueError, match="manifest"):
        speech.build()
    assert speech.MANIFEST.read_bytes() == b"changed"


def test_reject_changed_audio_and_missing_prior(inputs):
    rows = speech.build()
    Path(rows[1]["wav"]).write_bytes(b"damaged")
    with pytest.raises(ValueError, match="audio"):
        speech.verify()
    Path(rows[0]["wav"]).write_bytes(b"damaged")
    with pytest.raises(ValueError, match="Prior WAV"):
        speech.verify()


def test_invalid_source_or_format():
    for shard, item in [
        ("test-00000-of-00001.parquet", clip(1, "样例")),
        (SHARD, clip(1, "样例", speaker=7)),
        (SHARD, clip(1, "样例", speaker=17)),
        (SHARD, clip(1, "样例", rate=8000)),
        (SHARD, clip(0, "样例")),
    ]:
        with pytest.raises(ValueError):
            speech.candidate(shard, item, {})
