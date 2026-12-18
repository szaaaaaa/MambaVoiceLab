import hashlib
import wave
from io import BytesIO

import pytest

from evaluation.asr.build_thchs_alignment import SPEAKERS, check_wav, digest, select


def test_same_sentences_in_four_blocks_excluding_overlaps():
    texts = [f"第 {n} 句" for n in range(27)] + ["第 ０ 句！"]
    metadata = [
        {"file_name": f"audio/{s}_{i}.wav", "text": text}
        for i, text in enumerate(texts)
        for s in SPEAKERS
        if (s, i) != ("D4", 1)
    ]
    hashes = {r["file_name"]: digest(r["file_name"].encode()) for r in metadata}
    used = [{"text": "第２句。", "sha256": "prior"}]
    rows = select(reversed(metadata), hashes, used)
    ordered = sorted(range(3, 27), key=lambda n: hashlib.sha256(f"E13:第{n}句".encode()).digest())
    assert [r["sample_id"] for r in rows] == [f"{s}_{n}" for s in SPEAKERS for n in ordered]
    assert [r["text"] for r in rows] == [f"第{n}句" for n in ordered] * 4
    assert [r["group_id"] for r in rows] == [f"thchs30-{n}" for n in ordered] * 4
    used[0]["sha256"] = rows[0]["sha256"]
    with pytest.raises(ValueError, match="unique"):
        select(metadata, hashes, used)


@pytest.mark.parametrize("rate,n", [(16000, 1), (8000, 1), (16000, 0), (16000, 480001)])
def test_wav_checks(rate, n):
    out = BytesIO()
    with wave.open(out, "wb") as f:
        f.setparams((1, 2, rate, 0, "NONE", "PCM"))
        f.writeframes(b"\x01\x00" * n)
    data = out.getvalue()
    row = {"sample_id": "test", "sha256": digest(data)}
    if rate == 16000 and n == 1:
        check_wav(data, row)
        with pytest.raises(ValueError, match="SHA-256"):
            check_wav(data + b"x", row)
    else:
        with pytest.raises(ValueError, match="format or duration"):
            check_wav(data, row)
