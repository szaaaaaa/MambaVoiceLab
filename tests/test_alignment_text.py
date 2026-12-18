import json

import pytest

from training import alignment_corpus as c


def test_dialogue_stream_chunks_and_first_reply(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "RAW", tmp_path)
    path = tmp_path / "zh_helpfulness.json"
    turn = "[Human]: 明天几点出发？<eoh> [MOSS]: 明天早上八点吧。<eoa>"
    items = [dict(id=i, plain_text=turn + " " + turn) for i in range(3)]
    path.write_text(json.dumps(items), encoding="ascii")
    assert list(c.dialogues(path, 7)) == items
    r = list(c.replies())[1]
    assert r["text"] == "明天早上八点吧。" and r["context"] == "明天几点出发？"
    path.write_bytes(path.read_bytes()[:-3])
    with pytest.raises(ValueError):
        list(c.dialogues(path))


def test_aishell_prosody_must_match(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "RAW", tmp_path)
    (tmp_path / "content.txt").write_text("SSB00030001.wav\t您 nin2 好 hao3\n", encoding="utf8")
    label = tmp_path / "label_train-set.txt"
    label.write_text("SSB00030001|nin2 hao3 $|您%好$", encoding="utf8")
    assert list(c.readings())[0]["text"] == "您好"
    label.write_text("SSB00030001|nin2 hao3 $|再见$", encoding="utf8")
    with pytest.raises(ValueError, match="Mismatched"):
        list(c.readings())


def test_duplicate_numbers_context_and_protected_text():
    sample = dict(group_id="s", source="moss")
    rows = [
        dict(sample, text=txt, sample_id=str(i))
        for i, txt in enumerate(
            [
                "今天下午3点见。",
                "今天下午４点见！",
                "今天下午３点见！",
                "測試資料已經上傳",
                "请拨打电话13800000000",
                "今天过得怎么样？",
            ]
        )
    ]
    rows[-1]["context"] = "今天下午3点见。"
    rows.append(dict(sample, sample_id="extra", text="这是一条不同的句子"))
    out, stats = c.collect([("moss", rows)], {c.key("测试资料已经上传")})
    assert stats["moss"]["protected"] == 1
    assert stats["moss"]["duplicate_or_variant"] == 3
    assert stats["moss"]["format_or_length"] == 1
    assert {r["sample_id"] for r in out[c.split("s")]} == {"0", "extra"}


def test_reader_checks_source_and_content_and_no_overwrite(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "OUT", tmp_path)
    with pytest.raises(FileExistsError):
        c.prepare(True)
    with pytest.raises(ValueError, match="Unknown"):
        list(c.corpus("../dev"))
    path = tmp_path / "train.jsonl"
    path.write_bytes(b'{"source":"moss"}\n{"source":"aishell3"}\n')
    (tmp_path / "snapshot.json").write_text(json.dumps({"splits": {"train": {"sha256": c.sha256(path)}}}))
    assert list(c.corpus("train", "moss")) == [dict(source="moss")]
    path.write_bytes(b"")
    with pytest.raises(ValueError, match="Changed"):
        list(c.corpus("train"))
