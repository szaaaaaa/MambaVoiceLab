from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf

from evaluation.asr.build_qwen3_corpus import read_rows, sha256
from evaluation.asr.qwen3_benchmark import project_mixed_scores, recorded_regression_rows
from evaluation.end_to_end import record_dataset
from evaluation.end_to_end.record_dataset import Dataset
from evaluation.end_to_end.run_pi_replay import prepare_reviewed


def test_recorder_plays_selected_range_at_output_rate(monkeypatch):
    recorder = record_dataset.Recorder.__new__(record_dataset.Recorder)
    recorder.stream = recorder.pending = None
    recorder.pcm = np.full(4410, 500, dtype=np.int16)
    recorder.rate = 44100
    recorder.status = Mock()
    recorder.window = Mock()
    recorder.draw_cursor = Mock()
    recorder.playback_timer = None
    recorder.playback_end = None
    recorder.pause_button = Mock()
    recorder.output = Mock()
    recorder.output.get.return_value = "Headphones"
    recorder.outputs = {"Headphones": 25}
    recorder.edit = {"speech_start_ms": Mock(), "speech_end_ms": Mock()}
    recorder.edit["speech_start_ms"].get.return_value = "20"
    recorder.edit["speech_end_ms"].get.return_value = "80"
    output = {"index": 25, "name": "WASAPI", "default_samplerate": 48000}
    query = Mock(return_value=output)
    monkeypatch.setattr(record_dataset.sd, "query_devices", query)
    play = Mock()
    monkeypatch.setattr(record_dataset.sd, "play", play)
    monkeypatch.setattr(record_dataset.sd, "stop", Mock())
    stream = Mock(time=5.0, latency=0.05, active=True)
    monkeypatch.setattr(record_dataset.sd, "get_stream", lambda: stream)

    recorder.play("range")

    pcm, rate = play.call_args.args
    assert pcm.shape == (2880,)
    assert abs(pcm[100] - 500 / 32768) < 0.0001
    assert rate == 48000
    assert play.call_args.kwargs == {"device": 25}
    query.assert_called_once_with(25, "output")
    recorder.status.set.assert_called_once_with("已开始回听 · WASAPI")
    assert recorder.cursor == 882
    timer = recorder.window.after.call_args.args
    stream.time = 5.08
    timer[1](*timer[2:])
    assert recorder.cursor == 2205
    stream.active = False
    timer[1](*timer[2:])
    assert recorder.cursor == 3528
    assert recorder.playback_timer is None

    recorder.play("range")
    timer = recorder.window.after.call_args.args
    stream.active = True
    stream.time += 0.08
    timer[1](*timer[2:])
    pending_timer = recorder.playback_timer
    recorder.toggle_pause()
    recorder.window.after_cancel.assert_called_with(pending_timer)
    assert recorder.cursor == 2205
    assert recorder.playback_timer is None
    recorder.pause_button.configure.assert_called_with(text="继续播放", state="normal")

    recorder.toggle_pause()
    assert recorder.cursor == 2205
    assert play.call_args.args[0].shape == (1440,)
    assert recorder.window.after.call_args.args[-1] == 3528

    recorder.toggle_pause()
    recorder.stop_playback()
    recorder.toggle_pause()
    assert play.call_count == 3
    assert recorder.playback_end is None


def test_retake_replaces_selected_audio_only_after_save(tmp_path, monkeypatch):
    dataset = Dataset(tmp_path)
    pcm = np.arange(160, dtype=np.int16)
    take = dataset.add("train", "self", "batch", "mic", pcm, 16000)
    other = dataset.add("train", "self", "batch", "mic", pcm, 16000)
    take.update(reference="测试", terms="", speech_start_ms="0", speech_end_ms="10", reviewed="yes")
    dataset.write("train", [take, other])
    original_path = tmp_path / "train" / take["audio"]
    with monkeypatch.context() as patch:
        patch.setattr(dataset, "write", Mock(side_effect=OSError("write failed")))
        with pytest.raises(OSError, match="write failed"):
            dataset.replace_take(take, "new mic", -pcm, 16000)
    assert dataset.rows("train") == [take, other]
    assert len(list(original_path.parent.glob("*.wav"))) == 2
    assert np.array_equal(sf.read(original_path, dtype="int16")[0], pcm)

    replacement = dataset.replace_take(take, "new mic", -pcm, 16000)
    assert dataset.rows("train") == [replacement, other]
    for key in ("sample_id", "speaker_id", "session_id", "text_group_id"):
        assert replacement[key] == take[key]
    for key in ("reviewed", "reference", "terms", "speech_start_ms", "speech_end_ms"):
        assert replacement[key] == ""
    assert replacement["input_device"] == "new mic"
    assert np.array_equal(sf.read(tmp_path / "train" / replacement["audio"], dtype="int16")[0], -pcm)


@pytest.mark.parametrize("unlink_fails", [False, True])
def test_delete_recording_keeps_other_takes_and_recovers_on_unlink_error(tmp_path, monkeypatch, unlink_fails):
    dataset = Dataset(tmp_path)
    pcm = np.zeros(160, dtype=np.int16)
    take = dataset.add("train", "self", "day1", "mic", pcm, 16000)
    other = dataset.add("train", "self", "day1", "mic", pcm, 16000)
    audio = tmp_path / "train" / take["audio"]
    if unlink_fails:
        unlink = Path.unlink

        def fail_for_take(path, *args, **kwargs):
            if path == audio:
                raise PermissionError("recording is locked")
            return unlink(path, *args, **kwargs)

        monkeypatch.setattr(Path, "unlink", fail_for_take)
        with pytest.raises(PermissionError):
            dataset.delete(take)
    else:
        dataset.delete(take)
    assert dataset.rows("train") == ([take, other] if unlink_fails else [other])
    assert audio.is_file() == unlink_fails
    assert (tmp_path / "train" / other["audio"]).is_file()


def test_recorder_uses_personal_data_directory_and_accepts_override(tmp_path, monkeypatch):
    assert record_dataset.DEFAULT_ROOT == Path(__file__).resolve().parents[1] / "data/recordings/personal-asr"
    default = tmp_path / "personal-asr"
    override = tmp_path / "alternate"
    window, recorder = Mock(), Mock()
    monkeypatch.setenv("VOICE_AGENT_DATA_ROOT", str(tmp_path / "cloud"))
    monkeypatch.setattr(record_dataset, "DEFAULT_ROOT", default)
    monkeypatch.setattr(record_dataset.tk, "Tk", lambda: window)
    monkeypatch.setattr(record_dataset, "Recorder", recorder)
    for args, expected in (([], default), (["--root", str(override)], override)):
        monkeypatch.setattr("sys.argv", ["record_dataset", *args])
        record_dataset.main()
        assert expected.is_dir()
        assert recorder.call_args.args[1].root == expected.resolve()


def test_record_review_export_and_read_asr_and_pi(tmp_path):
    dataset = Dataset(tmp_path)
    pcm = np.resize(np.array([-1000, 0, 1000], dtype=np.int16), 9600)
    mixed = dataset.add("regression", "self", "day1", "mic", pcm, 48000)
    left_pending = dataset.add("regression", "self", "day1", "mic", pcm, 48000)
    english = dataset.add("regression", "self", "day2", "mic", pcm, 48000)
    chinese = dataset.add("regression", "self", "day2", "mic", pcm, 48000)
    raw = tmp_path / "regression" / mixed["audio"]
    assert sf.info(raw).samplerate == 48000

    values = dict(
        text_group_id="group",
        speech_start_ms="25",
        speech_end_ms="170",
        terms="encoder",
        reference="请看 encoder，再看 encoder",
    )
    with pytest.raises(ValueError, match="术语"):
        dataset.review(mixed, values, len(pcm), 48000)
    values["terms"] = "encoder encoder"
    with pytest.raises(ValueError, match="区间"):
        dataset.review(mixed, dict(values, speech_end_ms="201"), len(pcm), 48000)
    dataset.review(mixed, values, len(pcm), 48000)
    dataset.review(english, dict(values, text_group_id="en", reference="Check the logs", terms=""), len(pcm), 48000)
    dataset.review(chinese, dict(values, text_group_id="zh", reference="请把门关上", terms=""), len(pcm), 48000)

    manifest = Dataset(tmp_path).export("regression")
    exported = read_rows(manifest)
    assert {row["sample_id"] for row in exported} == {mixed["sample_id"], english["sample_id"], chinese["sample_id"]}
    assert (tmp_path / "regression" / left_pending["audio"]).is_file()
    assert exported[0]["source_sha256"] == sha256(raw)
    assert exported[0]["terms"] == ["encoder", "encoder"] and exported[0]["input_device"] == "mic"
    assert exported[0]["speech_end_sample"] == 2720
    rows = recorded_regression_rows(manifest.parent, exported)
    assert [row["category"] for row in rows] == ["mixed", "en", "zh"]
    scores = project_mixed_scores([dict(row, hypothesis=row["text"]) for row in rows])
    assert [row["group"] for row in scores] == ["day1", "day2", "day2"]
    assert scores[0]["terms"]["encoder"]["correct"] == 2 and scores[2]["negative"]
    replay = tmp_path / "replay"
    replay.mkdir()
    assert len(prepare_reviewed(manifest, replay, "regression")) == 3

    train = dataset.add("train", "self", "day3", "mic", pcm, 48000)
    with pytest.raises(ValueError, match="已用于 regression"):
        dataset.review(train, values, len(pcm), 48000)
    dataset.review(train, dict(values, text_group_id="train", reference="另录一段", terms=""), len(pcm), 48000)
    training_manifest = dataset.export("train")
    with pytest.raises(ValueError, match="regression-only"):
        recorded_regression_rows(training_manifest.parent, read_rows(training_manifest))
    (manifest.parent / exported[0]["audio"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="audio changed"):
        recorded_regression_rows(manifest.parent, exported)
