import io
import json
import time
import wave
from queue import Full
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import sounddevice as sd
from fastapi import FastAPI
from starlette.testclient import TestClient

import inference.server as server
from inference.audio_io import LocalAudioDaemon
from inference.interruption_recording import InterruptionRecording, mount_recordings


def test_record_missed_attempt_and_export_without_detection(monkeypatch, tmp_path):
    def mount(app, _root, daemon, snapshot):
        mount_recordings(app, tmp_path, daemon, snapshot)

    monkeypatch.setattr(server, "mount_recordings", mount)
    callbacks = {}

    def stream(track, **kwargs):
        callbacks[track] = kwargs["callback"]
        return SimpleNamespace(samplerate=kwargs["samplerate"], active=True, start=lambda: None, stop=lambda: None, close=lambda: None)

    monkeypatch.setattr(sd, "InputStream", lambda **kwargs: stream("input", **kwargs))
    monkeypatch.setattr(sd, "OutputStream", lambda **kwargs: stream("output", **kwargs))
    monkeypatch.setattr(sd, "query_devices", lambda *_: {"default_samplerate": 16000, "max_output_channels": 1})
    daemon = LocalAudioDaemon(output_sample_rate=16000)
    assert daemon.start_capture(lambda *_: None)
    daemon.ensure_output_stream()
    monkeypatch.setattr(daemon, "_apply_aec_attenuation", lambda pcm, _delay: np.zeros_like(pcm))

    with TestClient(server.create_app(audio_daemon=daemon)) as client:
        base = "/v1/interruption-recordings"
        assert client.get(base, headers={"origin": "https://unrelated.example"}).status_code == 403
        new = client.post(base, json={}).json()
        url = f"{base}/{new['session_id']}"
        assert client.delete(url).status_code == 409
        assert client.post(base, json={}).status_code == 409
        assert client.get(base).json()[0]["state"] == "recording"
        for i in range(8):
            if i == 4:
                assert client.post(f"{url}/marker", json={}).is_success
            callbacks["input"](np.full((320, 1), 0.3, dtype=np.float32), 320, None, None)
            if i == 0:
                daemon.enqueue_tts_pcm24k(np.full(3200, 3000, dtype=np.int16), turn_id="old",
                                         generation_id="reply", generation_tag=1, char_start=0, char_end=8)
            callbacks["output"](np.empty((320, 1), dtype=np.float32), 320, None,
                                SimpleNamespace(output_underflow=False))
            time.sleep(0.02)
        assert daemon.current_cursor().mode == "playing"
        saved = client.post(f"{url}/stop", json={}).json()
        assert daemon.current_cursor().mode == "playing" and daemon.is_capturing
        assert saved["counts"]["mic"] == saved["counts"]["processed"] == saved["counts"]["output"] == 8
        detail = client.get(url).json()
        assert detail["attempts"] == [] and len(detail["markers"]) == 1
        with ZipFile(io.BytesIO(client.get(f"{url}/export").content)) as archive:
            assert json.loads(archive.read("attempts.json")) == []
            for track, expect_sound in [("mic", True), ("processed", False), ("output", True)]:
                with wave.open(io.BytesIO(archive.read(f"{track}.wav"))) as audio:
                    assert bool(np.any(np.frombuffer(audio.readframes(audio.getnframes()), "<i2"))) == expect_sound
            events = [json.loads(line) for line in archive.read("events.jsonl").splitlines()]
            assert not any(event["type"] in ("vad.start", "asr.final") for event in events)
            assert any(event["type"] == "playback.submitted" for event in events)
            assert all("/" not in name for name in archive.namelist())
        attempt = client.put(f"{url}/attempts", json={"start_ms": 5, "end_ms": 40,
                             "spoken": "停下", "result": "continued"}).json()[0]
        rows = client.put(f"{url}/attempts", json={"start_ms": 60, "end_ms": 90, "spoken": "停下",
                          "retry_of": attempt["attempt_id"], "result": "stopped"}).json()
        assert len(rows) == 2 and rows[0]["observation_end_reason"] == "retry_started"
        assert rows[0]["spoken"] == "停下" and rows[0].get("transcript") is None
        assert client.get(url).json()["attempts"] == rows
        remaining = client.delete(f"{url}/attempts/{attempt['attempt_id']}").json()
        assert [row["attempt_id"] for row in remaining] == [rows[1]["attempt_id"]]
        assert client.get(f"{url}/audio/mic").is_success
        with ZipFile(io.BytesIO(client.get(f"{url}/export").content)) as archive:
            for name in ("annotations.json", "attempts.json"):
                assert [row["attempt_id"] for row in json.loads(archive.read(name))] == [rows[1]["attempt_id"]]
        assert client.delete(url).is_success
        assert client.get(url).status_code == 404 and client.get(base).json() == []
        assert not (tmp_path / new["session_id"]).exists()
        assert not (tmp_path / ".trash").exists()


def test_recording_preserves_gaps_and_queue_overflow(monkeypatch, tmp_path):
    recording = InterruptionRecording(tmp_path, {})
    original = recording.pending.put_nowait

    def put(item):
        if item[0] == "processed":
            raise Full
        original(item)

    monkeypatch.setattr(recording.pending, "put_nowait", put)
    first = time.perf_counter()
    for offset in (0, 0.2):
        recording.audio("mic", np.ones(320, dtype=np.float32), 16000, first + offset)
    recording.audio("processed", np.ones(320, dtype=np.int16), 16000, first)
    recording.push("event", dict(type="tts.queued", component="tts", generation_id="only-queued"))
    summary = recording.stop("test")
    assert summary["state"] == "incomplete" and summary["dropped"] == {"processed": 1}
    rows = [json.loads(line) for line in (recording.path / "audio-index.jsonl").read_text().splitlines()]
    assert rows[1]["padded_frames"] >= 2880
    assert "playback.submitted" not in (recording.path / "events.jsonl").read_text()


def test_manual_entry_can_merge_without_replacing_asr_text(tmp_path):
    daemon = LocalAudioDaemon(headless=True)
    app = FastAPI()
    mount_recordings(app, tmp_path, daemon, lambda: {})
    with TestClient(app) as client:
        base = "/v1/interruption-recordings"
        session_id = client.post(base, json={}).json()["session_id"]
        url = f"{base}/{session_id}"
        recording = daemon.interruption_recording
        recording.push("event", dict(type="asr.final", trace_id="trace", payload={"text": "听下"}, audio_end_ms=5))
        recording.push("event", dict(type="barge_start", trace_id="trace"), recording.origin)
        time.sleep(0.02)
        client.post(f"{url}/stop", json={})
        data = {"start_ms": 0, "end_ms": 5, "spoken": "停下", "result": "continued"}
        manual = next(r for r in client.put(f"{url}/attempts", json=data).json() if r["source"] == "manual")
        [merged] = client.put(f"{url}/attempts", json={
            **data, "attempt_id": manual["attempt_id"], "merge_with": "trace",
        }).json()
        assert merged["source"] == "both" and merged["spoken"] == "停下" and merged["transcript"] == "听下"
        assert client.delete(f"{url}/attempts/trace").json() == []
        assert client.get(url).json()["attempts"] == []
