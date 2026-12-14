import io
import json
from zipfile import ZipFile

import numpy as np
import pytest
from starlette.testclient import TestClient

import inference.server as server
from inference.audio_io import LocalAudioDaemon
from inference.interruption_recording import mount_recordings
from inference.protocol import StreamKind, encode_audio_frame, make_event
from inference.runtime_manager import InferenceRuntimeManager


def test_incomplete_request_prefixes():
    for phrase in ("请问", "我想问一下", "麻烦帮我", "把时间改成", "比如说", "我想知道",
                   "我的意思是，当我问完问题之后。", "在从。", "那么。", "我觉得。", "目前这个是。"):
        assert server._looks_incomplete(phrase)
    for phrase in ("请问明天几点出发", "接着讲", "我想知道答案", "把时间改成明天", "这就是我想知道",
                   "当我说完以后，请继续。", "当前是什么时候？", "我觉得可以。", "这个是什么？"):
        assert not server._looks_incomplete(phrase)


@pytest.mark.parametrize(("weak_frames", "resume", "timeout", "reason"), [
    ((), False, 600, "normal"),
    ((64,), False, 780, "possible_resume"),
    (range(60, 91), False, 1100, "possible_resume"),
    ((44,), True, 600, "normal"),
])
def test_diagnostic_session_roundtrip(monkeypatch, tmp_path, weak_frames, resume, timeout, reason):
    monkeypatch.setattr(server, "mount_recordings", lambda app, _, daemon, snapshot:
                        mount_recordings(app, tmp_path, daemon, snapshot))
    runtime = InferenceRuntimeManager()
    monkeypatch.setattr(runtime.asr, "_hf_asr_model", object())
    monkeypatch.setattr(runtime.asr, "active_backend", "fixture")
    monkeypatch.setattr(runtime.asr, "_run_hf_whisper_step", lambda *_a, **_kw: "ready")
    monkeypatch.setattr(runtime.vad, "score_frame", lambda pcm: float(pcm[0]) / 10)
    daemon = LocalAudioDaemon(headless=True)
    with TestClient(server.create_app(runtime, audio_daemon=daemon)) as client:
        base = "/v1/interruption-recordings"
        url = base + "/" + client.post(base, json={}).json()["session_id"]
        assert client.get(url + "/turns").status_code == 409
        with client.websocket_connect("/ws/v1/voice") as ws:
            def send(kind, **payload):
                ws.send_json(make_event(kind, "test", payload).model_dump())

            send("session.init", audio_mode="local_device", latency_trace_version=1)
            ws.receive_json()
            send("latency.sync", started=12.5)
            assert ws.receive_json()["payload"]["started"] == 12.5
            # After 16 voiced frames, resume after either 80 ms or a borderline 640 ms pause.
            restart = 48 if resume else 20
            count = restart + 16 + timeout // 20
            for i in range(count):
                v = i < 16 or restart <= i < restart + 16
                score = 10 if v else 2 if i in weak_frames else 0
                ws.send_bytes(encode_audio_frame(stream_kind=StreamKind.MIC_INPUT, seq=i, pts_ms=(i + 1) * 20,
                              sample_rate=16000, generation_tag=0, pcm16=np.full(320, score, dtype=np.int16)))
            send("latency.sync", started=22)
            finals = []
            while (event := ws.receive_json())["type"] != "latency.sync":
                if event["type"] == "asr.final":
                    finals.append(event)
            assert len(finals) == 1
            event = finals[0]
            assert event["payload"]["audio_end_pts_ms"] == (restart + 16) * 20
            trace = event["payload"]["trace_id"]
            send("latency.mark", stage="provider_request", requestId=1, trace_id=trace, text="private")
            send("latency.sync", started=42)
            while ws.receive_json()["type"] != "latency.sync":
                pass
        info = client.post(url + "/stop", json={}).json()
        assert not info["dropped"]
        result = client.get(url + "/turns").json()
        frames = result["frames"]
        assert len(frames) == count and all(f["id"] == trace for f in frames)
        assert frames[restart - 1]["action"] == "wait" and frames[restart]["silence"] == 0
        assert frames[-1]["action"] == "endpoint" and frames[-1]["reason"] == reason
        assert frames[-1]["timeout"] == timeout and frames[-1]["used"] is False
        assert "p" in frames[-1] and result["decodes"][-1]["text"] == "ready"
        assert result["marks"][-1]["requestId"] == 1
        assert "private" not in json.dumps(result)
        labels = url + "/turn-labels"
        entry = dict(kind="pause", start=0, tail=1, end=2)
        assert client.put(labels, json={**entry, "tail": 3}).status_code == 422
        added = client.put(labels, json=entry).json()[0]
        assert client.put(labels, json=entry).status_code == 422
        assert client.put(labels, json={**added, "kind": "end"}).json()[0]["kind"] == "end"
        with ZipFile(io.BytesIO(client.get(url + "/export").content)) as archive:
            assert json.loads(archive.read("turn-labels.json"))[0]["id"] == added["id"]
        assert client.put(labels, json={"id": added["id"], "remove": True}).json() == []
