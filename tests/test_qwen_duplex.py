"""Headless regression checks for the local all-Qwen profile."""

from concurrent.futures import Future
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
from starlette.testclient import TestClient

from inference.asr import qwen_gguf
from inference.asr.nemotron_streaming import NemotronStreamingASR
from inference.audio_io import LocalAudioDaemon
from inference.protocol import make_event
from inference.runtime_manager import InferenceRuntimeManager
from inference.server import create_app


@pytest.fixture
def gguf(monkeypatch):
    jobs = []

    def submit(pcm, draft):
        result = Future()
        jobs.append((len(pcm) // 2, draft, result))
        return result

    asr = NemotronStreamingASR(device="cpu", load_heavy_model=False)
    monkeypatch.setattr(asr, "_gguf", SimpleNamespace(device="Vulkan0", submit=submit))

    def frame(ms, voiced=True):
        return asr.process_chunk("s", np.ones(16 * ms, dtype=np.int16), realtime=True,
                                 is_speech=True, speech_frame=voiced, extract_features=False)
    return asr, frame, jobs


def test_pending_prefix_cannot_cover_resumed_speech(gguf):
    asr, frame, jobs = gguf
    assert not frame(480).covers_voice
    frame(100)
    frame(100)
    assert len(jobs) == 1
    jobs[0][2].set_result("十二号")
    early = frame(20, False)
    assert early.partial_text == "十二号" and not early.covers_voice
    assert not frame(40, False).covers_voice
    assert jobs[1][:2] == (740 * 16, "十二号")
    jobs[1][2].set_result("二十号")
    latest = frame(20, False)
    assert latest.partial_text == "二十号" and latest.covers_voice
    assert 0 <= latest.partial_stability < 1
    assert asr.finalize_utterance("s").partial_text == "二十号"
    assert len(jobs) == 2


def test_manual_end_flushes_new_tail(gguf):
    asr, frame, jobs = gguf
    frame(480)
    frame(120)
    jobs[0][2].set_result("打开")
    tail = Future()
    tail.set_result("打开灯")
    seen = []
    asr._gguf.submit = lambda pcm, draft: seen.append((len(pcm), draft)) or tail
    assert asr.finalize_utterance("s").partial_text == "打开灯"
    assert seen == [(600 * 32, "打开")]


def test_offline_uses_all_samples_once(gguf):
    asr, _, _ = gguf
    result = Future()
    result.set_result("离线")
    sizes = []
    asr._gguf.submit = lambda pcm, draft: sizes.append(len(pcm)) or result
    for _ in range(6):
        asr.process_chunk("s", np.ones(3200, dtype=np.int16), is_speech=True, extract_features=False)
    assert asr.finalize_utterance("s").partial_text == "离线"
    assert sizes == [6 * 3200 * 2]


def test_reset_ignores_old_job_and_propagates_worker_failure(gguf):
    asr, frame, jobs = gguf
    frame(480)
    jobs[0][2].set_running_or_notify_cancel()
    asr.reset_state("s")
    jobs[0][2].set_result("过期")
    assert not frame(480).partial_text
    assert jobs[1][1] == ""
    jobs[1][2].set_exception(RuntimeError("worker exited"))
    with pytest.raises(RuntimeError, match="worker exited"):
        frame(20)


def test_missing_model_does_not_fall_back(monkeypatch, tmp_path):
    monkeypatch.setattr(qwen_gguf, "WORKER", tmp_path / "speech.exe")
    asr = NemotronStreamingASR(asr_engine="sensevoice", load_heavy_model=False)
    with pytest.raises(RuntimeError, match="speech.exe"):
        asr.switch_backend("qwen3_gguf", load_weights=True)
    assert asr.asr_engine == "sensevoice" and asr.active_backend == "unloaded"


def test_capture_backlog_keeps_newest_frame(monkeypatch):
    runtime = InferenceRuntimeManager()
    daemon = LocalAudioDaemon(headless=True)
    latest = Event()

    def burst(callback, **kwargs):
        for i in range(71):
            callback(np.full(320, i, dtype=np.int16), 20 * i, -60)
        return True

    def vad(pcm):
        if pcm[0] == 70:
            latest.set()
        return 0.0

    monkeypatch.setattr(daemon, "start_capture", burst)
    monkeypatch.setattr(runtime.vad, "score_frame", vad)
    with TestClient(create_app(runtime, audio_daemon=daemon)).websocket_connect("/ws/v1/voice") as ws:
        ws.send_json(make_event("session.init", "burst", {"audio_mode": "local_device"}).model_dump())
        ws.receive_json()
        ws.send_json(make_event("audio.control", "burst", {"action": "start_mic"}).model_dump())
        assert latest.wait(3)


def test_mic_consumer_reports_failed_worker(monkeypatch):
    runtime = InferenceRuntimeManager()
    daemon = LocalAudioDaemon(headless=True)

    def capture(callback, **kwargs):
        callback(np.ones(320, dtype=np.int16), 20, -30)
        return True

    def fail(*args, **kwargs):
        raise RuntimeError("worker failed")

    monkeypatch.setattr(daemon, "start_capture", capture)
    monkeypatch.setattr(runtime.asr, "asr_engine", "qwen3_gguf")
    monkeypatch.setattr(runtime.asr, "process_chunk", fail)
    with TestClient(create_app(runtime, audio_daemon=daemon)).websocket_connect("/ws/v1/voice") as ws:
        ws.send_json(make_event("session.init", "err", {"audio_mode": "local_device"}).model_dump())
        ws.receive_json()
        ws.send_json(make_event("audio.control", "err", {"action": "start_mic"}).model_dump())
        while (event := ws.receive_json())["type"] != "error":
            pass
        assert event["payload"]["code"] == "LOCAL_QWEN_INPUT_FAILED"


@pytest.mark.parametrize("enabled, start, offset, expected", [
    (False, 8, 350, 0), (True, 8, 350, 250), (True, 8, 40, 0),
    (True, 8, 800, 550), (True, 0, 350, 290),
])
def test_shared_followup_only_trims_initial_silence(enabled, start, offset, expected):
    pytest.importorskip("tensorrt")
    import asyncio

    from inference.tts.qwen3_trt_tts import Qwen3TensorRTTTS

    engine = object.__new__(Qwen3TensorRTTTS)
    engine.shared_gpu = engine.shared_talker = True
    engine.fast_start = True
    engine.trim_followup = enabled
    engine._streaming_lock = asyncio.Lock()
    packet = np.zeros(880, dtype=np.float32)
    packet[20] = 0.004  # An isolated noise spike must not become the onset.
    packet[offset:] = 0.2

    def packets(*args, **kwargs):
        assert kwargs["fast_start"] is (start == 0)
        yield packet, 1000
        yield packet, 1000

    engine.generate_custom_voice_streaming = packets

    async def collect():
        return [c async for c in engine.synthesize_stream("测试。", base_char_start=start)]

    chunks = asyncio.run(collect())
    assert [len(c.pcm16) for c in chunks] == [880 - expected, 880]
    np.testing.assert_array_equal(chunks[0].pcm16, chunks[1].pcm16[expected:])
    assert all(c.char_start == start and c.char_end == start + 3 for c in chunks)


@pytest.mark.parametrize("enabled, sizes", [
    (False, [11, 12, 2]), (True, [10, 12, 3]),
])
def test_first_packet_preserves_all_frames(monkeypatch, enabled, sizes):
    pytest.importorskip("tensorrt")
    from contextlib import nullcontext

    import torch

    from inference.tts.qwen3_trt_tts import Qwen3TensorRTTTS

    engine = object.__new__(Qwen3TensorRTTTS)
    engine._stream = SimpleNamespace(cuda_stream=0, wait_stream=lambda _: None, synchronize=lambda: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
    engine.shared_talker = True
    engine.left_context_frames, engine.chunk_frames = 25, 12
    engine.upsample_rate, engine.sample_rate = 80, 1000
    engine._iter_codec_frames = lambda *a, **kw: (torch.tensor([i]) for i in range(25))
    wave = torch.linspace(.1, .3, 2000)
    engine._vocode_trt = lambda window, _: wave[:window.size(-1) * 80]
    parts = [p for p, _ in engine.generate_custom_voice_streaming("测试", fast_start=enabled)]
    assert [len(p) // 80 for p in parts] == sizes
    np.testing.assert_array_equal(np.concatenate(parts), wave.numpy())


def test_shared_talker_reuses_only_matching_prompt_positions():
    pytest.importorskip("tensorrt")
    import torch

    from inference.tts.qwen3_trt_tts import Qwen3TensorRTTTS

    engine = object.__new__(Qwen3TensorRTTTS)
    engine.max_seq_len = 8
    engine.tk_attn_mask = torch.empty(1, 1, 1, 9)
    engine.tk_logits = engine.tk_hidden_out = torch.zeros(1)
    engine._prompt = None
    positions = []

    def step(embedding, pos, offset, stream):
        mask = engine.tk_attn_mask.flatten()
        assert (mask[:pos] == 0).all() and (mask[pos:-1] < 0).all() and mask[-1] == 0
        mask[pos] = 0
        positions.append(pos)

    engine._talker_step = step
    for tokens, expected in [([1, 2, 3], [0, 1, 2]), ([1, 2, 3], [2]), ([1, 5], [1]), ([0, 5], [0, 1])]:
        positions.clear()
        engine._prefill_trt(torch.tensor(tokens).reshape(1, -1, 1), 0)
        assert positions == expected
    with pytest.raises(ValueError):
        engine._prefill_trt(torch.zeros(1, 8, 1), 0)
