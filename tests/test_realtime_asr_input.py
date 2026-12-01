from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import sounddevice as sd
from starlette.testclient import TestClient

from inference.asr.nemotron_streaming import NemotronStreamingASR
from inference.audio_io import LocalAudioDaemon, _CaptureResampler
from inference.protocol import StreamKind, encode_audio_frame, make_event
from inference.runtime_manager import InferenceRuntimeManager
from inference.server import create_app


def test_whisper_realtime_keeps_only_preroll_and_throttles_partial(monkeypatch: pytest.MonkeyPatch) -> None:
    asr = NemotronStreamingASR(device="cpu")
    monkeypatch.setattr(asr, "_hf_asr_model", object())
    decoded: list[np.ndarray] = []

    def decode(state: Any, **_kwargs: Any) -> str:
        decoded.append(np.concatenate(state.buffer))
        return "heard"

    monkeypatch.setattr(asr, "_run_hf_whisper_step", decode)
    for i in range(1000):
        asr.process_chunk("live", np.full(320, i, dtype=np.int16), is_speech=False, realtime=True)
    assert not decoded
    assert asr._sessions["live"].accumulated_samples == 0
    assert asr.begin_realtime_utterance("live") == 300
    assert asr.begin_realtime_utterance("live") == 0
    speech = np.full(32000, 2000, dtype=np.int16)
    speech[3200:6400] = 0  # A pause within the same VAD utterance.
    for offset in range(0, speech.size, 320):
        asr.process_chunk("live", speech[offset:offset + 320], is_speech=True, realtime=True)
    assert [x.size for x in decoded] == [4800 + 5120 * n for n in range(1, 7)]
    assert asr.finalize_utterance("live").partial_text == "heard"
    np.testing.assert_array_equal(decoded[-1][:4800], np.repeat(np.arange(985, 1000), 320))
    np.testing.assert_array_equal(decoded[-1][4800:], speech)

    # A short next turn uses only its own idle history, and batch/dictation needs no VAD handshake.
    asr.process_chunk("live", np.ones(137, dtype=np.int16), is_speech=False, realtime=True)
    assert asr.begin_realtime_utterance("live") == 137 / 16
    asr.reset_state("live")
    assert asr.begin_realtime_utterance("live") == 0
    asr.process_chunk("dictation", speech, is_speech=True, extract_features=False)
    asr.finalize_utterance("dictation")
    np.testing.assert_array_equal(decoded[-1], speech)


def test_ws_reports_actual_preroll_but_excludes_it_from_turn_duration(monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = InferenceRuntimeManager()
    monkeypatch.setattr(runtime.asr, "_hf_asr_model", object())
    monkeypatch.setattr(runtime.asr, "_run_hf_whisper_step", lambda *_args, **_kwargs: "heard")
    monkeypatch.setattr(runtime.vad, "score_frame", lambda audio: float(np.any(audio)))
    with TestClient(create_app(runtime)).websocket_connect("/ws/v1/voice") as ws:
        ws.send_json(make_event("session.init", "live", {"sample_rate": 16000}).model_dump())
        for index in range(42):
            ws.send_bytes(encode_audio_frame(
                stream_kind=StreamKind.MIC_INPUT, seq=index, pts_ms=(index + 1) * 20,
                sample_rate=16000, generation_tag=0,
                pcm16=np.full(320, 1000 if 2 <= index <= 6 else 0, dtype=np.int16),
            ))
        event = ws.receive_json()
        while event["type"] != "vad.start":
            event = ws.receive_json()
        assert event["payload"]["preroll_included_ms"] == 40
        while event["type"] != "vad.end":
            event = ws.receive_json()
        assert event["payload"]["speech_duration_ms"] == 80
        assert ws.receive_json()["payload"]["audio_start_pts_ms"] == 60


@pytest.mark.parametrize("source_rate", [44100, 48000])
def test_capture_resampling_matches_continuous_signal_and_blocks_alias(source_rate: int) -> None:
    t = np.arange(source_rate, dtype=np.float32) / source_rate
    mono = (np.sin(2 * np.pi * 1000 * t) + np.sin(2 * np.pi * 10000 * t)).astype(np.float32)
    continuous = _CaptureResampler(source_rate, 16000).process(mono)
    streaming = _CaptureResampler(source_rate, 16000)
    blocks = [streaming.process(mono[i : i + 913]) for i in range(0, mono.size, 913)]
    np.testing.assert_allclose(np.concatenate(blocks), continuous, atol=1e-6)
    assert continuous.size == 16000
    spectrum = np.abs(np.fft.rfft(continuous[160:-160]))
    n = continuous.size - 320
    # The alias of a 10 kHz input would appear at 6 kHz after downsampling.
    assert spectrum[6000 * n // 16000] < spectrum[1000 * n // 16000] / 1000


def test_native_capture_uses_resampler_and_logs_open_rate(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    callback: Any = None

    def open_stream(*, samplerate: int, **kwargs: Any) -> SimpleNamespace:
        nonlocal callback
        if samplerate == 16000:
            raise RuntimeError("device requires native rate")
        callback = kwargs["callback"]
        return SimpleNamespace(samplerate=samplerate, start=lambda: None, stop=lambda: None, close=lambda: None)

    monkeypatch.setattr(sd, "InputStream", open_stream)
    monkeypatch.setattr(sd, "query_devices", lambda *_args: {"default_samplerate": 48000})
    frames: list[np.ndarray] = []
    daemon = LocalAudioDaemon()
    with caplog.at_level(logging.INFO, logger="inference.audio_io"):
        assert daemon.start_capture(lambda pcm, _pts, _rms: frames.append(pcm))
    assert "48000.0 Hz" in caplog.text
    t = np.arange(1920, dtype=np.float32) / 48000
    mono = np.sin(2 * np.pi * 10000 * t).reshape(-1, 1).astype(np.float32)
    callback(mono[:500], 500, None, None)
    assert not frames
    callback(mono[500:], 1420, None, None)
    assert [arr.size for arr in frames] == [320, 320]
    assert abs(frames[-1]).max() < 100
    daemon.close()


def test_local_playback_profile_and_config_control_energy_gate() -> None:
    runtime = InferenceRuntimeManager()
    runtime.config.setdefault("audio", {})["aec_enabled"] = False
    assert not create_app(runtime).state.audio_daemon.aec_active

    daemon = LocalAudioDaemon(headless=True)
    with TestClient(create_app(runtime, audio_daemon=daemon)).websocket_connect("/ws/v1/voice") as ws:
        def set_profile(profile: str) -> None:
            ws.send_json(make_event("session.init", "local", {
                "sample_rate": 16000, "audio_mode": "local_device", "playback_profile": profile,
            }).model_dump())
            # A same-socket request lets the profile update complete before checking the callback gate.
            ws.send_json(make_event("model.switch", "local", {"target": "sentinel"}).model_dump())
            while ws.receive_json()["type"] != "error":
                pass

        set_profile("headphones")
        daemon.enqueue_tts_pcm24k(
            np.full(960, 12000, dtype=np.int16),
            turn_id="assist", generation_id="assist", generation_tag=1, char_start=0, char_end=5,
        )
        daemon.drain_software_output(480)
        weak = np.full(320, 0.02, dtype=np.float32)
        np.testing.assert_array_equal(daemon._apply_aec_attenuation(weak), weak)
        set_profile("speakers")
        np.testing.assert_allclose(daemon._apply_aec_attenuation(weak), weak * 0.08)
    assert daemon.aec_active
