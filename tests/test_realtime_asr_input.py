from __future__ import annotations

import logging
import os
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import sounddevice as sd
import torch
from starlette.testclient import TestClient

from inference.asr.nemotron_streaming import NemotronStreamingASR
from inference.audio_io import LocalAudioDaemon, _CaptureResampler
from inference.protocol import StreamKind, encode_audio_frame, make_event
from inference.runtime_manager import InferenceRuntimeManager
from inference.server import create_app


def test_sensevoice_language_precedence(monkeypatch, tmp_path):
    (tmp_path / "tokens.txt").touch()
    (tmp_path / "model.onnx").touch()
    fake = SimpleNamespace(from_sense_voice=lambda **kwargs: kwargs["language"])
    monkeypatch.setitem(sys.modules, "sherpa_onnx", SimpleNamespace(OfflineRecognizer=fake))
    monkeypatch.delenv("VOICE_AGENT_SENSEVOICE_LANGUAGE", raising=False)
    monkeypatch.delenv("VOICE_AGENT_ASR_LANGUAGE", raising=False)
    asr = NemotronStreamingASR(device="cpu")
    assert asr._build_sensevoice_recognizers(tmp_path) == ("auto", "zh")
    assert NemotronStreamingASR(language="auto")._build_sensevoice_recognizers(tmp_path) == ("auto", None)
    monkeypatch.setenv("VOICE_AGENT_ASR_LANGUAGE", "en")
    assert asr._build_sensevoice_recognizers(tmp_path) == ("auto", None)
    monkeypatch.setenv("VOICE_AGENT_ASR_LANGUAGE", "zh-CN")
    assert asr._build_sensevoice_recognizers(tmp_path) == ("auto", "zh")
    monkeypatch.setenv("VOICE_AGENT_SENSEVOICE_LANGUAGE", "auto")
    assert asr._build_sensevoice_recognizers(tmp_path) == ("auto", None)


def test_sensevoice_rechecks_foreign_text_only_and_keeps_original_on_failure():
    asr = NemotronStreamingASR(device="cpu")
    primary = SimpleNamespace(text="什么是 Transformer？")
    retry = SimpleNamespace(text="那么。")
    calls = []

    def recognizer(result):
        def decode(stream):
            calls.append(result)
            if result.text is None:
                raise RuntimeError("decoder unavailable")
            stream.result = result
        return SimpleNamespace(create_stream=lambda: SimpleNamespace(accept_waveform=lambda *_: None),
                               decode_stream=decode)

    asr._sensevoice_recognizer = recognizer(primary)
    asr._sensevoice_zh = recognizer(retry)

    def transcribe():
        asr.process_chunk("s", np.ones(320, dtype=np.int16), is_speech=True, extract_features=False)
        return asr.finalize_utterance("s").partial_text

    assert transcribe() == primary.text and calls == [primary]
    primary.text = "No."
    assert transcribe() == "那么。"
    primary.text, retry.text = "クいに？", "可以。"
    assert transcribe() == "可以。"
    primary.text, retry.text = "Transformer", "transform"
    assert transcribe() == "Transformer"
    retry.text = None
    assert transcribe() == "Transformer"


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


def test_whisper_consumes_fresh_taps_and_never_drops_voiced_tail(monkeypatch: pytest.MonkeyPatch) -> None:
    asr = NemotronStreamingASR(device="cpu")
    monkeypatch.setattr(asr, "_hf_asr_model", object())
    calls: list[bool] = []

    def decode(_state: Any, *, extract_features: bool) -> str:
        calls.append(extract_features)
        if extract_features:
            asr._encoder_hook_outputs.append(torch.ones(1, 1, 128))
        return "给我看报错" if len(calls) == 1 else "给我看日志"

    monkeypatch.setattr(asr, "_run_hf_whisper_step", decode)
    voiced = np.full(5120, 1000, dtype=np.int16)
    silence = np.zeros(6400, dtype=np.int16)
    first = asr.process_chunk("covered", voiced, is_speech=True, realtime=True)
    assert first.feature_source == "asr_encoder" and first.partial_stability == 0
    next_step = asr.process_chunk("covered", voiced, is_speech=True, realtime=True)
    assert next_step.partial_stability == 3 / 5
    quiet = asr.process_chunk("covered", silence, is_speech=True, realtime=True, speech_frame=False)
    assert quiet.feature_source == "acoustic_logmel" and quiet.partial_stability is None
    assert quiet.encoder_taps is not None and torch.count_nonzero(quiet.encoder_taps).item() == 0
    # Zero new voiced speech after last decode -> reuses last partial with zero extra RTF.
    assert asr.finalize_utterance("covered").partial_text == next_step.partial_text
    assert calls == [True, True]

    # Even a single 20ms voiced tail frame invalidates the cache so no trailing syllable is dropped.
    asr.process_chunk("new_tail", voiced, is_speech=True, realtime=True)
    asr.process_chunk("new_tail", voiced[:320], is_speech=True, realtime=True)
    asr.finalize_utterance("new_tail")
    assert calls == [True, True, True, False]


@pytest.mark.parametrize("first_text", ["", "encoder"])
def test_qwen_realtime_retries_empty_partial_and_decodes_voiced_tail(
    monkeypatch: pytest.MonkeyPatch, first_text: str,
) -> None:
    asr = NemotronStreamingASR(device="cpu")
    asr._qwen_asr_model = object()
    decoded: list[int] = []

    def decode(state: Any) -> str:
        decoded.append(state.accumulated_samples)
        return "encoder" if len(decoded) > 1 else first_text

    monkeypatch.setattr(asr, "_run_qwen_asr_step", decode)
    frame = np.full(320, 1000, dtype=np.int16)
    for _ in range(65):
        asr.process_chunk("qwen", frame, is_speech=True, realtime=True, extract_features=False)
    assert decoded == [5120, 10240, 20480]
    assert asr.finalize_utterance("qwen").partial_text == "encoder"
    assert decoded == [5120, 10240, 20480, 20800]


def test_whisper_step_passes_attention_mask_and_long_token_budget() -> None:
    asr = NemotronStreamingASR(device="cpu")
    seen_proc_kwargs: dict[str, Any] = {}
    seen_gen_kwargs: dict[str, Any] = {}

    class _DummyProcessor:
        def __call__(self, _audio: np.ndarray, **kwargs: Any) -> SimpleNamespace:
            seen_proc_kwargs.update(kwargs)
            return SimpleNamespace(
                input_features=torch.zeros(1, 80, 3000),
                attention_mask=torch.ones(1, 3000, dtype=torch.long),
            )

        def batch_decode(self, _ids: Any, **_kwargs: Any) -> list[str]:
            return ["测试结果"]

    class _DummyModel:
        def parameters(self) -> Any:
            return iter([torch.zeros(1)])

        def generate(self, _feats: torch.Tensor, **kwargs: Any) -> list[list[int]]:
            seen_gen_kwargs.update(kwargs)
            return [[1, 2, 3]]

    asr._hf_asr_processor = _DummyProcessor()
    asr._hf_asr_model = _DummyModel()
    asr.process_chunk("long_budget", np.ones(1600, dtype=np.int16), is_speech=True, extract_features=False)
    out = asr.finalize_utterance("long_budget")
    assert out.partial_text == "测试结果"
    assert seen_proc_kwargs.get("return_attention_mask") is True
    assert "attention_mask" in seen_gen_kwargs
    assert seen_gen_kwargs["max_new_tokens"] >= 256


@pytest.mark.parametrize(("partial", "expected_ms", "stop", "continued_text"), [
    ("帮我看一下报错", 600, False, None),
    ("我想改一下那个", 1500, False, None),
    ("还是先看看，", 1500, False, None),
    ("目前这个是。", 1500, False, None),
    ("Help me open um", 1100, False, None),
    ("当我问完之后。", 2060, False, "当我问完之后，怎么提速？"),
    ("停下", 600, False, None),
    ("停下", 760, True, None),
    ("先停", 1580, True, "先停，我查一下日志。"),
])
def test_local_ws_adaptive_eot_and_fresh_partials(
    monkeypatch: pytest.MonkeyPatch, partial: str, expected_ms: int, stop: bool, continued_text: str | None,
) -> None:
    runtime = InferenceRuntimeManager()
    monkeypatch.setattr(runtime.asr, "_hf_asr_model", object())
    monkeypatch.setattr(runtime.asr, "active_backend", "transformers:fixture")
    def decode(state: Any, **_kwargs: Any) -> str:
        if continued_text and state.realtime_voiced_samples > 16 * 320:
            return continued_text
        return partial

    monkeypatch.setattr(runtime.asr, "_run_hf_whisper_step", decode)
    monkeypatch.setattr(runtime.vad, "score_frame", lambda pcm: float(np.any(pcm)))
    monkeypatch.setattr(runtime.turn_adapter, "step", lambda *_args, **_kwargs: SimpleNamespace(
        p_completion=0.01, p_floor_taking=0.99, p_non_floor_feedback=0, adapter_version="fixture", inference_time_ms=0,
    ))
    daemon = LocalAudioDaemon(headless=True)
    events = []
    with TestClient(create_app(runtime, audio_daemon=daemon)).websocket_connect("/ws/v1/voice") as ws:
        def send(kind: str, payload: dict[str, Any]) -> None:
            ws.send_json(make_event(kind, "eot", payload).model_dump())

        def frame(index: int, voiced: bool) -> None:
            ws.send_bytes(encode_audio_frame(
                stream_kind=StreamKind.MIC_INPUT, seq=index, pts_ms=(index + 1) * 20,
                sample_rate=16000, generation_tag=0, pcm16=np.full(320, 1000 if voiced else 0, dtype=np.int16),
            ))

        send("session.init", {"sample_rate": 16000, "audio_mode": "local_device"})
        ws.receive_json()  # local playback cursor acknowledges initialization
        if stop:
            daemon.enqueue_tts_pcm24k(
                np.full(24000, 10000, dtype=np.int16), turn_id="turn", generation_id="gen",
                generation_tag=1, char_start=0, char_end=2,
            )
        for index in range(16):
            frame(index, True)
        while True:
            event = ws.receive_json()
            events.append(event)
            if event["type"] == "asr.partial":
                break
        if stop:
            send("generation.cancel", {"generation_tag": 1, "reason": "partial_interrupt_cue"})
        # Report the first finalized frame without relying on wall-clock sleeps.
        original = runtime.asr.finalize_utterance
        finalized_at = []
        score = runtime.vad.score_frame
        frame_count = 16

        def count_score(pcm: np.ndarray) -> float:
            nonlocal frame_count
            frame_count += 1
            return score(pcm)

        def finalize(session: str) -> Any:
            finalized_at.append((frame_count - 16) * 20)
            return original(session)

        monkeypatch.setattr(runtime.vad, "score_frame", count_score)
        monkeypatch.setattr(runtime.asr, "finalize_utterance", finalize)
        resume = 47 if stop else 79  # 620 ms after a stop, 1260 ms inside an unfinished clause.
        for index in range(16, 128):
            frame(index, bool(continued_text) and resume <= index < resume + 10)
        send("model.switch", {"target": "sentinel"})
        while True:
            event = ws.receive_json()
            if event["type"] == "error":
                assert event["payload"]["code"] == "MODEL_SWITCH_ERROR"
                break
            events.append(event)
    partials = [event["payload"] for event in events if event["type"] == "asr.partial"]
    if os.getenv("VOICE_AGENT_REPLAY_REPORT") == "1":
        print(f"EOT_REPLAY {partial=!r} {stop=} {finalized_at=} partial_events={len(partials)}")
    assert finalized_at == [expected_ms]
    assert [p["text"] for p in partials] == ([partial, continued_text, continued_text] if continued_text else [partial])
    assert partials[0]["stability"] == 0
    assert partials[0]["speech_duration_ms"] == 300
    assert [event["payload"]["text"] for event in events if event["type"] == "asr.final"] == [continued_text or partial]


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


def test_output_health_counts_device_callbacks_only(monkeypatch: pytest.MonkeyPatch) -> None:
    callback: Any = None

    def open_stream(**kwargs: Any) -> SimpleNamespace:
        nonlocal callback
        callback = kwargs["callback"]
        return SimpleNamespace(start=lambda: None, stop=lambda: None, close=lambda: None)

    monkeypatch.setattr(sd, "OutputStream", open_stream)
    monkeypatch.setattr(sd, "query_devices", lambda *_: {"default_samplerate": 24000, "max_output_channels": 2})
    daemon = LocalAudioDaemon()
    daemon.enqueue_tts_pcm24k(
        np.full(480, 8192, dtype=np.int16),
        turn_id="turn", generation_id="output", generation_tag=1, char_start=0, char_end=2,
    )
    out = np.empty((480, 2), dtype=np.float32)
    callback(out, 480, None, SimpleNamespace(output_underflow=True))
    np.testing.assert_array_equal(out, 0.25)
    callback(out, 480, None, SimpleNamespace(output_underflow=False))
    observed = daemon.output_health
    run_id = observed.pop("run_id")
    assert observed == {"headless": False, "callbacks": 2, "active_callbacks": 1, "underflows": 1}
    daemon.close()

    daemon = LocalAudioDaemon(headless=True)
    daemon.drain_software_output(480)
    observed = daemon.output_health
    assert observed.pop("run_id") != run_id
    assert observed == {"headless": True, "callbacks": 0, "active_callbacks": 0, "underflows": 0}


@pytest.mark.parametrize(("pi_version", "barge"), [(0, None), (1, None), (1, "partial"), (1, "final")])
def test_latency_socket_records_local_turn_and_nonzero_device_output(
    monkeypatch: pytest.MonkeyPatch, pi_version: int, barge: str | None,
) -> None:
    runtime = InferenceRuntimeManager()
    monkeypatch.setattr(runtime.asr, "_hf_asr_model", object())
    monkeypatch.setattr(runtime.asr, "active_backend", "transformers:fixture")
    monkeypatch.setattr(runtime.asr, "_run_hf_whisper_step", lambda *_args, **_kwargs: "语音诊断")
    monkeypatch.setattr(runtime.vad, "score_frame", lambda pcm: float(np.any(pcm)))
    daemon = LocalAudioDaemon(headless=True)
    with (
        TestClient(create_app(runtime, audio_daemon=daemon)) as client,
        client.websocket_connect("/ws/v1/latency") as trace,
        client.websocket_connect("/ws/v1/voice") as voice,
    ):
        health = client.get("/health").json()
        assert health["latency_trace_version"] == 2
        assert health["interruption_trace_version"] == 1
        assert trace.receive_json() == {"kind": "ready"}
        voice.send_json(make_event("session.init", "trace-test", {
            "audio_mode": "local_device",
            **({"latency_trace_version": pi_version} if pi_version else {}),
        }).model_dump())
        voice.receive_json()  # Session initialization owns the playback device.
        if barge:
            daemon.enqueue_tts_pcm24k(
                np.full(24000, 1000, dtype=np.int16), turn_id="old", generation_id="old-reply",
                generation_tag=2, char_start=0, char_end=10,
            )
        for index in range(90):
            voice.send_bytes(encode_audio_frame(
                stream_kind=StreamKind.MIC_INPUT, seq=index, pts_ms=(index + 1) * 20,
                sample_rate=16000, generation_tag=0, pcm16=np.full(320, 1000 if index < 16 else 0, dtype=np.int16),
            ))
            if barge == "partial" and index == 15:
                while voice.receive_json()["type"] != "asr.partial":
                    pass
                voice.send_json(make_event("generation.cancel", "trace-test", {
                    "generation_tag": 2, "reason": "partial_interrupt_cue",
                }, generation_id="old-reply").model_dump())
        while (event := voice.receive_json())["type"] != "asr.final":
            pass
        trace_id = event["event_id"]
        stages = [trace.receive_json() for _ in range(3)]
        assert [mark["stage"] for mark in stages] == ["speech_end", "endpoint", "asr_final"]
        assert all(mark["traceId"] == trace_id and "text" not in mark for mark in stages)
        assert stages[0]["piTraceVersion"] == pi_version
        assert event["payload"].get("trace_id") == (trace_id if pi_version else None)
        if not pi_version:
            return
        if barge:
            if barge == "final":
                voice.send_json(make_event("generation.cancel", "trace-test", {
                    "generation_tag": 2, "reason": "final decision", "barge_in_trace_id": trace_id,
                }, generation_id="old-reply").model_dump())
            onset, stop = [trace.receive_json() for _ in range(2)]
            assert onset["stage"] == "barge_start"
            assert stop["stage"] == "barge_stop" and stop["code"] == barge
            assert onset["traceId"] == stop["traceId"] == trace_id
            assert stop["generationId"] == "old-reply"
            assert daemon.current_cursor().mode == "idle"
            assert "text" not in stop
        voice.send_json(make_event("latency.mark", "trace-test", {
            "trace_id": trace_id, "stage": "submitted",
        }).model_dump())
        assert trace.receive_json()["stage"] == "submitted"
        daemon.enqueue_tts_pcm24k(
            np.array([0, 0, 16384, 16384], dtype=np.int16),
            turn_id="turn", generation_id="reply", generation_tag=1, char_start=0, char_end=3,
            sentence_index=0, trace_id=trace_id,
        )
        assert np.all(daemon._pull_output_samples(2, output_start_ms=1000) == 0)
        assert np.all(daemon._pull_output_samples(2, output_start_ms=1001) == 0.5)
        assert trace.receive_json() == {"traceId": trace_id, "stage": "audio_out", "atMs": 1001.0, "segment": 0}


def test_local_playback_profile_and_config_control_energy_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = InferenceRuntimeManager()
    runtime.config.setdefault("audio", {})["aec_enabled"] = False
    assert not create_app(runtime).state.audio_daemon.aec_active

    daemon = LocalAudioDaemon(headless=True)
    with TestClient(create_app(runtime, audio_daemon=daemon)).websocket_connect("/ws/v1/voice") as ws:
        def set_profile(profile: str | None, output_device: int | None = None) -> None:
            ws.send_json(make_event("session.init", "local", {
                "sample_rate": 16000, "audio_mode": "local_device", "playback_profile": profile,
                "output_device": output_device,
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
        monkeypatch.setattr(daemon, "headless", False)
        monkeypatch.setattr(sd, "query_devices", lambda device, kind: {
            "name": {
                None: "耳机 (Realtek(R) Audio)",
                25: "Headphones (Realtek(R) Audio)",
                30: "Speakers (Realtek(R) Audio)",
            }[device],
        })
        set_profile(None)
        np.testing.assert_array_equal(daemon._apply_aec_attenuation(weak), weak)
        set_profile("speakers")
        np.testing.assert_allclose(daemon._apply_aec_attenuation(weak), weak * 0.08)
        set_profile(None, output_device=25)
        np.testing.assert_array_equal(daemon._apply_aec_attenuation(weak), weak)
        set_profile(None, output_device=30)
        np.testing.assert_allclose(daemon._apply_aec_attenuation(weak), weak * 0.08)
        set_profile("headphones", output_device=30)
        np.testing.assert_array_equal(daemon._apply_aec_attenuation(weak), weak)
    assert daemon.aec_active
