"""Python unit & integration tests for inference, causal training, registry, and evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from starlette.testclient import TestClient

from evaluation.asr.metrics import evaluate_asr_predictions
from evaluation.end_to_end.benchmark import (
    SYSTEM_SCENARIOS,
    ExperimentManifest,
    PerformanceProfileSnapshot,
    compare_before_after_optimization,
)
from evaluation.interruption.metrics import compute_erle_db, evaluate_interruption
from evaluation.tts.metrics import evaluate_tts_samples
from evaluation.turn_taking.metrics import evaluate_turn_taking
from inference.protocol import StreamKind, decode_audio_frame, encode_audio_frame, make_event
from inference.server import create_app
from inference.turn_adapter.baselines import FixedSilenceBaseline, SmartTurnBaseline
from inference.turn_adapter.model import CausalTurnGRU, TurnAdapterConfig
from inference.turn_adapter.predictor import TurnAdapterPredictor
from training.asr.finetune import AsrFinetuneSpec, augment_waveform, check_general_wer_regression
from training.registry import CheckpointRecord, CheckpointRegistry
from training.tts.finetune import (
    TtsFinetuneSpec,
    audit_tts_recording,
    verify_finetune_beats_zeroshot,
)
from training.turn_adapter.dataset import (
    generate_synthetic_turn_dataset,
    load_real_dialogue_jsonl,
    split_by_session,
)
from training.turn_adapter.train import (
    TurnAblationSpec,
    run_turn_ablation_grid,
    train_turn_adapter,
    verify_streaming_causality,
)


def test_binary_protocol_roundtrip_and_validation() -> None:
    pcm = np.array([0, 1000, -1000, 32767, -32768], dtype="<i2")
    raw = encode_audio_frame(
        stream_kind=StreamKind.MIC_INPUT,
        seq=5,
        pts_ms=42.25,
        sample_rate=16000,
        generation_tag=0,
        pcm16=pcm,
    )
    decoded = decode_audio_frame(raw)
    assert decoded.stream_kind == StreamKind.MIC_INPUT
    assert decoded.seq == 5
    assert decoded.sample_rate == 16000
    assert np.array_equal(decoded.pcm16, pcm)

    with pytest.raises(ValueError, match="too short"):
        decode_audio_frame(b"short")
    with pytest.raises(ValueError, match="magic"):
        decode_audio_frame(b"\x00\x00" + raw[2:])


def test_causal_turn_gru_strict_streaming_equivalence_and_training(tmp_path: Path) -> None:
    model = CausalTurnGRU(TurnAdapterConfig(encoder_feature_dim=64, hidden_dim=128, num_layers=2))
    # Voice-Light scale lightweight adapter (~150k-250k params).
    assert 100_000 < model.parameter_count() < 300_000
    assert verify_streaming_causality(model, feature_dim=64, seq_len=20) < 1e-5

    samples = generate_synthetic_turn_dataset(num_sessions=24, seq_len=30, feature_dim=64, seed=7)
    train_s, val_s, test_s = split_by_session(samples)
    train_ids = {s.session_id for s in train_s}
    val_ids = {s.session_id for s in val_s}
    test_ids = {s.session_id for s in test_s}
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    ckpt_path = tmp_path / "causal_gru_test.pt"
    result = train_turn_adapter(
        samples,
        output_path=ckpt_path,
        epochs=6,
        batch_size=8,
        device="cpu",
    )
    assert ckpt_path.exists()
    assert result.causality_max_diff < 1e-5
    assert result.test_f1_by_head["completion"] > 0.5

    # Reload into live inference predictor & register into CheckpointRegistry.
    predictor = TurnAdapterPredictor(checkpoint_path=str(ckpt_path), device="cpu")
    reg = CheckpointRegistry(tmp_path / "registry.json")
    reg.register(
        CheckpointRecord(
            checkpoint_id="ckpt_turn_1",
            model_type="turn_adapter",
            path=str(ckpt_path),
            experiment_id="TURN-A4",
            git_commit="test",
            metrics=result.test_f1_by_head,
        ),
        promote=True,
    )
    assert reg.get_active("turn_adapter") == str(ckpt_path)
    assert predictor.adapter_version == "causal_gru_test"


def test_fastapi_server_health_and_websocket_full_duplex() -> None:
    app = create_app()
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert "asr" in body["models"]

    with client.websocket_connect("/ws/v1/voice") as ws:
        ws.send_text(
            make_event("session.init", "py_sess_1", {"sample_rate": 16000}).model_dump_json()
        )
        # Send 20ms frame -> expect at least turn.prediction (and vad.start if speech detected).
        t = np.arange(320, dtype=np.float32) / 16000.0
        voiced = (np.sin(2 * np.pi * 240 * t) * 14000).astype("<i2")
        ws.send_bytes(
            encode_audio_frame(
                stream_kind=StreamKind.MIC_INPUT,
                seq=1,
                pts_ms=20.0,
                sample_rate=16000,
                generation_tag=0,
                pcm16=voiced,
            )
        )
        ev1 = json.loads(ws.receive_text())
        assert ev1["type"] in {"vad.start", "turn.prediction"}
        if ev1["type"] == "vad.start":
            ev2 = json.loads(ws.receive_text())
            assert ev2["type"] == "turn.prediction"

        # Trigger streaming TTS synthesis -> receive JSON tts.chunk + binary 24kHz PCM frame.
        ws.send_text(
            make_event(
                "tts.synthesize",
                "py_sess_1",
                {
                    "sentence_index": 0,
                    "text": "Hello from local TTS.",
                    "char_start": 0,
                    "char_end": 21,
                    "generation_tag": 9,
                    "speaker_profile": "default",
                },
                turn_id="turn_0001",
                generation_id="gen_9",
            ).model_dump_json()
        )
        tts_meta = json.loads(ws.receive_text())
        tts_bin = ws.receive_bytes()
        assert tts_meta["type"] == "tts.chunk"
        assert tts_meta["payload"]["generation_tag"] == 9
        decoded_tts = decode_audio_frame(tts_bin)
        assert decoded_tts.stream_kind == StreamKind.TTS_OUTPUT
        assert decoded_tts.sample_rate == 24000
        assert decoded_tts.generation_tag == 9

        # Cancel generation_tag=10 BEFORE tts.synthesize arrives -> must be skipped cleanly.
        ws.send_text(
            make_event(
                "generation.cancel",
                "py_sess_1",
                {
                    "target_generation_id": "gen_10",
                    "generation_tag": 10,
                    "reason": "user_interruption",
                    "audible_cursor_chars": 0,
                },
            ).model_dump_json()
        )
        ws.send_text(
            make_event(
                "tts.synthesize",
                "py_sess_1",
                {
                    "sentence_index": 0,
                    "text": "This stale sentence must never synthesize.",
                    "char_start": 0,
                    "char_end": 42,
                    "generation_tag": 10,
                    "speaker_profile": "default",
                },
                turn_id="turn_0001",
                generation_id="gen_10",
            ).model_dump_json()
        )
        # Follow immediately with active generation_tag=11 -> next TTS chunk must be tag 11.
        ws.send_text(
            make_event(
                "tts.synthesize",
                "py_sess_1",
                {
                    "sentence_index": 0,
                    "text": "Active sentence.",
                    "char_start": 0,
                    "char_end": 16,
                    "generation_tag": 11,
                    "speaker_profile": "default",
                },
                turn_id="turn_0002",
                generation_id="gen_11",
            ).model_dump_json()
        )
        # Drain remaining chunks from tag 9 until tag 11 arrives; tag 10 must never appear.
        seen_tags: list[int] = []
        for _ in range(30):
            meta = json.loads(ws.receive_text())
            _raw_audio = ws.receive_bytes()
            if meta["type"] == "tts.chunk":
                tag = meta["payload"]["generation_tag"]
                seen_tags.append(tag)
                if tag == 11:
                    break
        assert 10 not in seen_tags
        assert 11 in seen_tags


def test_training_gates_and_evaluation_metrics_suite(tmp_path: Path) -> None:
    # ASR evaluation + general-set WER regression gate.
    asr_report = evaluate_asr_predictions(
        ["open the browser", "check gpu memory"],
        ["open the browser", "check cpu memory"],
        command_flags=[True, True],
        audio_durations_s=[1.5, 1.5],
        compute_times_s=[0.15, 0.15],
    )
    assert asr_report.wer > 0.0
    assert asr_report.mean_rtf == pytest.approx(0.1, abs=1e-4)
    assert check_general_wer_regression(0.05, 0.055)["passed"] is True
    assert check_general_wer_regression(0.05, 0.09)["passed"] is False

    # Waveform augmentation stays clipped inside [-1, 1].
    aug = augment_waveform(np.ones(1600, dtype=np.float32) * 0.5, snr_db=15.0)
    assert float(np.max(np.abs(aug))) <= 1.0

    # Turn-taking & interruption metrics + ERLE.
    tt = evaluate_turn_taking(
        [True, False, True, False],
        [True, False, True, True],
        is_mid_pause=[False, True, False, True],
        decision_latencies_ms=[180.0, 210.0],
    )
    assert tt.eot_recall == 1.0
    assert tt.false_cutoff_rate == 0.5

    inter = evaluate_interruption(
        ["interruption", "backchannel", "noise", "interruption"],
        [True, False, False, True],
        stop_latencies_ms=[220.0, 310.0],
    )
    assert inter.interruption_recall == 1.0
    assert inter.backchannel_false_cancel_rate == 0.0
    assert compute_erle_db(np.ones(1000) * 0.5, np.ones(1000) * 0.05) > 19.0

    # TTS audit + zero-shot comparison gate.
    clean_tone = np.sin(np.linspace(0, 100, 24000 * 2, dtype=np.float32)) * 0.25
    assert audit_tts_recording(clean_tone, 24000).accepted is True
    assert verify_finetune_beats_zeroshot(0.80, 0.85, 0.03, 0.03)["passed"] is True
    assert verify_finetune_beats_zeroshot(0.80, 0.79, 0.03, 0.03)["passed"] is False

    tts_eval = evaluate_tts_samples(
        ["hello world"],
        ["hello world"],
        ref_embeddings=[np.array([1.0, 0.0])],
        gen_embeddings=[np.array([0.9, 0.1])],
        ttfa_ms_list=[240.0],
        rtf_list=[0.25],
    )
    assert tts_eval.cer == 0.0
    assert tts_eval.mean_speaker_similarity > 0.9

    # Experiment manifest preserves negative results cleanly.
    assert len(SYSTEM_SCENARIOS) == 10
    manifest = ExperimentManifest(
        experiment_id="TURN-A4-neg",
        dataset_version="synth-v1",
        split_hash="abc123",
        model_checkpoints={"turn_adapter": None},
        hyperparameters={"lr": 3e-3},
        metrics={"eot_f1": 0.61},
        conclusion="Did not outperform Smart Turn baseline; retained hybrid fallback.",
        beats_baseline=False,
    )
    out = manifest.save(tmp_path / "exp_manifest.json")
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["beats_baseline"] is False
    assert "hybrid fallback" in loaded["conclusion"]


def test_turn_baselines_ablation_multitap_and_perf_comparison(tmp_path: Path) -> None:
    import torch

    # 1. Multi-layer encoder tap fusion (B, K=2, T=6, D=32) works causally.
    tap_model = CausalTurnGRU(
        TurnAdapterConfig(encoder_feature_dim=32, hidden_dim=64, num_layers=1, num_encoder_taps=2)
    )
    multi_taps = torch.randn(1, 2, 6, 32)
    pb = torch.zeros(1, 6, 1)
    logits, _ = tap_model(multi_taps, pb)
    assert logits.shape == (1, 6, 3)

    # Whisper supplies two taps even with a single-tap checkpoint.
    predictor = TurnAdapterPredictor(TurnAdapterConfig(encoder_feature_dim=32), device="cpu")
    multi = predictor.step("whisper", multi_taps, assistant_speaking=False)
    top = predictor.step("single", multi_taps[:, -1], assistant_speaking=False)
    assert multi.p_completion == pytest.approx(top.p_completion)
    assert multi.p_floor_taking == pytest.approx(top.p_floor_taking)

    # 2. FixedSilenceBaseline & SmartTurnBaseline match (T, 3) output contract.
    samples = generate_synthetic_turn_dataset(num_sessions=12, seq_len=24, feature_dim=32, seed=11)
    s0 = samples[0]
    fixed_probs = FixedSilenceBaseline().predict_sequence(s0.encoder_features, s0.playback_state)
    smart_probs = SmartTurnBaseline().predict_sequence(s0.encoder_features, s0.playback_state)
    assert fixed_probs.shape == (24, 3)
    assert smart_probs.shape == (24, 3)

    # 3. Real dialogue JSONL loader + GRU layer/width ablation grid.
    np.save(tmp_path / "f0.npy", s0.encoder_features)
    np.save(tmp_path / "p0.npy", s0.playback_state)
    np.save(tmp_path / "l0.npy", s0.labels)
    manifest_file = tmp_path / "real_turns.jsonl"
    manifest_file.write_text(
        json.dumps(
            {
                "session_id": "real_01",
                "features_npy": "f0.npy",
                "playback_npy": "p0.npy",
                "labels_npy": "l0.npy",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    loaded_real = load_real_dialogue_jsonl(manifest_file)
    assert len(loaded_real) == 1 and loaded_real[0].session_id == "real_01"

    ablation_res = run_turn_ablation_grid(
        [
            TurnAblationSpec(name="gru_1x32", hidden_dim=32, num_layers=1),
            TurnAblationSpec(name="gru_2x64", hidden_dim=64, num_layers=2),
        ],
        samples,
        tmp_path / "ablations",
        epochs=2,
        device="cpu",
    )
    assert ablation_res["gru_2x64"].parameter_count > ablation_res["gru_1x32"].parameter_count

    # 4. Fine-tune specs & 6-metric before/after hardware optimization comparison.
    asr_spec = AsrFinetuneSpec(experiment_id="ASR-A2", direction="domain_vocab", method="lora")
    tts_spec = TtsFinetuneSpec(experiment_id="TTS-A2", speaker_id="spk_01", mode="speaker_finetune")
    assert asr_spec.lora_rank == 16 and tts_spec.speaker_id == "spk_01"

    before = PerformanceProfileSnapshot(
        label="fp32_eager",
        asr_rtf=0.38,
        tts_ttfa_ms=540.0,
        e2e_latency_p50_ms=1780.0,
        e2e_latency_p95_ms=2650.0,
        barge_in_latency_p95_ms=240.0,
        peak_vram_mb=7420.0,
        false_interruption_rate=0.08,
    )
    after = PerformanceProfileSnapshot(
        label="bf16_cached_stream",
        asr_rtf=0.16,
        tts_ttfa_ms=260.0,
        e2e_latency_p50_ms=940.0,
        e2e_latency_p95_ms=1490.0,
        barge_in_latency_p95_ms=135.0,
        peak_vram_mb=5180.0,
        false_interruption_rate=0.03,
    )
    comp = compare_before_after_optimization(before, after)
    assert comp["delta"]["e2e_latency_p50_ms"] < 0
    assert comp["delta"]["peak_vram_mb"] < 0


def test_dictation_endpoints_and_headless_start_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    import base64

    from inference.runtime_manager import pcm16_to_wav_bytes

    monkeypatch.setenv("VOICE_AGENT_HEADLESS_AUDIO", "1")
    app = create_app()
    client = TestClient(app)

    start_res = client.post("/v1/dictation/start", json={})
    assert start_res.status_code == 200
    assert start_res.json()["recording"] is True

    stop_res = client.post("/v1/dictation/stop")
    assert stop_res.status_code == 200
    assert "text" in stop_res.json()

    pcm = (np.sin(2 * np.pi * 240 * np.arange(3200, dtype=np.float32) / 16000.0) * 12000).astype("<i2")
    wav_b64 = base64.b64encode(pcm16_to_wav_bytes(pcm, 16000)).decode("ascii")
    transcribe_res = client.post("/v1/dictation/transcribe", json={"audio_base64": wav_b64})
    assert transcribe_res.status_code == 200
    body = transcribe_res.json()
    assert body["duration_ms"] == pytest.approx(200.0, abs=1.0)
    assert isinstance(body["text"], str)


def test_asr_simplified_chinese_normalization_cache_confinement_and_no_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os

    from inference.asr.nemotron_streaming import (
        DEFAULT_WHISPER_MODEL,
        DEFAULT_ZH_SIMPLIFIED_PROMPT,
        NemotronStreamingASR,
        normalize_asr_text,
    )
    from inference.model_hub import MODELS_ROOT, configure_local_model_caches

    assert normalize_asr_text("  為什麼輸出的文字是繁體  ", language="zh") == "为什么输出的文字是繁体"
    assert normalize_asr_text("給我重點講講encoder的模塊", language="zh") == "给我重点讲讲encoder的模块"
    assert normalize_asr_text("Transformer的注意力機制", language="zh") == "Transformer的注意力机制"

    # Opt-out flag preserves original script; non-zh language is untouched.
    monkeypatch.setenv("VOICE_AGENT_ASR_SIMPLIFIED_ZH", "0")
    assert normalize_asr_text("為什麼", language="zh") == "為什麼"
    monkeypatch.delenv("VOICE_AGENT_ASR_SIMPLIFIED_ZH", raising=False)
    assert normalize_asr_text("為什麼", language="en") == "為什麼"

    # External C-drive cache env vars must be redirected strictly under <repo>/models.
    for key in ("HF_HOME", "HUGGINGFACE_HUB_CACHE", "TORCH_HOME", "NEMO_CACHE_DIR", "XDG_CACHE_HOME"):
        monkeypatch.setenv(key, r"C:\Users\someone\.cache\external")
    resolved = configure_local_model_caches()
    for key, val in resolved.items():
        assert Path(val).resolve().is_relative_to(MODELS_ROOT.resolve())
        assert os.environ[key] == val

    # Unloaded ASR emits empty string (no fake placeholder), caches zh prompt_ids, and fails loudly
    # if the configured Whisper model cannot be loaded.
    calls: list[str] = []

    class _DummyProcessor:
        def get_prompt_ids(self, text: str, return_tensors: str = "pt") -> list[int]:
            calls.append(text)
            return [50361, 100, 200]

    asr = NemotronStreamingASR(device="cpu", load_heavy_model=False)
    assert asr.model_id == DEFAULT_WHISPER_MODEL
    assert asr.active_backend == "unloaded"
    assert asr.process_chunk("s", np.full(1600, 1000, dtype=np.int16), is_speech=True).partial_text == ""
    asr._hf_asr_processor = _DummyProcessor()
    p1 = asr._get_hf_prompt_ids("zh")
    p2 = asr._get_hf_prompt_ids("zh")
    assert p1 is not None and p1 is p2 and calls == [DEFAULT_ZH_SIMPLIFIED_PROMPT]
    assert asr._get_hf_prompt_ids("en") is None

    with pytest.raises(RuntimeError, match="Whisper"):
        NemotronStreamingASR(model_id="nonexistent/whisper-missing", device="cpu", load_heavy_model=True)


def test_multi_asr_engine_dispatch_and_runtime_hot_swap(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from inference.asr.nemotron_streaming import NemotronStreamingASR
    from inference.runtime_manager import InferenceRuntimeManager

    # 1. Verify Qwen3-ASR and SenseVoice dispatch paths through _run_asr_step & finalize_utterance.
    asr = NemotronStreamingASR(device="cpu", load_heavy_model=False)

    class _DummyQwen:
        def transcribe(self, audio: tuple[np.ndarray, int], language: str | None = None) -> list[Any]:
            assert audio[1] == 16000
            return [SimpleNamespace(text="  解釋一下Transformer和encoder的區別  ", language="Chinese")]

    asr._qwen_asr_model = _DummyQwen()
    asr.asr_engine = "qwen3_asr"
    asr.active_backend = "qwen-asr:Qwen/Qwen3-ASR-0.6B"
    asr.process_chunk("q1", np.full(3200, 1000, dtype=np.int16), is_speech=True, extract_features=False)
    out_q = asr.finalize_utterance("q1")
    assert out_q.partial_text == "解释一下Transformer和encoder的区别"

    class _DummyStream:
        def __init__(self) -> None:
            self.result = SimpleNamespace(text="給我重點講講encoder的模塊")

        def accept_waveform(self, sr: int, audio: np.ndarray) -> None:
            assert sr == 16000 and audio.size > 0

    class _DummySenseVoice:
        def create_stream(self) -> _DummyStream:
            return _DummyStream()

        def decode_stream(self, _stream: _DummyStream) -> None:
            pass

    asr.unload_models()
    asr._sensevoice_recognizer = _DummySenseVoice()
    asr.asr_engine = "sensevoice"
    asr.active_backend = "sherpa-onnx:sensevoice-small"
    asr.process_chunk("s1", np.full(3200, 1000, dtype=np.int16), is_speech=True, extract_features=False)
    out_s = asr.finalize_utterance("s1")
    assert out_s.partial_text == "给我重点讲讲encoder的模块"

    # 2. Verify InferenceRuntimeManager registry & hot-swap across all 4 ASR engines (no heavy load in pytest).
    monkeypatch.setenv("VOICE_AGENT_LOAD_HEAVY_MODELS", "0")
    mgr = InferenceRuntimeManager()
    reg = mgr.list_registry()
    asr_cids = {c["checkpoint_id"] for c in reg["checkpoints"] if c["model_type"] == "asr"}
    assert {
        "asr-base-default",
        "asr-qwen3-0.6b",
        "asr-whisper-large-v3-turbo",
        "asr-sensevoice-onnx",
    }.issubset(asr_cids)

    for engine, expected_cid in (
        ("qwen3_asr", "asr-qwen3-0.6b"),
        ("qwen3_gguf", "asr-qwen3-gguf-q4"),
        ("whisper_turbo", "asr-whisper-large-v3-turbo"),
        ("sensevoice", "asr-sensevoice-onnx"),
        ("whisper_base", "asr-base-default"),
    ):
        snap = mgr.activate_checkpoint("asr_engine", engine)
        assert snap["asr_engine"] == engine
        assert snap["active_ids"]["asr"] == expected_cid
        assert snap["models"]["asr"]["engine"] == engine

    with pytest.raises(ValueError, match="Invalid asr engine"):
        mgr.activate_checkpoint("asr_engine", "nonexistent_asr")


def test_turn_adapter_onnx_fast_path_and_equivalence() -> None:
    import torch

    ckpt = Path("models/turn_adapter/causal_gru_best.pt")
    onnx_file = ckpt.with_suffix(".onnx")
    if not (ckpt.is_file() and onnx_file.is_file()):
        pytest.skip("causal_gru_best.onnx not present")

    onnx_pred = TurnAdapterPredictor(checkpoint_path=str(ckpt), device="cpu", prefer_onnx=True)
    torch_pred = TurnAdapterPredictor(checkpoint_path=str(ckpt), device="cpu", prefer_onnx=False)
    assert onnx_pred.backend_name == "onnx"
    assert torch_pred.backend_name == "torch"
    assert onnx_pred.parameter_count() == torch_pred.model.parameter_count()

    x = torch.randn(1, 2, 4, 128)
    p_onnx = onnx_pred.step("s_eq", x, assistant_speaking=True)
    p_torch = torch_pred.step("s_eq", x, assistant_speaking=True)
    assert p_onnx.p_completion == pytest.approx(p_torch.p_completion, abs=1e-4)
    assert p_onnx.p_floor_taking == pytest.approx(p_torch.p_floor_taking, abs=1e-4)
    assert p_onnx.p_non_floor_feedback == pytest.approx(p_torch.p_non_floor_feedback, abs=1e-4)
