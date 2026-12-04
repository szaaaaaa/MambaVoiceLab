import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from evaluation.acceptance import PROTOCOL as ACCEPTANCE_PROTOCOL
from evaluation.acceptance import audit_tts, keys
from evaluation.asr.build_qwen3_corpus import read_rows, sha256
from evaluation.end_to_end.build_conversations import build as build_conversations
from evaluation.end_to_end.build_system_corpus import annotated_segment
from evaluation.end_to_end.capture_loopback import capture
from evaluation.end_to_end.import_recordings import FIELDS, import_recordings, write_table
from evaluation.end_to_end.run_pi_replay import gpu_memory_summary, prepare_reviewed, stability
from evaluation.end_to_end.score_loopback import acceptance_gate, calibrate, measure, paired_reports, score
from evaluation.end_to_end.score_stability import score as score_stability
from evaluation.end_to_end.windows_gpu_memory import process_total
from evaluation.tts.benchmark import read_prompts, timing_percentiles
from evaluation.tts.build_seed_prompts import choose
from evaluation.tts.panel import DIMENSIONS, export_panel, score_panel
from evaluation.tts.seed_score import SEED_REVISION, SEED_SHA256, assemble_reports, compare_reports
from inference.audio_io import LocalAudioDaemon, SoftwarePlaybackSpan


def test_loopback_capture_preserves_samples_and_rejects_overflow(tmp_path, monkeypatch):
    class Input:
        overflow = False

        def __init__(self, **settings):
            assert settings == dict(device=3, channels=2, samplerate=16000, dtype="int16")

        def __enter__(self):
            return self

        def __exit__(self, *error):
            pass

        def read(self, frames):
            return np.tile([100, -200], (frames, 1)).astype(np.int16).tobytes(), self.overflow

    device = SimpleNamespace(
        query_devices=lambda *_: dict(default_samplerate=16000, max_input_channels=2, name="fixture", hostapi=0),
        query_hostapis=lambda _: {"name": "fixture-api"},
        RawInputStream=Input,
    )
    monkeypatch.setitem(sys.modules, "sounddevice", device)
    out = tmp_path / "good"
    result = capture(3, 0.11, out)
    pcm, rate = sf.read(out / result["audio"], dtype="int16")
    assert rate == 16000 and pcm.shape == (1760, 2)
    assert np.all(pcm == [100, -200])
    assert result["sha256"] == sha256(out / "capture.wav")
    Input.overflow = True
    failed = tmp_path / "failed"
    with pytest.raises(RuntimeError, match="Input lost samples at frame 0"):
        capture(3, 0.11, failed)
    assert not list(failed.iterdir())


def test_hardware_stability_requires_three_independent_runs_and_prioritizes_underflow(tmp_path):
    policy = tmp_path / "policy.json"
    policy.write_text(
        json.dumps(
            {
                "stability": dict(
                    minimum_runs=3,
                    minimum_seconds=1800,
                    minimum_active_callbacks=1,
                    max_underflows=0,
                    input_device_name="fixture-input",
                )
            }
        ),
        encoding="utf-8",
    )
    lock = tmp_path / "lock.json"
    lock.write_text(
        json.dumps(
            dict(
                protocol=ACCEPTANCE_PROTOCOL,
                policy_sha256=sha256(policy),
                audit={"used_inventory_hashes": ["used"]},
                candidate="whisper_turbo:melo",
            )
        ),
        encoding="utf-8",
    )
    models = {
        "asr": {"engine": "whisper_turbo", "backend": "transformers"},
        "tts": {"engine": "melo", "backend": "sherpa-onnx-melo"},
    }
    rows = []
    for index in range(3):
        stem = f"fixture-{index}"
        wav = tmp_path / f"{stem}.wav"
        sf.write(wav, np.full((18000, 2), index + 100, dtype=np.int16), 10, subtype="PCM_16")
        metadata = tmp_path / f"{stem}.json"
        metadata.write_text(
            json.dumps(
                dict(
                    protocol="voice-agent-two-channel-capture-v1",
                    device_name="fixture-input",
                    audio=wav.name,
                    sha256=sha256(wav),
                    frames=18000,
                    rate_hz=10,
                )
            ),
            encoding="utf-8",
        )
        health = dict(run_id=stem, headless=False, callbacks=0, active_callbacks=0, underflows=0)
        rows.append(
            dict(
                id=stem,
                capture=metadata.name,
                capture_sha256=sha256(metadata),
                acceptance_lock_sha256=sha256(lock),
                before_health=dict(models=models, audio_output=health),
                after_health=dict(models=models, audio_output=dict(health, callbacks=2, active_callbacks=1)),
            )
        )
    manifest = tmp_path / "stability.jsonl"

    def verdict(data):
        manifest.write_text("".join(json.dumps(row) + "\n" for row in data), encoding="utf-8")
        return score_stability(manifest, lock, policy)["verdict"]

    assert verdict(rows[:2]) == "insufficient_evidence"
    assert verdict(rows) == "passed"
    rows[2]["after_health"]["audio_output"]["underflows"] = 1
    assert verdict(rows) == "failed"


def test_panel_reverses_each_listener_mapping_and_rejects_duplicate_sheets(tmp_path):
    prompts = [{"id": "a", "category": "zh", "text": "听一听"}, {"id": "b", "category": "zh", "text": "请继续"}]
    selection = tmp_path / "listening.tsv"
    write_table(selection, ("id", "category", "text"), prompts)
    used = tmp_path / "used.tsv"
    write_table(used, ("id", "category", "text"), [dict(id="past", category="zh", text="先核对配置")])
    policy = tmp_path / "policy.json"
    policy.write_text(
        json.dumps(
            {
                "listening": {
                    "minimum_listeners": 3,
                    "minimum_prompt_groups": 2,
                    "metrics": {"naturalness": {"max_regression": 0.2, "minimum_gain": 0.2}},
                }
            }
        ),
        encoding="utf-8",
    )
    lock_path = tmp_path / "lock.json"
    lock = dict(
        protocol=ACCEPTANCE_PROTOCOL,
        code_sha256="fixture-code",
        baseline="whisper_base:melo",
        candidate="whisper_base:qwen3",
        policy_sha256=sha256(policy),
        listening=audit_tts(selection, [used]),
    )
    lock_path.write_text(json.dumps(lock), encoding="utf-8")
    for label, side in (("old", "baseline"), ("new", "candidate")):
        folder = tmp_path / label
        folder.mkdir()
        rows = []
        for prompt in prompts:
            wav = folder / f"{prompt['id']}.wav"
            sf.write(wav, np.ones(640, dtype=np.int16), 16000 if label == "old" else 44100)
            rows.append(dict(prompt, wav=wav.name, sha256=sha256(wav)))
        synthesis = dict(
            rows=rows,
            acceptance_lock_sha256=sha256(lock_path),
            acceptance_side=side,
            code_sha256=lock["code_sha256"],
            prompts_sha256=sha256(selection),
            engine=lock[side].split(":")[1],
        )
        (folder / "synthesis.json").write_text(json.dumps(synthesis), encoding="utf-8")
    out = tmp_path / "panel"
    export_panel(tmp_path / "old", tmp_path / "new", selection, out, 3, lock_path)
    key_path = out / "key.json"
    key = json.loads(key_path.read_text(encoding="utf-8"))
    sheets = []
    for listener, mapping in key["listeners"].items():
        assert {pair["baseline"] for pair in mapping.values()} == {"a", "b"}
        directory = out / "listening" / listener
        assert {sf.info(path).samplerate for path in directory.glob("*.wav")} == {24000}
        with (directory / "ratings.tsv").open(encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file, delimiter="\t")
            fields, rows = reader.fieldnames, list(reader)
        for row in rows:
            old = mapping[row["pair"]]["baseline"]
            new = "b" if old == "a" else "a"
            for dimension in DIMENSIONS:
                row[f"{dimension}_{old}"] = 3
                row[f"{dimension}_{new}"] = 5
            row["preference"] = new
        sheet = directory / "completed.tsv"
        write_table(sheet, fields, rows)
        sheets.append(sheet)
    report = score_panel(key_path, sheets)
    assert report["listeners"] == 3
    assert report["preferences"] == {"baseline": 0, "candidate": 6, "tie": 0}
    assert report["scores"]["naturalness"]["ci95"] == [2.0, 2.0]
    with pytest.raises(ValueError, match="Duplicate or unknown listener"):
        score_panel(key_path, [sheets[0], sheets[0], sheets[2]])
    accepted = score_panel(key_path, sheets, lock_path, policy)
    assert accepted["listening_decision"]["verdict"] == "improved"
    assert accepted["rating_sheet_sha256"] == [sha256(sheet) for sheet in sheets]
    with pytest.raises(ValueError, match="repeats or overlaps"):
        audit_tts(selection, [selection])
    with pytest.raises(ValueError, match="frozen baseline"):
        export_panel(tmp_path / "new", tmp_path / "old", selection, tmp_path / "swapped", 3, lock_path)
    (sheets[0].parent / "pair-001-a.wav").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Listening audio changed"):
        score_panel(key_path, sheets, lock_path, policy)


def test_import_preserves_original_identity_and_resampled_reviewed_anchor(tmp_path):
    capture = tmp_path / "voice.wav"
    sf.write(capture, np.column_stack((np.zeros(9600), np.full(9600, 0.25))), 48000)
    sheet = tmp_path / "annotations.tsv"
    record = dict(
        sample_id="mic-1",
        split="acceptance",
        speaker_id="speaker-1",
        session_id="held-session",
        text_group_id="held-task",
        action="respond",
        audio=capture.name,
        channel="1",
        speech_start_ms=20,
        speech_end_ms=160,
        reference="说一下 encoder",
        reviewed="yes",
    )
    write_table(sheet, FIELDS, [record])
    manifest = import_recordings(sheet, tmp_path / "normalized")
    derived = json.loads(manifest.read_text(encoding="utf-8"))
    assert derived["source_sha256"] == sha256(capture)
    assert derived["speech_start_sample"] == 320 and derived["speech_end_sample"] == 2560
    out = tmp_path / "replay"
    out.mkdir()
    (case,) = prepare_reviewed(manifest, out, "acceptance")
    assert case["speech_end_sample"] == 7360
    assert sf.info(capture).samplerate == 48000

    pause = dict(record, action="wait_then_respond", pause_start_ms=60, pause_end_ms=120)
    write_table(tmp_path / "pause.tsv", FIELDS, [pause])
    pause_manifest = import_recordings(tmp_path / "pause.tsv", tmp_path / "normalized-pause")
    (case,) = prepare_reviewed(pause_manifest, out, "acceptance")
    assert case["pause_window_samples"] == [5760, 6720]

    context = tmp_path / "opening.wav"
    sf.write(context, np.full(1600, 0.125), 16000)
    overlap = dict(
        record, action="interrupt_then_respond", context_audio=context.name, context_reference="解释 Transformer"
    )
    write_table(tmp_path / "overlap.tsv", FIELDS, [overlap])
    overlap_manifest = import_recordings(tmp_path / "overlap.tsv", tmp_path / "normalized-overlap")
    (case,) = prepare_reviewed(overlap_manifest, out, "acceptance")
    assert Path(case["context_pcm"]).exists() and case["context_reference"] == "解释 Transformer"
    overlap_row = json.loads(overlap_manifest.read_text(encoding="utf-8"))
    assert ("audio_hash", sha256(context)) in set(keys(overlap_row, False))
    assert ("text", ("解", "释", "transformer")) in set(keys(overlap_row, False))


def test_recording_import_can_retry_after_a_late_missing_wav(tmp_path):
    rows = [
        dict(
            sample_id=label,
            split="regression",
            speaker_id="speaker",
            session_id="session",
            text_group_id=label,
            action="respond",
            audio=f"{label}.wav",
            speech_start_ms=10,
            speech_end_ms=100,
            reference="一条技术语音",
            reviewed="yes",
        )
        for label in ("first", "second")
    ]
    sheet = tmp_path / "annotations.tsv"
    write_table(sheet, FIELDS, rows)
    pcm = np.ones(3200, dtype=np.int16)
    sf.write(tmp_path / "first.wav", pcm, 16000)
    out = tmp_path / "imported"
    with pytest.raises(sf.LibsndfileError):
        import_recordings(sheet, out)
    assert not out.exists()
    sf.write(tmp_path / "second.wav", pcm, 16000)
    result = import_recordings(sheet, out)
    assert [row["sample_id"] for row in read_rows(result)] == ["first", "second"]
    before = sha256(result)
    with pytest.raises(FileExistsError):
        import_recordings(sheet, out)
    assert sha256(result) == before


def test_calibration_matches_device_capture_and_subtracts_only_channel_offset(tmp_path: Path):
    rng = np.random.default_rng(7)
    wave = np.zeros((2000, 2), dtype=np.float32)
    pulse = rng.uniform(-0.4, 0.4, 100)
    wave[200:300, 0] = pulse
    wave[207:307, 1] = pulse
    capture = tmp_path / "calibration.wav"
    sf.write(capture, wave, 1000)
    identity = {"device": "fixture", "calibration_id": "two-inputs", "playback_channel": 1}
    marker = dict(
        identity, id="pulse", audio=capture.name, sha256=sha256(capture), window_start_sample=180, window_end_sample=330
    )
    manifest = tmp_path / "calibration.jsonl"
    manifest.write_text(json.dumps(marker), encoding="utf-8")
    proof = calibrate(manifest)
    assert proof["calibrations"][0]["channel_offset_ms"] == 7
    lock = tmp_path / "calibration.json"
    lock.write_text(json.dumps(proof), encoding="utf-8")
    event = dict(
        identity,
        id="first",
        audio=capture.name,
        sha256=sha256(capture),
        event="response",
        threshold_dbfs=-40,
        window_start_sample=180,
        window_end_sample=330,
        user_anchor_sample=195,
    )
    tested = tmp_path / "benchmark.jsonl"
    tested.write_text(json.dumps(event), encoding="utf-8")
    result = score(tested, lock)
    assert result["rows"][0]["latency_ms"] == -2
    assert result["by_device"]["fixture"]["response"]["samples"] == 1
    tested.write_text(json.dumps(dict(event, device="other-device")), encoding="utf-8")
    with pytest.raises(ValueError, match="No matching equipment calibration"):
        score(tested, lock)


def test_soak_uses_actual_elapsed_time_and_keeps_failed_turns_in_denominator():
    rows = [
        dict(ok=True, software_valid_first_audio_ms=100, process_rss_mib=1000, process_cpu_seconds=5),
        dict(ok=False, process_rss_mib=1100, process_cpu_seconds=10),
        dict(ok=True, software_valid_first_audio_ms=170, process_rss_mib=1050, process_cpu_seconds=12),
    ]
    score = stability(rows, 600_034, 600)
    assert score["completed"] and not stability(rows, 599_999, 600)["completed"]
    assert score["process_rss_mib"]["max"] == 1100
    assert score["first_third"]["first_audio_p50_ms"] == 100
    assert score["last_third"]["first_audio_p50_ms"] == 170


def test_wddm_totals_scope_exact_pid_and_distinguish_missing_from_zero():
    counters = [
        ("pid_42_luid_a_phys_0", 0, 2**20),
        ("pid_42_luid_b_phys_0", 1, 2 * 2**20),
        ("pid_420_luid_a_phys_0", 0, 9 * 2**20),
    ]
    assert process_total(counters, 42) == 3
    assert process_total(counters, 4) is None
    assert process_total([("pid_42_luid_a_phys_0", 0, 0)], 42) == 0
    assert process_total([*counters, ("pid_42_luid_c_phys_0", 0xC0000BB8, 0)], 42) is None
    raw = dict(
        pid=42,
        status="sampling",
        interval_ms=500,
        samples=[
            dict(dedicated_mib=10, shared_mib=0, collection_ms=0.5),
            dict(dedicated_mib=None, shared_mib=2, collection_ms=1),
        ],
    )
    summary = gpu_memory_summary(raw)
    assert summary["status"] == "observed"
    assert summary["dedicated_mib"] == {"observations": 1, "max": 10}
    assert summary["shared_mib"] == {"observations": 2, "max": 2}
    assert gpu_memory_summary(dict(raw, samples=[]))["status"] == "no_process_counters"


def test_conversation_builder_keeps_frozen_sources_and_session_order(tmp_path):
    prompts = read_prompts(Path("evaluation/end_to_end/conversation_prompts.tsv"))
    assert len(prompts) == 56 and len({row["session_id"] for row in prompts}) == 12
    sources = []
    for session in ("recovery-01", "recovery-08"):
        source = tmp_path / session
        source.mkdir()
        sources.append(source)
        rows = []
        for row in prompts:
            if row["session_id"] == session:
                wav = source / f"{row['id']}.wav"
                sf.write(wav, np.full(960, 0.2), 24000)
                rows.append(dict(row, wav=wav.name, sha256=sha256(wav)))
        (source / "synthesis.json").write_text(
            json.dumps(dict(engine="qwen3", revision="fixture", rows=rows)), encoding="utf-8"
        )
    result = build_conversations(sources, tmp_path / "combined")
    cases = prepare_reviewed(result, tmp_path, "regression")
    assert [row["session_id"] for row in cases] == ["recovery-01"] * 4 + ["recovery-08"] * 5
    assert {row["source_manifest_sha256"] for row in read_rows(result)} == {
        sha256(source / "synthesis.json") for source in sources
    }
    with pytest.raises(ValueError, match="Duplicate synthesized turn"):
        build_conversations([sources[0], sources[0]], tmp_path / "duplicate")


def test_promotion_overlap_crop_preserves_source_anchor_and_excludes_previous_turn():
    pcm = np.arange(8000, dtype=np.int16)
    segment = {"xmin": 0.15, "xmax": 0.3, "text": "等一下"}
    clip, start, end, text = annotated_segment(pcm, segment, (1600, 6000))
    assert text == "等一下"
    assert (len(clip), start, end) == (4400, 800, 3200)
    assert clip[start] == 2400 and clip[-1] == 5999
    with pytest.raises(ValueError, match="outside its source window"):
        annotated_segment(pcm, segment, (2500, 6000))


def test_hardware_stop_rejects_old_audio_that_ended_before_user_started():
    pcm = np.zeros((1000, 2), dtype=np.float32)
    pcm[30:100, 1] = 0.25
    item = dict(
        id="stop",
        event="stop",
        threshold_dbfs=-40,
        playback_channel=1,
        channel_offset_ms=0.0,
        user_anchor_sample=250,
        window_start_sample=0,
        window_end_sample=600,
    )
    assert measure(item, pcm, 1000)["failure"] == "no_overlap_at_anchor"


def test_hardware_acceptance_replays_calibrated_captures_and_checks_frozen_cohort(tmp_path):
    def write_json(path, value):
        path.write_text(json.dumps(value), encoding="utf-8")
        return path

    def write_rows(path, rows):
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return path

    adoption = dict(
        minimum_sessions=2,
        max_candidate_failures=0,
        max_p95_regression_ms=30,
        minimum_p95_gain_ms=20,
        source_sample_ids=list("abcdefghij"),
    )
    policy = write_json(tmp_path / "policy.json", {"hardware": {"fixture": {"response": adoption}}})
    rows = [
        dict(
            sample_id=key,
            split="acceptance",
            speech_end_annotation="human_reviewed",
            action="respond",
            session_id=f"session-{key}",
            sha256=f"{index:064x}",
        )
        for index, key in enumerate(adoption["source_sample_ids"])
    ]
    held = write_rows(tmp_path / "held.jsonl", rows)
    configurations = {"baseline": "whisper_base:melo", "candidate": "whisper_turbo:melo"}
    lock = write_json(
        tmp_path / "lock.json",
        dict(
            protocol=ACCEPTANCE_PROTOCOL,
            manifest_sha256=sha256(held),
            policy_sha256=sha256(policy),
            audit={"used_inventory_hashes": ["b"]},
            **configurations,
        ),
    )

    calibration_pcm = np.zeros((1000, 2))
    pulse = np.random.default_rng(0).uniform(-0.5, 0.5, 100)
    calibration_pcm[220:320, 0] = pulse
    calibration_pcm[225:325, 1] = pulse
    marker_wav = tmp_path / "marker.wav"
    sf.write(marker_wav, calibration_pcm, 1000)
    marker = dict(
        id="marker",
        device="fixture",
        calibration_id="dual-input",
        playback_channel=1,
        audio=marker_wav.name,
        sha256=sha256(marker_wav),
        window_start_sample=200,
        window_end_sample=350,
    )
    calibration = write_json(tmp_path / "calibration.json", calibrate(write_rows(tmp_path / "markers.jsonl", [marker])))
    reports = []
    for side, arrival in (("baseline", 650), ("candidate", 620)):
        captures = []
        for index, ref in enumerate(rows):
            pcm = np.zeros((1000, 2))
            pcm[0, 0] = index / 100
            pcm[arrival + index * 10 : arrival + index * 10 + 80, 1] = 0.3
            capture = tmp_path / f"{side}-{index}.wav"
            sf.write(capture, pcm, 1000)
            captures.append(
                dict(
                    id=ref["sample_id"],
                    source_sample_id=ref["sample_id"],
                    input_sha256=ref["sha256"],
                    session_id=ref["session_id"],
                    device="fixture",
                    calibration_id="dual-input",
                    playback_channel=1,
                    threshold_dbfs=-40,
                    event="response",
                    audio=capture.name,
                    sha256=sha256(capture),
                    window_start_sample=450,
                    window_end_sample=900,
                    user_anchor_sample=500,
                    acceptance_lock_sha256=sha256(lock),
                    side=side,
                    configuration=configurations[side],
                )
            )
        reports.append(score(write_rows(tmp_path / f"{side}.jsonl", captures), calibration))
    paired = paired_reports(*reports)
    cohort = paired["by_device"]["fixture"]["response"]
    assert cohort["latency_delta_ms"]["p95"] == pytest.approx(-30)
    assert cohort["latency_delta_ms"]["p95_ci95"] == pytest.approx([-32, -28])
    assert acceptance_gate(paired, reports, lock, held, policy)["verdict"] == "improved"
    incomplete = [dict(report, rows=report["rows"][:2]) for report in reports]
    sparse = paired_reports(*incomplete)
    sparse_timing = sparse["by_device"]["fixture"]["response"]["latency_delta_ms"]
    assert sparse_timing["p95"] == pytest.approx(-30)
    assert sparse_timing["p95_ci95"] is None
    assert (
        acceptance_gate(sparse, incomplete, lock, held, policy)["verdict"]
        == "insufficient_evidence"
    )
    reports[1]["rows"][0]["latency_ms"] = -50
    paired = paired_reports(*reports)
    assert paired["by_device"]["fixture"]["response"]["candidate_failures"] == {"a": "early_response"}
    assert acceptance_gate(paired, reports, lock, held, policy)["verdict"] == "regressed"
    with pytest.raises(ValueError, match="separate capture"):
        paired_reports(reports[0], reports[0])
    reports[1]["rows"][0]["side"] = "baseline"
    with pytest.raises(ValueError, match="outside the frozen"):
        acceptance_gate(paired, reports, lock, held, policy)


def test_software_playback_attributes_audio_across_sentence_and_generation_boundaries():
    daemon = LocalAudioDaemon(headless=True)
    for generation, sentence in (("first", 0), ("first", 1), ("second", 0)):
        daemon.enqueue_tts_pcm24k(
            np.full(4, 16384, dtype=np.int16),
            turn_id=generation,
            generation_id=generation,
            generation_tag=1 if generation == "first" else 2,
            char_start=sentence,
            char_end=sentence + 1,
            sentence_index=sentence,
        )
    spans = []
    assert np.all(daemon.drain_software_output(10, spans=spans) == 0.5)
    assert spans == [
        SoftwarePlaybackSpan(0, 4, "first", 0),
        SoftwarePlaybackSpan(4, 8, "first", 1),
        SoftwarePlaybackSpan(8, 10, "second", 0),
    ]
    spans.clear()
    assert np.array_equal(daemon.drain_software_output(4, spans=spans), [0.5, 0.5, 0, 0])
    assert spans == [SoftwarePlaybackSpan(0, 2, "second", 0)]


def test_seed_sampling_excludes_used_groups_and_normalized_duplicates():
    seen = {("测", "试", "encoder")}
    rows = [
        dict(id=sample, category="zh", text=text)
        for sample, text in (
            ("voice1-first", "新素材"),
            ("voice2-first", "測試 ENCODER。"),
            ("voice3-first", "可用的目标"),
        )
    ]
    selected = choose(rows, "seed-standard", 1, seen, excluded_groups=["voice1"])
    assert selected[0]["source_id"] == "voice3-first"


def test_tts_percentiles_use_per_prompt_measurements():
    rows = [dict(ttfa_ms=value, rtf=value / 1000) for value in (100, 200, 900)]
    assert timing_percentiles(rows) == {"p50_ttfa_ms": 200, "p95_ttfa_ms": 830, "p50_rtf": 0.2, "p95_rtf": 0.83}
    rows[-1]["rtf"] = float("nan")
    with pytest.raises(ValueError, match="Invalid TTS timing samples: rtf"):
        timing_percentiles(rows)


def test_official_scoring_paired_comparison_preserves_source_strata():
    identity = {key: "fixed" for key in ("protocol", "scorer_script_sha256", "scorer_weights_sha256", "prompts_sha256")}
    rows = {
        "a": dict(reference="甲", cer=0.3, source_set="hard"),
        "b": dict(reference="乙", cer=0.1, source_set="normal"),
        "c": dict(reference="丙", cer=0.2, source_set="hard"),
    }
    old = dict(identity, engine="melo", mean_utterance_cer=0.2, rows=rows)
    new_rows = {key: dict(row, cer=0.1) for key, row in rows.items()}
    new = dict(identity, engine="qwen3", mean_utterance_cer=0.1, rows=new_rows)
    paired = compare_reports(old, new)
    assert paired["macro_cer_delta"] == pytest.approx(-0.1)
    assert paired["by_source"]["hard"]["macro_cer_delta"] == pytest.approx(-0.15)
    assert paired["by_source"]["normal"]["ci95"] is None
    with pytest.raises(ValueError, match="scorer_weights_sha256"):
        compare_reports(old, dict(new, scorer_weights_sha256="changed"))


def test_official_scores_assemble_only_verified_disjoint_audio_batches(tmp_path):
    target_rows = [
        dict(id=label, category="zh", text=word, source_set="project", text_group_id=label)
        for label, word in (("a", "甲"), ("b", "乙"))
    ]
    prompts = tmp_path / "all.tsv"
    write_table(prompts, target_rows[0].keys(), target_rows)
    parts = []
    for index, row in enumerate(target_rows):
        directory = tmp_path / row["id"]
        directory.mkdir()
        wav = directory / f"{row['id']}.wav"
        sf.write(wav, np.full(100, 0.2), 16000)
        source = directory / "synthesis.json"
        source.write_text(
            json.dumps(
                dict(
                    engine="melo",
                    backend="fixed",
                    prompts_sha256=row["id"],
                    rows=[dict(row, wav=wav.name, sha256=sha256(wav))],
                )
            ),
            encoding="utf-8",
        )
        score = dict(
            reference=row["text"],
            source_set="project",
            text_group_id=row["id"],
            cer=index / 2,
            insertions=0,
            deletions=index,
            substitutions=0,
        )
        report = directory / "score.json"
        report.write_text(
            json.dumps(
                dict(
                    protocol="seed-tts-eval-paraformer-zh-cer-v1",
                    scorer_revision=SEED_REVISION,
                    scorer_script_sha256=SEED_SHA256,
                    scorer_weights_sha256="weights",
                    engine="melo",
                    prompts_sha256=row["id"],
                    synthesis_manifest_sha256=sha256(source),
                    rows={row["id"]: score},
                )
            ),
            encoding="utf-8",
        )
        parts.append((directory, report))
    combined = assemble_reports(prompts, parts[::-1])
    assert list(combined["rows"]) == ["a", "b"]
    assert combined["mean_utterance_cer"] == 0.25
    assert len(combined["batches"]) == 2
    with pytest.raises(ValueError, match="overlapping"):
        assemble_reports(prompts, [parts[0], parts[0]])
    (parts[1][0] / "b.wav").write_bytes(b"changed")
    with pytest.raises(ValueError, match="TTS output changed"):
        assemble_reports(prompts, parts)
