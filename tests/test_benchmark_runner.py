import json
import sys
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
import soundfile as sf

import evaluation.acceptance as acceptance
import evaluation.runner as runner
from evaluation.acceptance_report import preflight
from evaluation.acceptance_report import summarize as release_summary
from evaluation.end_to_end import REPLAY_PROTOCOL
from evaluation.end_to_end.build_controlled_corpus import replace_pause
from evaluation.end_to_end.build_humdial_corpus import crop
from evaluation.end_to_end.interaction_metrics import interaction_metrics
from evaluation.end_to_end.run_pi_replay import (
    attach_input_scores,
    prepare_reviewed,
    run as run_pi_replay,
    summarize,
    validate_conversation_order,
)
from evaluation.end_to_end.score_loopback import measure
from evaluation.interruption.echo_benchmark import measure as measure_echo
from evaluation.pareto import rank
from evaluation.runner import compare_system
from evaluation.tts.benchmark import read_prompts, score_listening
from evaluation.tts.seed_score import parse_scores


def test_release_preflight_checks_inputs_and_required_reports(tmp_path, monkeypatch):
    monkeypatch.setattr(acceptance, "code_sha256", lambda: "checked-code")
    reviewed = tmp_path / "reviewed.jsonl"
    policy_path = tmp_path / "policy.json"
    lock_path = tmp_path / "lock.json"
    rows = [
        dict(sample_id=sample, session_id=sample, split="acceptance", action="respond", speech_end_annotation="human_reviewed")
        for sample in ("first", "second")
    ]
    audio = tmp_path / "fixture.wav"
    sf.write(audio, np.zeros(160), 16000, subtype="PCM_16")
    for row in rows:
        row.update(audio=audio.name, sha256=acceptance.sha256(audio))
    reviewed.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    policy = {
        "require_no_new_failures": True,
        "primary": "software_valid_content_first_audio_ms.p50",
        "timing": {
            "software_valid_content_first_audio_ms.p50": {
                "minimum_clusters": 20,
                "minimum_gain_ms": 100,
                "max_regression_ms": 100,
            }
        },
        "hardware": {
            "speakers": {
                "response": {
                    "source_sample_ids": ["first", "second"],
                    "minimum_sessions": 2,
                    "max_candidate_failures": 0,
                    "max_p95_regression_ms": 100,
                }
            }
        },
        "stability": {
            "minimum_runs": 3,
            "minimum_seconds": 1800,
            "minimum_active_callbacks": 18000,
            "max_underflows": 0,
            "input_device_name": "fixture recorder",
        },
        "resources": {"wddm_dedicated_mib": 6000},
        "listening": {
            "minimum_listeners": 3,
            "minimum_prompt_groups": 60,
            "metrics": {"naturalness": {"max_regression": 0.2}},
        },
    }

    def write_lock():
        policy_path.write_text(json.dumps(policy), encoding="utf-8")
        lock = acceptance.lock_identity(reviewed, policy_path, "whisper_turbo:melo", "whisper_turbo:qwen3")
        lock.update(audit={"used_inventory_hashes": ["registered"]}, listening={"selection_sha256": "registered"})
        lock_path.write_text(json.dumps(lock), encoding="utf-8")

    write_lock()
    assert preflight(lock_path, policy_path, reviewed)["required_reports"] == ["system", "hardware", "stability", "listening"]
    policy["require_no_new_failures"] = False
    write_lock()
    with pytest.raises(ValueError, match="require no new behavior failures"):
        preflight(lock_path, policy_path, reviewed)
    policy["require_no_new_failures"] = True
    write_lock()
    original = audio.read_bytes()
    audio.write_bytes(original + b"modified")
    with pytest.raises(ValueError, match="Acceptance audio changed"):
        preflight(lock_path, policy_path, reviewed)
    audio.write_bytes(original)
    unsupported = json.loads(lock_path.read_text(encoding="utf-8"))
    unsupported["candidate"] = "whisper_turbo:unknown_tts"
    lock_path.write_text(json.dumps(unsupported), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported system candidate"):
        preflight(lock_path, policy_path, reviewed)
    write_lock()
    reviewed.write_text(reviewed.read_text(encoding="utf-8").rstrip("\n"), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest_sha256"):
        preflight(lock_path, policy_path, reviewed)
    policy["stability"]["minimum_seconds"] = 60
    write_lock()
    with pytest.raises(ValueError, match="three 30-minute runs"):
        preflight(lock_path, policy_path, reviewed)


def test_system_acceptance_requires_frozen_policy_before_model_runs(tmp_path, monkeypatch, capsys):
    reviewed = tmp_path / "reviewed.jsonl"
    output = tmp_path / "trial"
    command = [
        "runner", "--mode", "system", "--suite", "core", "--split", "acceptance", "--reviewed", str(reviewed),
        "--baseline", "whisper_turbo:melo", "--candidate", "whisper_turbo:qwen3", "--out", str(output),
    ]
    monkeypatch.setattr(sys, "argv", command)
    with pytest.raises(SystemExit) as error:
        runner.main()
    assert error.value.code == 2
    assert "requires --acceptance-lock and --policy" in capsys.readouterr().err

    policy = tmp_path / "policy.json"
    policy.write_text('{"primary": "not-registered"}', encoding="utf-8")
    command.extend(["--acceptance-lock", str(tmp_path / "lock.json"), "--policy", str(policy)])
    with pytest.raises(ValueError, match="unique primary metric"):
        runner.main()
    assert not output.exists()


def test_system_acceptance_uses_frozen_speaker_grouping(tmp_path, monkeypatch):
    reviewed, output, policy, lock = (tmp_path / name for name in ("manifest.jsonl", "trial", "policy.json", "lock.json"))
    lock.write_text('{"audit":{"mode":"cross-speaker"}}', encoding="utf-8")
    policy.write_text(json.dumps(dict(
        require_no_new_failures=True,
        primary="commit_ms.p50",
        timing={"commit_ms.p50": dict(minimum_gain_ms=100, max_regression_ms=20, minimum_clusters=10)},
    )), encoding="utf-8")
    monkeypatch.setattr(acceptance, "verify_lock", lambda *args: "locked")

    def fake_run(pair, directory, limit, reviewed, split, cluster_by, pipeline_args):
        assert cluster_by == "speaker_id"
        assert not pipeline_args
        return dict(protocol=REPLAY_PROTOCOL, split=split, cluster_by=cluster_by, summary={}, samples=[])

    monkeypatch.setattr(runner, "system_run", fake_run)
    monkeypatch.setattr(sys, "argv", [
        "runner", "--mode", "system", "--split", "acceptance", "--reviewed", str(reviewed), "--baseline", "whisper_base",
        "--candidate", "whisper_turbo", "--acceptance-lock", str(lock), "--policy", str(policy), "--out", str(output),
    ])
    runner.main()
    result = json.loads((output / "comparison.json").read_text(encoding="utf-8"))
    assert result["comparisons"][0]["cluster_by"] == "speaker_id"


def test_release_summary_requires_matching_and_complete_formal_evidence(tmp_path):
    def write(name, data):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    policy = {"hardware": {}, "stability": {}, "resources": {"wddm_dedicated_mib": 4000}, "require_no_new_failures": True}
    policy_path = write("policy", policy)
    models = ["whisper_turbo", "melo"]
    lock = write(
        "lock",
        dict(
            protocol=acceptance.PROTOCOL,
            policy_sha256=acceptance.sha256(policy_path),
            manifest_sha256="reviewed",
            audit={"used_inventory_hashes": ["known"], "mode": "personal-session"},
            baseline=":".join(models),
            candidate=":".join(models),
        ),
    )
    lock_digest = acceptance.sha256(lock)
    system = dict(
        acceptance_lock_sha256=lock_digest,
        order=[models, models],
        timing_policy=policy,
        decision_scope="software_replay",
        timing_decision={
            "anchor": "human_reviewed", "verdict": "improved", "behavior_gate": "passed", "metrics": {"p50": {"clusters": 10}}
        },
        comparisons=[{
            "memory_peaks": {"wddm_dedicated_mib": {"candidate": 2000}},
            "verified_playback": True,
            "new_behavior_failures": [],
            "cluster_by": "session_id",
        }],
    )
    software_only = {"system": write("system", system)}
    partial = release_summary(lock, policy_path, software_only)
    assert partial["verdict"] == "insufficient_evidence"
    assert partial["gates"]["resources"]["verdict"] == "passed"
    evidence = {
        **software_only,
        "hardware": write(
            "hardware",
            dict(
                protocol="paired-calibrated-loopback-v1",
                hardware_decision=dict(
                    acceptance_lock_sha256=lock_digest,
                    verdict="noninferior",
                    by_device={"fixture": {"response": {"paired_sessions": 10}}},
                ),
            ),
        ),
        "stability": write(
            "stability",
            dict(protocol="voice-agent-hardware-stability-v1", acceptance_lock_sha256=lock_digest, verdict="passed"),
        ),
    }
    assert release_summary(lock, policy_path, evidence)["verdict"] == "improved"
    system["comparisons"][0]["cluster_by"] = "speaker_id"
    write("system", system)
    assert release_summary(lock, policy_path, evidence)["gates"]["system"]["verdict"] == "insufficient_evidence"
    system["comparisons"][0]["cluster_by"] = "session_id"
    system["timing_decision"]["metrics"]["p50"]["clusters"] = 2
    write("system", system)
    assert release_summary(lock, policy_path, evidence)["gates"]["system"]["verdict"] == "insufficient_evidence"
    system["comparisons"][0]["memory_peaks"]["wddm_dedicated_mib"]["candidate"] = 4500
    write("system", system)
    assert release_summary(lock, policy_path, evidence)["verdict"] == "regressed"
    system["acceptance_lock_sha256"] = "stale-lock"
    write("system", system)
    with pytest.raises(ValueError, match="does not belong"):
        release_summary(lock, policy_path, evidence)


def test_asr_acceptance_checks_dataset_identity_and_independent_groups(tmp_path, monkeypatch):
    from evaluation.asr.build_ascend_corpus import REVISION, SPLITS

    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("{}\n", encoding="utf-8")
    digest = acceptance.sha256(manifest)
    monkeypatch.setitem(SPLITS, "test", ("fixture", digest, 2, {1, 2}))
    monkeypatch.setattr(acceptance, "code_sha256", lambda: "fixture-code")
    audit_path = tmp_path / "audit.json"
    audit_path.write_text(
        json.dumps(
            dict(
                protocol="voice-agent-ascend-held-out-audit-v1",
                verdict="no_overlap_in_registered_manifests",
                manifest_sha256=digest,
                source_revision=REVISION,
                samples=2,
                compared=[{"sha256": SPLITS["validation"][1], "overlap": {}}],
            )
        ),
        encoding="utf-8",
    )
    thresholds = {"minimum_gain_pp": 2, "max_regression_pp": 1, "minimum_groups": 2}
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps({"asr": thresholds}), encoding="utf-8")
    models = ("whisper_turbo:melo", "qwen3_asr:melo")
    locked = acceptance.lock_identity(None, policy, *models)
    locked["asr"] = acceptance.asr_holdout(manifest, audit_path)
    path = tmp_path / "lock.json"
    path.write_text(json.dumps(locked), encoding="utf-8")
    assert acceptance.verify_asr_lock(path, manifest, policy, *models) == acceptance.sha256(path)
    manifest.write_text('{"changed": true}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="lock mismatch"):
        acceptance.verify_asr_lock(path, manifest, policy, *models)
    before = {"summary": {"failed": 0}}
    paired = {"groups": 2, "ci95": [-0.08, -0.03]}
    candidate = {**before, "comparison": {"mixed": {"paired_mer": paired}}}
    assert runner.decide_asr(before, candidate, thresholds) == "insufficient_evidence"
    paired["groups"] = 10
    assert runner.decide_asr(before, candidate, thresholds) == "improved"


def test_asr_acceptance_can_require_noninferiority_without_a_gain():
    noninferiority = runner.asr_policy({"asr": {"max_regression_pp": 1, "minimum_groups": 10}})
    before = {"summary": {"failed": 0}}
    paired = {"groups": 10, "ci95": [-0.002, 0.002]}
    candidate = {**before, "comparison": {"mixed": {"paired_mer": paired}}}
    assert runner.decide_asr(before, candidate, noninferiority) == "noninferior"
    assert runner.decide_asr(before, candidate, dict(noninferiority, minimum_gain_pp=2)) == "insufficient_evidence"
    paired["ci95"] = [-0.002, 0.01]
    assert runner.decide_asr(before, candidate, noninferiority) == "noninferior"
    paired["ci95"] = [-0.002, 0.011]
    assert runner.decide_asr(before, candidate, noninferiority) == "insufficient_evidence"
    paired["ci95"] = [0.011, 0.012]
    assert runner.decide_asr(before, candidate, noninferiority) == "regressed"
    assert runner.decide_asr({"summary": {"failed": 1}}, candidate, noninferiority) == "failed"


def test_reviewed_asr_lock_scores_one_cluster_per_held_out_speaker(tmp_path, monkeypatch):
    from evaluation.asr.mixed_metrics import mixed_scores, paired_mer

    manifest, used, policy, lock = (tmp_path / name for name in ("manifest.jsonl", "used.jsonl", "policy.json", "lock.json"))
    rows = []
    for index in range(12):
        audio = tmp_path / f"{index}.wav"
        sf.write(audio, np.full(160, index / 100), 16000, subtype="PCM_16")
        rows.append(
            dict(
                sample_id=str(index),
                audio=audio.name,
                sha256=acceptance.sha256(audio),
                split="acceptance" if index < 11 else "regression",
                action="respond",
                reference=f"检查 encoder 版本 {index}",
                speech_end_annotation="human_reviewed",
                speaker_id=str(index % 10) if index < 11 else "regression",
                session_id=str(index),
                text_group_id=str(index),
            )
        )
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    used.write_text('{"id":"previous","text":"上次语料","speaker_id":"previous"}\n', encoding="utf-8")
    policy.write_text('{"asr":{"minimum_groups":10,"max_regression_pp":1}}', encoding="utf-8")
    models = ("whisper_turbo:melo", "qwen3_asr:melo")
    monkeypatch.setattr(sys, "argv", [
        "acceptance", "--reviewed", str(manifest), "--used", str(used), "--mode", "cross-speaker",
        "--policy", str(policy), "--baseline", models[0], "--candidate", models[1], "--out", str(lock),
    ])
    acceptance.main()
    assert acceptance.verify_asr_lock(lock, manifest, policy, *models) == acceptance.sha256(lock)
    selected = acceptance.reviewed_asr_rows(manifest)
    assert len(selected) == 11
    assert {row["samples"] for row in selected} == {160}
    scores = mixed_scores([dict(row, hypothesis=row["text"]) for row in selected])
    assert paired_mer(scores, scores) == {"delta": 0, "groups": 10, "ci95": [0, 0]}
    (tmp_path / "0.wav").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Acceptance audio changed"):
        acceptance.reviewed_asr_rows(manifest)


def test_reviewed_pcm_preserves_sample_anchor_and_checks_hash(tmp_path: Path):
    from hashlib import sha256

    wav = tmp_path / "input.wav"
    sf.write(wav, np.ones(640, dtype=np.int16), 16000)
    manifest = tmp_path / "manifest.jsonl"
    row = dict(
        sample_id="case-a",
        audio=wav.name,
        sha256=sha256(wav.read_bytes()).hexdigest(),
        split="acceptance",
        action="respond",
        speech_start_sample=20,
        speech_end_sample=480,
        speech_end_annotation="human_reviewed",
        speaker_id="speaker-a",
        session_id="session-a",
        text_group_id="task-a",
        reference="看输出",
    )
    manifest.write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
    (trial,) = prepare_reviewed(manifest, tmp_path, "acceptance")
    assert trial["speech_end_sample"] == 5280
    assert trial["anchor"] == "human_reviewed"
    assert Path(trial["pcm"]).stat().st_size % 640 == 0
    row["speech_end_annotation"] = "source_annotation"
    manifest.write_text(json.dumps(row), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid reviewed PCM or speech boundaries"):
        prepare_reviewed(manifest, tmp_path, "acceptance")
    wav.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="Audio content changed"):
        prepare_reviewed(manifest, tmp_path, "acceptance")


def test_conversation_schema_rejects_unplayable_or_split_sequences():
    turns = [
        dict(session_id="a", turn_index=index, action=action)
        for index, action in enumerate(["respond", "interrupt_then_respond", "stop", "respond"], start=1)
    ]
    validate_conversation_order(turns)
    with pytest.raises(ValueError, match="continuous conversation"):
        validate_conversation_order([*turns[:3], dict(turns[3], action="keep_playing")])
    with pytest.raises(ValueError, match="continuous conversation"):
        validate_conversation_order([turns[0], dict(session_id="a", action="respond"), *turns[1:]])


def test_acceptance_audit_checks_normalized_same_text_and_speaker_modes(tmp_path):
    from hashlib import sha256

    audio = tmp_path / "held.wav"
    sf.write(audio, np.zeros(640, dtype=np.int16), 16000)
    reviewed = tmp_path / "held.jsonl"
    row = dict(
        sample_id="held",
        session_id="new",
        text_group_id="new-task",
        speaker_id="s1",
        action="respond",
        split="acceptance",
        reference="測試 encoder。",
        speech_end_annotation="human_reviewed",
        audio=audio.name,
        sha256=sha256(audio.read_bytes()).hexdigest(),
    )
    reviewed.write_text(json.dumps(row), encoding="utf-8")
    used = tmp_path / "used.jsonl"
    used.write_text(
        json.dumps(dict(id="old", session_id="old", speaker_id="s1", text="测试 ENCODER")), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Acceptance overlap.*text"):
        acceptance.audit(reviewed, [used], "personal-session")
    used.write_text(json.dumps(dict(id="old", session_id="old", speaker_id="s1", text="另一个任务")), encoding="utf-8")
    assert acceptance.audit(reviewed, [used], "personal-session")["acceptance_cases"] == 1
    with pytest.raises(ValueError, match="Acceptance overlap.*speaker_id"):
        acceptance.audit(reviewed, [used], "cross-speaker")


def test_acceptance_lock_rejects_policy_changed_after_freeze(tmp_path, monkeypatch):
    monkeypatch.setattr(acceptance, "code_sha256", lambda: "code")
    manifest, policy, lock = (tmp_path / name for name in ("held.jsonl", "policy.json", "lock.json"))
    manifest.write_text("frozen", encoding="utf-8")
    policy.write_text("original", encoding="utf-8")
    identity = acceptance.lock_identity(manifest, policy, "whisper_base:melo", "whisper_turbo:melo")
    identity["audit"] = {"used_inventory_hashes": ["used"]}
    lock.write_text(json.dumps(identity), encoding="utf-8")
    assert acceptance.verify_lock(lock, manifest, policy, "whisper_base:melo", "whisper_turbo:melo")
    policy.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="policy_sha256"):
        acceptance.verify_lock(lock, manifest, policy, "whisper_base:melo", "whisper_turbo:melo")


def test_pareto_keeps_candidates_if_common_cohort_cannot_prove_dominance():
    def report(delays):
        rows = [
            dict(id=f"turn-{index}", anchor="constructed", action="respond", ttfs_ms=delay, ok=True, trace=[])
            for index, delay in enumerate(delays)
        ]
        return dict(protocol=REPLAY_PROTOCOL, corpus_sha256="same", split="regression", summary={}, samples=rows)

    policy = dict(
        anchor="constructed", objectives={"ttfs_ms.p50": dict(minimum_clusters=2, max_worse=20, minimum_gain=100)},
        require_no_new_failures=True,
    )
    assert rank(dict(fast=report([100, 200]), slow=report([300, 400])), policy)["frontier"] == ["fast", "slow"]
    fast, slow = report([100] * 10), report([300] * 10)
    assert rank(dict(fast=fast, slow=slow), policy)["dominated_by"] == {"slow": ["fast"]}
    evidence = rank(dict(fast=fast, slow=slow, partial=report([150] + [None] * 9)), policy)
    assert evidence["frontier"] == ["fast", "slow", "partial"]
    assert evidence["common_cases_by_objective"] == {"ttfs_ms.p50": 1}
    fast["summary"]["wddm_gpu_memory"] = {"shared_mib": {"max": 0}}
    slow["summary"]["wddm_gpu_memory"] = {"shared_mib": {"max": 300}}
    evidence = rank(dict(fast=fast, slow=slow, missing=report([150] * 10)), dict(policy, max_wddm_shared_mib=256))
    assert evidence["frontier"] == ["fast"]
    assert evidence["excluded"]["slow"]["wddm_shared_mib"] == {"peak": 300, "budget": 256}
    assert evidence["excluded"]["missing"]["wddm_shared_mib"]["peak"] is None


def test_fast_surviving_replies_do_not_promote_a_candidate_that_drops_half_the_tasks():
    metric = "software_valid_content_first_audio_ms"
    rows = [
        dict(id=str(i), action="respond", anchor="human_reviewed", ok=True, trace=[], content_status="played", **{metric: 300})
        for i in range(20)
    ]
    baseline = dict(protocol=REPLAY_PROTOCOL, split="acceptance", summary={}, samples=rows)
    candidate = dict(baseline, samples=[
        dict(row, ok=i < 10, content_status="played" if i < 10 else "timeout", **{metric: 100 if i < 10 else None})
        for i, row in enumerate(rows)
    ])
    comparison = compare_system(baseline, candidate)
    coverage = comparison["response_coverage"]
    assert (coverage["baseline"]["expected"], coverage["candidate"]["successful"], coverage["common_successes"]) == (20, 10, 10)
    assert coverage["candidate"]["timeouts"] == 10
    name = f"{metric}.p50"
    timing_policy = dict(primary=name, timing={name: dict(minimum_gain_ms=100, max_regression_ms=0, minimum_clusters=10)})
    assert runner.decide_timing(comparison, timing_policy, "acceptance")["timing_verdict"] == "improved"
    timing_policy["require_no_new_failures"] = True
    assert runner.decide_timing(comparison, timing_policy, "acceptance")["verdict"] == "regressed"
    pareto_policy = dict(
        anchor="human_reviewed", objectives={name: dict(minimum_gain=100, max_worse=0, minimum_clusters=10)}
    )
    assert rank(dict(baseline=baseline, candidate=candidate), pareto_policy)["frontier"] == ["baseline", "candidate"]
    pareto_policy["require_no_new_failures"] = True
    ranked = rank(dict(baseline=baseline, candidate=candidate), pareto_policy)
    assert ranked["frontier"] == ["baseline"]
    assert len(ranked["excluded"]["candidate"]["new_behavior_failures"]) == 10


def test_reviewed_replay_clusters_by_study_unit_including_conversation_turns():
    cases = [
        dict(id=str(i), action="respond", anchor="human_reviewed", reference="测试", speech_start_sample=0,
             speech_end_sample=1600, source_recording_id=f"file-{i}", speaker_id="speaker",
             session_id=f"session-{i % 2}", text_group_id="task")
        for i in range(20)
    ]
    samples = [dict(id=case["id"], action="respond", anchor="human_reviewed", trace=[], ok=True) for case in cases]
    for unit, count in (("session_id", 2), ("speaker_id", 1), ("text_group_id", 1), ("auto", 2)):
        attach_input_scores(samples, cases, unit)
        assert len({row["cluster_id"] for row in samples}) == count
        assert runner.latency_delta({row["cluster_id"]: [(100, 90)] for row in samples})["p50_ci95"] is None
    for i, case in enumerate(cases):
        case["turn_index"] = i // 2 + 1
    attach_input_scores(samples, cases, "speaker_id")
    assert {row["cluster_id"] for row in samples} == {"speaker"}
    assert samples[1]["session_id"] == "session-1"


def test_humdial_stop_uses_real_utterance_instead_of_the_initial_question(tmp_path):
    archive = tmp_path / "probe.zip"
    samples = np.zeros(32000, dtype=np.int16)
    samples[:1600] = 1000
    samples[16000:20000] = 2000
    audio = BytesIO()
    sf.write(audio, samples, 16000, format="WAV", subtype="PCM_16")
    with ZipFile(archive, "w") as file:
        file.writestr("input.wav", audio.getvalue())
        file.writestr(
            "input.json",
            json.dumps(
                {
                    "speech_segments": [
                        {"xmin": 0.0, "xmax": 0.1, "text": "请解释"},
                        {"xmin": 1.0, "xmax": 1.25, "text": "停下"},
                    ]
                }
            ),
        )
    with ZipFile(archive) as file:
        _, pcm, onset, end, start, reference = crop(file, "input.json", "wait")
    assert reference == "停下"
    assert (onset - start, end - start) == (1920, 5920)
    assert set(pcm) == {0, 2000}


def test_early_audio_is_retained_but_does_not_count_as_a_valid_reply():
    sample = dict(
        id="x",
        action="wait_then_respond",
        anchor="source_annotation",
        ok=False,
        early_commit=True,
        software_first_audio_ms=-120,
        software_content_first_audio_ms=400,
        speech_start_ms=200,
        trace=[
            {"type": "asr.partial", "at_ms": 400, "payload": {"text": "说"}},
            {"type": "asr.partial", "at_ms": 450, "payload": {"text": "说说"}},
            {"type": "asr.partial", "at_ms": 500, "payload": {"text": "说书"}},
        ],
    )
    attach_input_scores(
        [sample],
        [dict(id="x", reference="说书", action="wait_then_respond", speech_start_sample=0, speech_end_sample=6400)],
    )
    summary = summarize([sample])
    assert sample["first_partial_ms"] == 200
    assert summary["events"]["partial_revisions"] == 1
    assert summary["software_first_audio_ms"]["source_annotation"]["p50"] == -120
    assert summary["software_valid_first_audio_ms"]["source_annotation"]["count"] == 0
    assert summary["software_content_first_audio_ms"]["source_annotation"]["p50"] == 400
    assert summary["software_valid_content_first_audio_ms"]["source_annotation"]["count"] == 0


def test_pause_replacement_preserves_both_utterance_parts():
    speech = np.full(4800, 4000, dtype=np.int16)
    source = np.concatenate((speech, np.zeros(16000, dtype=np.int16), speech))
    edited, (left, right) = replace_pause(source, 470)
    assert right - left == 7520
    assert np.array_equal(edited[:left], speech)
    assert np.array_equal(edited[right:], speech)
    assert not edited[left:right].any()


def test_noise_only_reports_trigger_exposure_without_counting_missed_speech():
    sample = dict(
        id="noise",
        action="ignore",
        anchor="constructed",
        ok=False,
        trace=[{"type": "vad.start", "payload": {}}],
    )
    corpus = dict(id="noise", action="ignore", reference="", noise_exposure_ms=5000, condition="noise_only")
    attach_input_scores([sample], [corpus])
    result = summarize([sample])
    assert result["events"]["speech_missed"] == 0
    assert result["noise_only"]["false_vad_starts"] == 1
    assert result["noise_only"]["false_vad_starts_per_hour"] == 720


def test_overlap_scores_only_the_intervention_and_offsets_input_timestamps():
    case = dict(
        id="x",
        reference="explain that again",
        action="interrupt_then_respond",
        language="en",
        speech_start_sample=1600,
        speech_end_sample=9600,
    )
    trace = [
        {"type": "asr.final", "payload": {"text": "what is an encoder"}},
        {"type": "vad.start", "payload": {"speech_start_pts_ms": 1140, "preroll_included_ms": 300}},
        {"type": "asr.final", "payload": {"text": "explain that again"}},
    ]
    sample = dict(
        id="x",
        ok=True,
        trace=trace,
        intervention_trace_start=1,
        intervention_pts_offset_ms=1000,
    )
    summary = attach_input_scores([sample], [case])
    assert summary["english_actionable_wer"] == 0
    assert sample["hypothesis"] == "explain that again"
    assert sample["vad_input_onset_error_ms"] == 40
    assert sample["estimated_front_loss_ms"] == 0


def test_system_comparison_pairs_case_results_and_rejects_different_inputs():
    row = dict(id="case-a", action="respond", anchor="energy_proxy", ok=True, trace=[], ttfs_ms=400)
    baseline = dict(protocol="pi-v1", corpus_sha256="abc", summary={"passed": 1}, samples=[row])
    candidate = dict(baseline, samples=[dict(row, ok=False, ttfs_ms=500)])
    result = compare_system(baseline, candidate)
    assert result["new_behavior_failures"] == ["case-a"]
    assert result["latency_delta_ms"]["ttfs_ms"]["energy_proxy"]["p50"] == 100
    assert result["latency_delta_ms"]["ttfs_ms"]["energy_proxy"]["p50_ci95"] is None
    with pytest.raises(ValueError, match="corpus_sha256"):
        compare_system(baseline, dict(candidate, corpus_sha256="other"))


def test_interaction_metrics_match_one_commit_at_the_tail_and_keep_overlap_cohorts_separate():
    def trial(action, *times, **extra):
        trace = [{"type": "pi.submit", "at_ms": time} for time in times]
        return {"anchor": "human_reviewed", "action": action, "speech_end_ms": 100, "ok": True, "trace": trace, **extra}

    cancel = [{"type": "sent:generation.cancel", "at_ms": 120}]
    samples = [
        trial("respond", 40, 110, 145, intervention_trace_start=1),
        trial("wait_then_respond", 50, 130),
        trial("respond"),
        trial("stop", overlap_confirmed=True, software_stop_ms=40, trace=cancel),
        trial("keep_playing", overlap_confirmed=True, trace=cancel),
        trial("keep_playing", overlap_confirmed=True, condition="talking_to_other"),
    ]
    observed = interaction_metrics(samples)["human_reviewed"]
    assert observed["eot"] == {
        "expected": 3,
        "matched": 2,
        "missed": 1,
        "false_commits": 2,
        "recall": 0.66667,
        "precision": 0.5,
        "f1": 0.57143,
        "mean_commit_latency_ms": 20.0,
    }
    assert observed["mid_pause_cutoff"]["rate"] == 1
    assert observed["software_interruption_success"]["rate"] == 1
    assert observed["backchannel_false_cancel"]["rate"] == 1
    assert observed["other_speech_false_cancel"]["rate"] == 0


def test_latency_bootstrap_keeps_shared_sessions_together_and_uses_four_way_pairs():
    groups = {str(index): [(100, 105), (200, 205)] for index in range(10)}
    small = runner.latency_delta({key: groups[key] for key in list(groups)[:9]})
    assert small["clusters"] == 9
    assert small["p95"] == 5
    assert small["p95_ci95"] is None
    delta = runner.latency_delta(groups)
    assert delta["clusters"] == 10
    assert delta["p95_ci95"] == [5, 5]
    runs = {
        index: {"samples": [{"anchor": "human_reviewed", "ttfs_ms": value}, {"anchor": "human_reviewed"}]}
        for index, value in enumerate([100, 115, 110, 133])
    }
    assert runner.combination_interaction(runs)["ttfs_ms"]["human_reviewed"] == {
        "paired_samples": 1,
        "p50": 8,
        "p95": 8,
    }


def test_cutoff_delta_counts_repaired_cases_and_needs_independent_clusters_for_ci():
    first = dict(id="a", action="wait_then_respond", cluster_id="same-clip", ok=False, early_commit=True)
    second = dict(first, id="b")
    paired = [(first, dict(first, ok=True, early_commit=False)), (second, second)]
    evidence = runner.binary_deltas(paired)["mid_pause_cutoff"]
    assert evidence["fixed_failures"] == ["a"]
    assert evidence["paired_samples"] == 2
    assert evidence["delta"] == -0.5
    assert evidence["clusters"] == 1
    assert evidence["ci95"] is None
    independent = [(dict(old, cluster_id=index), new) for index, (old, new) in enumerate(paired * 5)]
    assert runner.binary_deltas(independent[:-1])["mid_pause_cutoff"]["ci95"] is None
    assert runner.binary_deltas(independent)["mid_pause_cutoff"]["ci95"] is not None


def test_timing_gate_distinguishes_engineering_gain_and_formal_proof():
    goal = dict(minimum_gain_ms=100, max_regression_ms=30, minimum_clusters=4)
    policy = dict(anchor="human_reviewed", primary="commit_ms.p50", timing={"commit_ms.p50": goal})
    comparison = dict(
        hard_failures={"candidate": {}},
        verified_playback=True,
        latency_delta_ms={"commit_ms": {"human_reviewed": dict(p50=-110, p50_ci95=[-160, -100], clusters=9)}},
    )
    timing = comparison["latency_delta_ms"]["commit_ms"]["human_reviewed"]
    assert runner.decide_timing(comparison, policy, "acceptance")["verdict"] == "insufficient_evidence"
    timing.update(clusters=10, p50_ci95=[-160, -40])
    assert runner.decide_timing(comparison, policy, "regression")["verdict"] == "insufficient_evidence"
    assert runner.decide_timing(comparison, policy, "regression")["timing_verdict"] == "improved"
    policy["require_no_new_failures"] = True
    assert runner.decide_timing(comparison, policy, "regression")["verdict"] == "improved"
    assert runner.decide_timing(comparison, policy, "acceptance")["verdict"] == "insufficient_evidence"
    comparison["hard_failures"]["candidate"]["stale_generation"] = ["trial"]
    assert runner.decide_timing(comparison, policy, "regression")["verdict"] == "regressed"


def test_seed_metadata_uses_target_text_and_preserves_sample_id(tmp_path):
    meta = tmp_path / "hardcase.lst"
    meta.write_text("zh-01.wav|参考文本|prompt.wav|测试文本\n", encoding="utf-8")
    assert read_prompts(meta) == [{"id": "zh-01", "category": "zh", "text": "测试文本"}]


def test_seed_scorer_rejects_missing_outputs_instead_of_reporting_an_optimistic_average(tmp_path):
    raw = tmp_path / "seed.tsv"
    raw.write_text("a.wav\t0.25\t语音测试\t语音测\t0\t0.25\t0\n", encoding="utf-8")
    assert parse_scores(raw, {"a.wav": ("a", "语音测试")})["a"]["cer"] == 0.25
    with pytest.raises(ValueError, match="did not cover every audio"):
        parse_scores(raw, {"a.wav": ("a", "语音测试"), "b.wav": ("b", "中文")})


def test_listening_scores_require_complete_paired_ratings(tmp_path):
    key = tmp_path / "key.json"
    key.write_text(json.dumps({"clip1": {"side": "candidate"}, "clip2": {"side": "baseline"}}), encoding="utf-8")
    ratings = tmp_path / "ratings.tsv"
    ratings.write_text("clip\tnaturalness_1_to_5\nclip1\t5\nclip2\t3\n", encoding="utf-8")
    assert score_listening(key, [ratings])["mos_delta"] == 2
    ratings.write_text("clip\tnaturalness_1_to_5\nclip1\t5\nclip1\t3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="one rating per blind clip"):
        score_listening(key, [ratings])


def test_loopback_requires_audible_stop_and_confirmation_silence():
    pcm = np.zeros((1000, 2), dtype=np.float32)
    pcm[300:600, 1] = 0.25
    case = dict(
        id="x",
        playback_channel=1,
        event="stop",
        user_anchor_sample=450,
        window_start_sample=200,
        window_end_sample=900,
        threshold_dbfs=-40,
        channel_offset_ms=5,
    )
    assert measure(case, pcm, 1000)["latency_ms"] == 145
    assert measure(dict(case, window_end_sample=650), pcm, 1000)["failure"] == "stop_not_observed"
    assert measure(dict(case, event="response"), pcm, 1000)["latency_ms"] == -155


def test_echo_only_erle_and_doubletalk_are_reported_separately():
    t = np.arange(16000) / 16000
    scores = measure_echo(np.sin(2 * np.pi * 220 * t), np.sin(2 * np.pi * 440 * t))
    assert abs(scores["off"]["echo_only_erle_db"]) < 1e-6
    assert scores["on"]["echo_only_erle_db"] > 15
    assert scores["on"]["doubletalk"]["-20"]["near_end_active_samples"] > 0
    assert "echo_only_erle_db" not in scores["on"]["doubletalk"]["-20"]


def test_system_rounds_reverse_process_order_without_losing_pairing(tmp_path, monkeypatch):
    out = tmp_path / "rounds"
    calls = []

    def fake_run(pair, directory, limit, reviewed, split, cluster_by, pipeline_args):
        assert cluster_by == "auto"
        assert pipeline_args == ["--audio-frontend", "webrtc", "--barge-in", "final"]
        calls.append(pair[0])
        sample = dict(id="one", action="respond", anchor="energy_proxy", trace=[], ok=True, ttfs_ms=10 + len(calls))
        return dict(protocol="pi", corpus_sha256="same", summary={"passed": 1}, samples=[sample])

    monkeypatch.setattr(runner, "system_run", fake_run)
    monkeypatch.setattr(
        "sys.argv",
        [
            "runner",
            "--mode",
            "system",
            "--baseline",
            "whisper_base",
            "--candidate",
            "whisper_turbo",
            "--rounds",
            "2",
            "--audio-frontend",
            "webrtc",
            "--barge-in",
            "final",
            "--out",
            str(out),
        ],
    )
    runner.main()
    assert calls == ["whisper_base", "whisper_turbo", "whisper_turbo", "whisper_base"]
    reports = json.loads((out / "comparison.json").read_text(encoding="utf-8"))
    deltas = [
        item["comparisons"][0]["latency_delta_ms"]["ttfs_ms"]["energy_proxy"]["p50"] for item in reports["rounds"]
    ]
    assert deltas == [1, -1]


@pytest.mark.parametrize("split,asr,strategy", [
    ("acceptance", "sensevoice", "hybrid"),
    ("regression", "qwen3_gguf", "hybrid"),
    ("regression", "sensevoice", None),
])
def test_playback_rules_require_explicit_sensevoice_hybrid_regression(tmp_path, split, asr, strategy):
    output = tmp_path / "replay"
    with pytest.raises(ValueError, match="Playback rules"):
        run_pi_replay(asr, "melo", None, None, output, split=split, turn_strategy=strategy, playback_rules=True)
    assert not output.exists()
