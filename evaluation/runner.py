"""Run paired VoiceAgent regressions using separate model processes."""

import argparse
import itertools
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from evaluation import MINIMUM_BOOTSTRAP_CLUSTERS
from evaluation.end_to_end import (
    ACCEPTANCE_CLUSTER_BY, CLUSTER_BY, REPLAY_ASR_ENGINES, REPLAY_PROTOCOL, REPLAY_TTS_ENGINES, TIMING_METRICS,
    add_pipeline_arguments,
)
from evaluation.end_to_end.interaction_metrics import RESPONSE_ACTIONS, interaction_metrics, response_coverage

ASR = REPLAY_ASR_ENGINES
TTS = REPLAY_TTS_ENGINES
TTS_COMPONENT_ENGINES = TTS


def config(value):
    asr, separator, tts = value.partition(":")
    if asr not in ASR or separator and tts not in TTS:
        raise argparse.ArgumentTypeError("Expected ASR or ASR:TTS")
    return asr, tts or "melo"


def hard_failures(report):
    return {
        key: ids
        for key, ids in {
            "replay_or_backend_error": [row["id"] for row in report["samples"] if row.get("error")],
            "stale_generation": [row["id"] for row in report["samples"] if row.get("old_audio_replayed")],
        }.items()
        if ids
    }


def latency_delta(groups):
    values = [np.array(group) for group in groups.values()]

    def quantile_delta(pairs):
        old, new = np.percentile(pairs, [50, 95], axis=0).T
        return new - old

    pairs = np.concatenate(values)
    point = quantile_delta(pairs)
    intervals = [None, None]
    if None not in groups and len(values) >= MINIMUM_BOOTSTRAP_CLUSTERS:
        rng = np.random.default_rng(0)
        draws = rng.integers(len(values), size=(2000, len(values)))
        deltas = [quantile_delta(np.concatenate([values[i] for i in draw])) for draw in draws]
        intervals = np.percentile(deltas, [2.5, 97.5], axis=0).T.tolist()
    return {
        "paired_samples": len(pairs),
        "clusters": len(values) - (None in groups),
        "p50": float(point[0]),
        "p95": float(point[1]),
        "p50_ci95": intervals[0],
        "p95_ci95": intervals[1],
    }


def binary_outcomes():
    def false_cancel(sample):
        if sample["action"] == "keep_playing" and sample.get("overlap_confirmed"):
            observed = sample["trace"][sample.get("intervention_trace_start", 0) :]
            return any(event["type"] == "sent:generation.cancel" for event in observed)
        return None

    return {
        "case_failed": lambda row: not row["ok"],
        "mid_pause_cutoff": lambda row: row.get("early_commit") if row["action"] == "wait_then_respond" else None,
        "false_playback_cancel": false_cancel,
        "interruption_failed": lambda row: (
            not row["ok"] or row.get("software_stop_ms") is None
            if row["action"] in ("stop", "interrupt_then_respond") and row.get("overlap_confirmed")
            else None
        ),
        "stop_failed": lambda row: not row["ok"] if row["action"] == "stop" else None,
        "speech_missed": lambda row: (
            not row["detected_speech"]
            if row["action"] != "ignore" and isinstance(row.get("detected_speech"), bool)
            else None
        ),
    }


def binary_deltas(pairs):
    results = {}
    for metric, outcome in binary_outcomes().items():
        groups = defaultdict(lambda: [0, 0, 0])
        new, fixed = [], []
        for old, candidate in pairs:
            if old.get("error") or candidate.get("error"):
                continue
            old_failed, new_failed = outcome(old), outcome(candidate)
            if old_failed is None or new_failed is None:
                continue
            counts = groups[old.get("cluster_id", old["id"])]
            counts[0] += old_failed
            counts[1] += new_failed
            counts[2] += 1
            if old_failed != new_failed:
                (new if new_failed else fixed).append(old["id"])
        if not groups:
            continue
        grouped = np.array(list(groups.values()))
        old_failures, new_failures, samples = grouped.sum(axis=0).tolist()
        interval = None
        if None not in groups and len(grouped) >= MINIMUM_BOOTSTRAP_CLUSTERS and (new or fixed):
            rng = np.random.default_rng(0)
            draws = grouped[rng.integers(len(grouped), size=(2000, len(grouped)))].sum(axis=1)
            interval = np.percentile((draws[:, 1] - draws[:, 0]) / draws[:, 2], [2.5, 97.5]).tolist()
        results[metric] = {
            "paired_samples": samples,
            "clusters": len(grouped) - (None in groups),
            "baseline_failures": old_failures,
            "candidate_failures": new_failures,
            "delta": (new_failures - old_failures) / samples,
            "ci95": interval,
            "new_failures": new,
            "fixed_failures": fixed,
        }
    return results


def memory_peaks(report):
    wddm = report["summary"].get("wddm_gpu_memory", {})
    return {
        "torch_reserved_mib": max(
            (row["peak_reserved_mib"] for row in report["samples"] if row.get("peak_reserved_mib") is not None),
            default=None,
        ),
        "wddm_dedicated_mib": wddm.get("dedicated_mib", {}).get("max"),
        "wddm_shared_mib": wddm.get("shared_mib", {}).get("max"),
    }


def new_behavior_failures(pairs):
    return [old["id"] for old, new in pairs if old["ok"] and not new["ok"]]


def compare_system(before, after):
    if before.get("language", "zh") != after.get("language", "zh"):
        raise ValueError("System reports differ in ASR language")
    for key in ("protocol", "corpus_sha256", "split", "cluster_by"):
        if before.get(key) != after.get(key):
            raise ValueError(f"System reports differ in {key}")
    pairs = list(zip(before["samples"], after["samples"], strict=True))
    if any((a["id"], a["action"], a["anchor"]) != (b["id"], b["action"], b["anchor"]) for a, b in pairs):
        raise ValueError("System reports have different cases, order, or timing anchors")
    if any(a.get("cluster_id") != b.get("cluster_id") for a, b in pairs):
        raise ValueError("System reports have different case clusters")
    feature_sources = {}
    for side, report in (("baseline", before), ("candidate", after)):
        feature_sources[side] = sorted(
            {
                (event["payload"]["feature_source"], event["payload"]["feature_dim"])
                for sample in report["samples"]
                for event in sample["trace"]
                if event["type"] == "turn.prediction" and "feature_source" in event["payload"]
            }
        )
    changes = {
        "runs": {
            side: {
                key: report.get(key)
                for key in ("commit", "code_sha256", "asr", "tts", "split", "corpus_sha256", "runtime_config_sha256")
            }
            for side, report in (("baseline", before), ("candidate", after))
        },
        "baseline": before["summary"]
        | {
            "interaction": before["summary"].get("interaction") or interaction_metrics(before["samples"]),
        },
        "candidate": after["summary"]
        | {
            "interaction": after["summary"].get("interaction") or interaction_metrics(after["samples"]),
        },
        "features_observed": feature_sources,
        "fixed_behavior": [a["id"] for a, b in pairs if not a["ok"] and b["ok"]],
        "new_behavior_failures": new_behavior_failures(pairs),
        "verified_playback": before.get("protocol") == REPLAY_PROTOCOL and bool(pairs),
        "cluster_by": before.get("cluster_by"),
        "response_coverage": {
            "baseline": response_coverage(before["samples"]),
            "candidate": response_coverage(after["samples"]),
            "common_successes": sum(a["ok"] and b["ok"] for a, b in pairs if a["action"] in RESPONSE_ACTIONS),
        },
        "hard_failures": {"baseline": hard_failures(before), "candidate": hard_failures(after)},
        "binary_deltas": binary_deltas(pairs),
        "latency_delta_ms": {},
    }
    for metric in TIMING_METRICS:
        for anchor in sorted({a["anchor"] for a, _ in pairs}):
            comparable = defaultdict(list)
            for a, b in pairs:
                if a["anchor"] == anchor and a.get(metric) is not None and b.get(metric) is not None:
                    comparable[a.get("cluster_id", a["id"])].append((a[metric], b[metric]))
            if comparable:
                changes["latency_delta_ms"].setdefault(metric, {})[anchor] = latency_delta(comparable)
    old_memory, new_memory = memory_peaks(before), memory_peaks(after)
    changes["memory_peaks"] = {}
    for key, old in old_memory.items():
        new = new_memory[key]
        if old is not None or new is not None:
            changes["memory_peaks"][key] = {
                "baseline": old,
                "candidate": new,
                "delta": new - old if old is not None and new is not None else None,
            }
    return changes


def combination_interaction(runs):
    rows = zip(*(runs[index]["samples"] for index in range(4)), strict=True)
    paired = defaultdict(list)
    for trials in rows:
        for metric in TIMING_METRICS:
            values = [row.get(metric) for row in trials]
            if all(value is not None for value in values):
                paired[metric, trials[0]["anchor"]].append(values)
    interactions = {}
    for (metric, anchor), values in paired.items():
        percentiles = np.percentile(values, [50, 95], axis=0)
        # Order: A1/T1, A1/T2, A2/T1, A2/T2. Use only cases seen in all four cells.
        interaction = percentiles[:, 3] - percentiles[:, 1] - (percentiles[:, 2] - percentiles[:, 0])
        interactions.setdefault(metric, {})[anchor] = {
            "paired_samples": len(values),
            "p50": float(interaction[0]),
            "p95": float(interaction[1]),
        }
    return interactions


def timing_goals(policy):
    timing = policy.get("timing", {})
    behavior = policy.get("behavior", {})
    if policy.get("primary") not in timing.keys() | behavior.keys() or timing.keys() & behavior.keys():
        raise ValueError("A unique primary metric must appear in timing or behavior")
    for name, goal in (timing | behavior).items():
        if name in timing:
            metric, _, delta_key = name.partition(".")
            if metric not in TIMING_METRICS or delta_key not in ("p50", "p95"):
                raise ValueError(f"Unsupported timing goal: {name}")
            unit = "ms"
        else:
            metric, delta_key, unit = name, "delta", "pp"
        cluster_count = goal.get("minimum_clusters")
        minimum, limit = goal.get(f"minimum_gain_{unit}"), goal.get(f"max_regression_{unit}")
        if (
            type(cluster_count) is not int
            or cluster_count < 2
            or type(minimum) not in (int, float)
            or not 0 < minimum < np.inf
            or type(limit) not in (int, float)
            or not 0 <= limit < np.inf
        ):
            raise ValueError(f"Invalid tolerances for {name}")
        yield name, metric, delta_key, unit, cluster_count, minimum, limit


def decide_timing(comparison, policy, split):
    """Apply declared paired tolerances, with positive values meaning gains."""
    anchor = "human_reviewed" if split == "acceptance" else policy["anchor"]
    evaluated = {}
    for name, metric, delta_key, unit, cluster_count, minimum, limit in timing_goals(policy):
        if unit == "ms":
            evidence = comparison["latency_delta_ms"].get(metric, {}).get(anchor, {})
            interval = evidence.get(f"{delta_key}_ci95")
            scale = 1
        else:
            evidence = comparison.get("binary_deltas", {}).get(name, {})
            interval = evidence.get("ci95")
            scale = 100
        if interval is None or evidence["clusters"] < max(cluster_count, MINIMUM_BOOTSTRAP_CLUSTERS):
            evaluated[name] = {"status": "insufficient_evidence", "clusters": evidence.get("clusters", 0)}
            continue
        point = -evidence[delta_key] * scale
        low, high = -interval[1] * scale, -interval[0] * scale
        status = "insufficient_evidence"
        if high < -limit:
            status = "regressed"
        elif low >= -limit:
            if (split == "acceptance" and low >= minimum) or (split != "acceptance" and low > 0 and point >= minimum):
                status = "improved"
            elif high <= limit:
                status = "equivalent"
            else:
                status = "noninferior"
        evaluated[name] = {
            "status": status,
            f"gain_{unit}": point,
            f"ci95_{unit}": [low, high],
            "clusters": evidence["clusters"],
        }
    primary = policy["primary"]
    statuses = {metric["status"] for metric in evaluated.values()}
    verdict = evaluated[primary]["status"]
    if comparison["hard_failures"]["candidate"] or "regressed" in statuses:
        verdict = "regressed"
    elif "insufficient_evidence" in statuses or verdict == "noninferior":
        verdict = "insufficient_evidence"
    timing_verdict = verdict
    behavior_gate = "insufficient_evidence"
    if comparison.get("new_behavior_failures") or comparison["hard_failures"]["candidate"]:
        behavior_gate = "regressed"
        verdict = "regressed"
    elif policy.get("require_no_new_failures") is True and comparison.get("verified_playback"):
        behavior_gate = "passed"
    elif verdict != "regressed":
        verdict = "insufficient_evidence"
    return {
        "verdict": verdict,
        "timing_verdict": timing_verdict,
        "behavior_gate": behavior_gate,
        "anchor": anchor,
        "primary": primary,
        "metrics": evaluated,
    }


def system_run(engines, directory, limit, reviewed, split, cluster_by, pipeline_args=()):
    asr, tts = engines
    args = ["--asr", asr, "--tts", tts, "--out", str(directory), "--cluster-by", cluster_by]
    if limit is not None:
        args += ["--limit", str(limit)]
    if reviewed is not None:
        args += ["--reviewed", str(reviewed), "--split", split]
    subprocess.run([sys.executable, "-m", "evaluation.end_to_end.run_pi_replay", *args, *pipeline_args], check=True)
    return json.loads((directory / "report.json").read_text(encoding="utf-8"))


def write_report(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def compare_tts(baseline, candidate):
    from evaluation.asr.mixed_metrics import mixed_scores, paired_mer, paired_technical_recall
    from evaluation.tts.benchmark import timing_percentiles

    for key in ("protocol", "prompts_sha256", "scorer"):
        if baseline[key] != candidate[key]:
            raise ValueError(f"TTS reports differ in {key}")
    if any(
        (a["id"], a["text"]) != (b["id"], b["text"]) for a, b in zip(baseline["rows"], candidate["rows"], strict=True)
    ):
        raise ValueError("TTS reports have different prompts or order")
    before, after = baseline["mixed"]["mer"], candidate["mixed"]["mer"]
    old_scores, new_scores = [
        mixed_scores([dict(row, source=row.get("source_set", "project")) for row in report["rows"]])
        for report in (baseline, candidate)
    ]
    old_summary, new_summary = [
        {**report["summary"], **timing_percentiles(report["rows"])} for report in (baseline, candidate)
    ]
    return {
        "baseline": old_summary,
        "candidate": new_summary,
        "delta": {
            key: new_summary[key] - value
            for key, value in old_summary.items()
            if value is not None and new_summary.get(key) is not None
        },
        "mer_delta": after - before if before is not None and after is not None else None,
        "paired_mer": paired_mer(old_scores, new_scores),
        "paired_technical_recall": paired_technical_recall(old_scores, new_scores),
        "technical_recall": {
            side: {
                key: report["mixed"][key]
                for key in ("technical_correct", "technical_reference", "technical_false_positives")
            }
            for side, report in (("baseline", baseline), ("candidate", candidate))
        },
    }


def tts_run(engines, out, prompts):
    command = [sys.executable, "-m", "evaluation.tts.benchmark"]
    directories = []
    for index, engine in enumerate(engines):
        directory = out / f"{index + 1}-{engine}"
        args = ["synthesize", "--engine", engine, "--out", str(directory)]
        if prompts is not None:
            args += ["--prompts", str(prompts)]
        subprocess.run([*command, *args], check=True)
        directories.append(directory)
    subprocess.run([*command, "score", *(str(path) for path in directories)], check=True)
    baseline, candidate = [json.loads((path / "report.json").read_text(encoding="utf-8")) for path in directories]
    write_report(out / "comparison.json", compare_tts(baseline, candidate))


def asr_comparison(before, after, result):
    return {
        "corpus_sha256": after["corpus_sha256"],
        "baseline": {"engine": before["engine"], "summary": before["summary"]},
        "candidate": {"engine": after["engine"], "summary": after["summary"]},
        "delta": result["delta"],
        "mixed": result.get("mixed"),
        "changed_transcripts": len(result["changes"]),
    }


def asr_policy(data):
    policy = data["asr"]
    gain, tolerance, groups = (policy.get(name) for name in ("minimum_gain_pp", "max_regression_pp", "minimum_groups"))
    if (
        gain is not None and (type(gain) not in (int, float) or not 0 < gain < np.inf)
        or type(tolerance) not in (int, float)
        or not 0 <= tolerance < np.inf
        or type(groups) is not int
        or groups < 2
    ):
        raise ValueError("Invalid ASR acceptance thresholds")
    return policy


def decide_asr(before, after, policy):
    paired = after["comparison"]["mixed"]["paired_mer"]
    if before["summary"]["failed"] or after["summary"]["failed"]:
        return "failed"
    if not paired or not paired["ci95"] or paired["groups"] < max(policy["minimum_groups"], MINIMUM_BOOTSTRAP_CLUSTERS):
        return "insufficient_evidence"
    low, high = (value * 100 for value in paired["ci95"])
    if low > policy["max_regression_pp"]:
        return "regressed"
    gain = policy.get("minimum_gain_pp")
    if gain is not None and high <= -gain:
        return "improved"
    if gain is None and high <= policy["max_regression_pp"]:
        return "noninferior"
    return "insufficient_evidence"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("component", "system", "combination", "compare"), required=True)
    parser.add_argument("--suite", choices=("asr", "tts", "core"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--corpus", action="append", type=Path, help="ASR component corpus, repeat for multiple sources"
    )
    parser.add_argument("--prompts", type=Path, help="Fixed TTS text TSV")
    parser.add_argument("--reviewed", type=Path, help="Fixed system JSONL with human or dataset speech boundaries")
    parser.add_argument("--split", choices=("regression", "acceptance"), default="regression")
    parser.add_argument("--cluster-by", choices=CLUSTER_BY, help="System replay clustering; acceptance uses the lock")
    parser.add_argument("--baseline", required=True, metavar="ENGINE_OR_REPORT")
    parser.add_argument("--candidate", required=True, metavar="ENGINE_OR_REPORT")
    parser.add_argument("--limit", type=int, choices=range(1, 16), metavar="1..15", help="Limit the system smoke suite")
    parser.add_argument("--rounds", type=int, default=1, help="Independent system rounds in alternating order")
    parser.add_argument("--timing-policy", "--policy", type=Path, help="Frozen thresholds for system or ASR acceptance")
    parser.add_argument("--acceptance-lock", type=Path, help="Held-out dataset and frozen experiment audit")
    add_pipeline_arguments(parser)
    args = parser.parse_args()
    pipeline_args = [
        arg
        for option, value in (
            ("--audio-frontend", args.audio_frontend if args.audio_frontend != "legacy" else None),
            ("--turn-strategy", args.turn_strategy),
            ("--barge-in", args.barge_in),
            ("--playback-profile", args.playback_profile),
        )
        if value is not None
        for arg in (option, value)
    ]
    if pipeline_args and (args.mode not in ("system", "combination") or args.split == "acceptance"):
        parser.error("Pipeline overrides apply to system and combination regressions")
    policy = None
    lock_digest = None
    cluster_by = args.cluster_by or "auto"
    formal_asr = args.mode == "component" and args.suite == "asr" and args.split == "acceptance"
    if args.timing_policy:
        if (
            (args.mode not in ("system", "compare") and not formal_asr)
            or args.rounds != 1
            or (not formal_asr and args.suite in ("asr", "tts"))
        ):
            parser.error("A policy applies to one system A/B round or a frozen ASR acceptance run")
        policy = json.loads(args.timing_policy.read_text(encoding="utf-8"))
    if (
        args.acceptance_lock
        and not formal_asr
        and not (args.mode == "system" and args.split == "acceptance" and args.reviewed and args.timing_policy)
    ):
        parser.error("The acceptance lock requires a reviewed acceptance A/B and timing policy")
    if args.split == "acceptance" and not (args.acceptance_lock and policy):
        parser.error("A formal decision requires --acceptance-lock and --policy")
    if args.cluster_by and args.mode not in ("system", "combination"):
        parser.error("--cluster-by applies to system or combination replay")
    if args.mode == "compare":
        if args.suite not in ("core", "tts", "asr") or any(
            (args.corpus, args.prompts, args.reviewed, args.limit, args.split != "regression", args.rounds != 1)
        ):
            parser.error("Compare reads two saved ASR, TTS or core reports")
        before, after = [json.loads(Path(path).read_text(encoding="utf-8")) for path in (args.baseline, args.candidate)]
        if args.suite == "asr":
            from evaluation.asr.qwen3_benchmark import compare

            comparison = {
                "corpora": [
                    {
                        **asr_comparison(before, after, compare(before, after)),
                        "reports": {"baseline": args.baseline, "candidate": args.candidate},
                    }
                ]
            }
        else:
            comparison = (compare_system if args.suite == "core" else compare_tts)(before, after)
        if policy is not None:
            if before.get("split") == "acceptance":
                parser.error("Acceptance policies are frozen before the run")
            comparison["timing_policy"] = policy
            comparison["timing_decision"] = decide_timing(comparison, policy, "regression")
        args.out.mkdir(parents=True, exist_ok=False)
        write_report(args.out / "comparison.json", comparison)
        return
    if args.rounds < 1 or args.mode == "component" and args.rounds != 1:
        parser.error("--rounds sets a positive number of system or combination rounds")
    if args.suite == "tts":
        if (
            args.mode != "component"
            or args.corpus
            or args.limit
            or args.reviewed
            or args.split != "regression"
            or args.baseline not in TTS_COMPONENT_ENGINES
            or args.candidate not in TTS_COMPONENT_ENGINES
        ):
            parser.error(f"TTS component comparison uses --baseline and --candidate from {', '.join(TTS_COMPONENT_ENGINES)}")
        args.out.mkdir(parents=True, exist_ok=False)
        tts_run((args.baseline, args.candidate), args.out, args.prompts)
        return
    if (
        args.prompts is not None
        or args.suite == "asr"
        and args.mode != "component"
        or (args.suite == "core" and args.mode == "component")
    ):
        parser.error("Choose asr/tts for component or core for system/combination")
    try:
        args.baseline, args.candidate = config(args.baseline), config(args.candidate)
    except argparse.ArgumentTypeError as exc:
        parser.error(str(exc))
    changed = sum(a != b for a, b in zip(args.baseline, args.candidate, strict=True))
    if (
        not formal_asr
        and args.split == "acceptance"
        and (args.mode != "system" or args.reviewed is None or args.limit is not None)
    ):
        parser.error("Acceptance requires the entire reviewed system split and a frozen A/B")
    if args.reviewed and args.mode == "component":
        parser.error("--reviewed is for system and combination")
    if args.mode == "component" and (
        not args.corpus or args.limit is not None or (not formal_asr and args.baseline[1] != args.candidate[1])
    ):
        parser.error("ASR component mode needs --corpus and compares only ASR")
    if args.mode == "system" and ((changed > 1 and not args.acceptance_lock) or args.corpus):
        parser.error("System regressions change at most one engine; paired release comparisons require a lock")
    if args.mode == "combination" and (changed != 2 or args.corpus):
        parser.error("Combination mode requires two distinct ASRs and two distinct TTS engines")
    if formal_asr:
        from evaluation.acceptance import verify_asr_lock

        if len(args.corpus) != 1:
            parser.error("ASR acceptance requires one complete frozen corpus")
        policy = asr_policy(policy)
        asr_lock_args = (
            args.acceptance_lock,
            args.corpus[0] / "manifest.jsonl",
            args.timing_policy,
            ":".join(args.baseline),
            ":".join(args.candidate),
        )
        lock_digest = verify_asr_lock(*asr_lock_args)
        reviewed_asr = json.loads(args.acceptance_lock.read_text(encoding="utf-8"))["asr"].get("source") == "reviewed"
    elif args.acceptance_lock:
        from evaluation.acceptance import verify_lock

        list(timing_goals(policy))
        lock_args = (
            args.acceptance_lock,
            args.reviewed,
            args.timing_policy,
            ":".join(args.baseline),
            ":".join(args.candidate),
        )
        lock_digest = verify_lock(*lock_args)
        audit_mode = json.loads(args.acceptance_lock.read_text(encoding="utf-8"))["audit"].get("mode")
        cluster_by = ACCEPTANCE_CLUSTER_BY.get(audit_mode)
        if cluster_by is None or args.cluster_by is not None and args.cluster_by != cluster_by:
            parser.error("System acceptance clustering must match the frozen audit mode")
    args.out.mkdir(parents=True, exist_ok=False)
    if args.mode == "component":
        comparisons = []
        for index, corpus in enumerate(args.corpus):
            baseline = args.out / f"{index + 1}-{corpus.name}-baseline.json"
            candidate = args.out / f"{index + 1}-{corpus.name}-candidate.json"
            command = [sys.executable, "-m", "evaluation.asr.qwen3_benchmark", "--corpus", str(corpus)]
            if formal_asr and reviewed_asr:
                command.append("--reviewed")
            for engine, report, options in (
                (args.baseline[0], baseline, []),
                (args.candidate[0], candidate, ["--baseline", str(baseline)]),
            ):
                run = subprocess.run(
                    [*command, "--engine", engine, "--out", str(report), *options], check=not formal_asr
                )
                if run.returncode and not (run.returncode == 1 and report.is_file()):
                    run.check_returncode()
            before, after = [json.loads(path.read_text(encoding="utf-8")) for path in (baseline, candidate)]
            comparisons.append(
                {
                    "corpus": corpus.name,
                    **asr_comparison(before, after, after["comparison"]),
                    "reports": {"baseline": baseline.name, "candidate": candidate.name},
                }
            )
        report = {"split": args.split, "corpora": comparisons}
        if formal_asr:
            from evaluation.asr.build_qwen3_corpus import sha256

            if verify_asr_lock(*asr_lock_args) != lock_digest:
                raise ValueError("ASR acceptance changed during inference")
            report["acceptance_lock_sha256"] = lock_digest
            write_report(
                args.out / "acceptance.json",
                {
                    "acceptance_lock_sha256": lock_digest,
                    "report_sha256": {"baseline": sha256(baseline), "candidate": sha256(candidate)},
                    "policy": policy,
                    "paired_mer": after["comparison"]["mixed"]["paired_mer"],
                    "verdict": decide_asr(before, after, policy),
                },
            )
        write_report(args.out / "comparison.json", report)
        return
    engines = (args.baseline, args.candidate)
    if args.mode == "combination":
        engines = tuple(itertools.product((args.baseline[0], args.candidate[0]), (args.baseline[1], args.candidate[1])))
    rounds = []
    for repeat in range(args.rounds):
        folder = args.out if args.rounds == 1 else args.out / f"round-{repeat + 1}"
        order = list(enumerate(engines))
        if repeat % 2:
            order.reverse()
        runs = {
            index: system_run(
                pair, folder / f"{index + 1}-{pair[0]}-{pair[1]}", args.limit, args.reviewed, args.split, cluster_by,
                pipeline_args,
            )
            for index, pair in order
        }
        round_report = {
            "order": [pair for _, pair in order],
            "comparisons": [
                {"engines": pair, **compare_system(runs[0], runs[index])}
                for index, pair in enumerate(engines[1:], start=1)
            ],
        }
        if args.mode == "combination":
            round_report["interaction_delta_ms"] = combination_interaction(runs)
        rounds.append(round_report)
    result = {"mode": args.mode, **rounds[0]}
    if len(rounds) > 1:
        result["rounds"] = rounds
    if policy is not None:
        result["timing_policy"] = policy
        result["timing_decision"] = decide_timing(result["comparisons"][0], policy, args.split)
    if lock_digest is not None:
        if verify_lock(*lock_args) != lock_digest:
            raise ValueError("Acceptance lock changed during the run")
        result["acceptance_lock_sha256"] = lock_digest
        result["decision_scope"] = "software_replay"
    write_report(args.out / "comparison.json", result)


if __name__ == "__main__":
    main()
