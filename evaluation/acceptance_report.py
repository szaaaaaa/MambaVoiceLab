"""Combine formal reports for one frozen VoiceAgent release experiment."""

import argparse
import json
import math
from pathlib import Path

from evaluation import MINIMUM_BOOTSTRAP_CLUSTERS
from evaluation.acceptance import PROTOCOL, verify_lock, verify_reviewed_audio
from evaluation.asr.build_qwen3_corpus import read_rows, sha256
from evaluation.end_to_end import ACCEPTANCE_CLUSTER_BY
from evaluation.end_to_end.score_loopback import PAIRED_PROTOCOL, hardware_goals
from evaluation.end_to_end.score_stability import stability_thresholds
from evaluation.runner import asr_policy, config, timing_goals

DECISIONS = {"system": "timing_decision", "hardware": "hardware_decision", "listening": "listening_decision"}
REPORT_PROTOCOLS = {
    "hardware": PAIRED_PROTOCOL,
    "stability": "voice-agent-hardware-stability-v1",
    "listening": "voice-agent-tts-listening-panel-v1",
}
PASS = {"improved", "equivalent", "noninferior", "passed"}
FAIL = {"regressed", "failed"}
MEMORY_METRICS = {"torch_reserved_mib", "wddm_dedicated_mib", "wddm_shared_mib"}


def resource_gate(system, budgets):
    if not budgets:
        return {"verdict": "insufficient_evidence", "reason": "missing_frozen_budget"}
    if budgets.keys() - MEMORY_METRICS or any(
        type(value) not in (int, float) or not math.isfinite(value) or value <= 0 for value in budgets.values()
    ):
        raise ValueError("Resource budgets must name measured memory peaks in MiB")
    peaks = system["comparisons"][0]["memory_peaks"] if system else {}
    observed = {
        name: {"budget_mib": limit, "peak_mib": peaks.get(name, {}).get("candidate")} for name, limit in budgets.items()
    }
    values = list(observed.values())
    if any(row["peak_mib"] is not None and row["peak_mib"] > row["budget_mib"] for row in values):
        verdict = "regressed"
    elif any(row["peak_mib"] is None or not math.isfinite(row["peak_mib"]) for row in values):
        verdict = "insufficient_evidence"
    else:
        verdict = "passed"
    return {"verdict": verdict, "metrics": observed}


def required_gates(lock, policy):
    baseline, candidate = (lock[side].split(":", 1) for side in ("baseline", "candidate"))
    gates = ["system", "hardware", "stability"]
    for gate, index in (("asr", 0), ("listening", 1)):
        if baseline[index] != candidate[index] or gate in policy:
            gates.append(gate)
    return gates, [baseline, candidate]


def enough_bootstrap_clusters(name, decision):
    if name == "asr":
        counts = [(decision.get("paired_mer") or {}).get("groups", 0)]
    elif name == "system":
        counts = [row.get("clusters", 0) for row in decision.get("metrics", {}).values()]
    elif name == "hardware":
        counts = [
            row.get("paired_sessions", 0) for events in decision.get("by_device", {}).values() for row in events.values()
        ]
    else:
        return True
    return min(counts, default=0) >= MINIMUM_BOOTSTRAP_CLUSTERS


def preflight(lock_path, policy_path, reviewed):
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    digest = verify_lock(lock_path, reviewed, policy_path, lock["baseline"], lock["candidate"])
    for side in ("baseline", "candidate"):
        frozen = lock[side]
        try:
            canonical = ":".join(config(frozen))
        except argparse.ArgumentTypeError as exc:
            raise ValueError(f"Unsupported system {side}: {frozen}") from exc
        if frozen != canonical:
            raise ValueError(f"Use an explicit ASR:TTS configuration for {side}")
    required, _ = required_gates(lock, policy)
    missing = [name for name in (*required[1:], "resources") if not policy.get(name)]
    missing.extend(f"{name} selection" for name in ("asr", "listening") if name in required and not lock.get(name))
    if missing:
        raise ValueError(f"Incomplete release policy or lock: {', '.join(missing)}")
    if policy.get("require_no_new_failures") is not True:
        raise ValueError("Release policy must require no new behavior failures")
    list(timing_goals(policy))
    held = {row["sample_id"]: row for row in read_rows(reviewed) if row["split"] == "acceptance"}
    root = reviewed.resolve().parent
    for row in held.values():
        verify_reviewed_audio(root, row)
    list(hardware_goals(policy["hardware"], held))
    stability_thresholds(policy["stability"])
    if "asr" in required:
        asr_policy(policy)
    if "listening" in required:
        from evaluation.tts.panel import listening_thresholds

        listening_thresholds(policy["listening"])
    resource_gate(None, policy["resources"])
    return {
        "protocol": "voice-agent-release-preflight-v1",
        "acceptance_lock_sha256": digest,
        "baseline": lock["baseline"],
        "candidate": lock["candidate"],
        "required_reports": required,
        "resource_budgets_mib": policy["resources"],
    }


def summarize(lock_path, policy_path, evidence):
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    if (
        lock.get("protocol") != PROTOCOL
        or lock.get("policy_sha256") != sha256(policy_path)
        or not lock.get("manifest_sha256")
        or not lock.get("audit", {}).get("used_inventory_hashes")
    ):
        raise ValueError("Release reporting requires the frozen system experiment and policy")
    digest = sha256(lock_path)
    required, order = required_gates(lock, policy)
    if evidence.keys() - set(required):
        raise ValueError("Evidence was supplied for a component outside the frozen experiment")
    reports, gates = {}, {}
    for name in required:
        path = evidence.get(name)
        if path is None:
            gates[name] = {"verdict": "insufficient_evidence", "reason": "missing_report"}
            continue
        report = json.loads(path.read_text(encoding="utf-8"))
        decision = report[DECISIONS[name]] if name in DECISIONS else report
        identity = decision if name == "hardware" else report
        if (
            identity.get("acceptance_lock_sha256") != digest
            or name in REPORT_PROTOCOLS
            and report.get("protocol") != REPORT_PROTOCOLS[name]
            or name == "system"
            and (
                report.get("decision_scope") != "software_replay"
                or report.get("timing_policy") != policy
                or report.get("order") != order
                or decision.get("anchor") != "human_reviewed"
            )
            or name in ("hardware", "stability")
            and name not in policy
            or name == "asr"
            and ("asr" not in lock or report.get("policy") != policy.get("asr"))
            or name == "listening"
            and "listening" not in lock
        ):
            raise ValueError(f"{name} report does not belong to the frozen experiment")
        verdict = decision["verdict"]
        if verdict not in PASS | FAIL | {"insufficient_evidence"}:
            raise ValueError(f"Unknown verdict in {name} report: {verdict}")
        if verdict in PASS and not enough_bootstrap_clusters(name, decision):
            verdict = "insufficient_evidence"
        if name == "system" and verdict in PASS:
            comparison = report["comparisons"][0]
            cluster_by = ACCEPTANCE_CLUSTER_BY.get(lock["audit"].get("mode"))
            if (
                policy.get("require_no_new_failures") is not True
                or decision.get("behavior_gate") != "passed"
                or not comparison.get("verified_playback")
                or comparison.get("new_behavior_failures") != []
                or cluster_by is None
                or comparison.get("cluster_by") != cluster_by
            ):
                verdict = "insufficient_evidence"
        reports[name] = report
        gates[name] = {"verdict": verdict, "report": str(path), "sha256": sha256(path)}
    gates["resources"] = resource_gate(reports.get("system"), policy.get("resources", {}))
    verdicts = {item["verdict"] for item in gates.values()}
    if verdicts & FAIL:
        verdict = "regressed"
    elif not verdicts <= PASS:
        verdict = "insufficient_evidence"
    else:
        verdict = gates["system"]["verdict"]
    return {
        "protocol": "voice-agent-release-acceptance-v1",
        "acceptance_lock_sha256": digest,
        "baseline": lock["baseline"],
        "candidate": lock["candidate"],
        "verdict": verdict,
        "gates": gates,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lock", "policy", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("system", "hardware", "stability", "asr", "listening"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--preflight", type=Path, metavar="REVIEWED", help="Check readiness against the frozen reviewed JSONL")
    args = parser.parse_args()
    evidence = {
        key: val for key, val in vars(args).items() if key not in ("lock", "policy", "out", "preflight") and val is not None
    }
    if args.preflight:
        if evidence:
            parser.error("Preflight does not accept experiment reports")
        result = preflight(args.lock, args.policy, args.preflight)
    else:
        result = summarize(args.lock, args.policy, evidence)
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)
