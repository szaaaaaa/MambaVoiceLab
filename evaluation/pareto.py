"""Screen system candidates using declared guardrails and paired confidence intervals."""

import argparse
import json
import math
from itertools import combinations
from pathlib import Path

from evaluation.end_to_end import REPLAY_PROTOCOL, TIMING_METRICS
from evaluation.runner import (
    binary_outcomes,
    compare_system,
    hard_failures,
    memory_peaks,
    new_behavior_failures,
    write_report,
)


def dominates(intervals, axes, direction):
    if any(interval is None for interval in intervals.values()):
        return False
    upper = {name: interval[1] if direction == 1 else -interval[0] for name, interval in intervals.items()}
    return all(upper[name] <= goal["max_worse"] for name, goal in axes.items()) and any(
        upper[name] <= -goal["minimum_gain"] for name, goal in axes.items()
    )


def rank(reports, policy):
    axes = policy["objectives"]
    anchor = policy["anchor"]
    outcomes = binary_outcomes()
    if len(reports) < 2 or not axes:
        raise ValueError("Pareto screening needs at least two configurations and one objective")
    for name, goal in axes.items():
        metric, _, percentile = name.partition(".")
        if (metric == "behavior" and percentile not in outcomes) or (
            metric != "behavior" and (metric not in TIMING_METRICS or percentile not in ("p50", "p95"))
        ):
            raise ValueError(f"Unknown Pareto objective: {name}")
        if (
            not isinstance(goal["minimum_clusters"], int)
            or goal["minimum_clusters"] < 2
            or not math.isfinite(goal["max_worse"])
            or goal["max_worse"] < 0
            or not math.isfinite(goal["minimum_gain"])
            or goal["minimum_gain"] <= 0
        ):
            raise ValueError(f"Invalid Pareto objective: {name}")

    eligible = {}
    excluded = {}
    reference = next(iter(reports.values()))
    identity = ("protocol", "corpus_sha256", "split", "cluster_by")
    promotes = policy.get("require_no_new_failures") is True and reference.get("protocol") == REPLAY_PROTOCOL
    cases = [(row["id"], row["action"], row["anchor"]) for row in reference["samples"]]
    budgets = {
        name: policy[f"max_{name}"]
        for name in ("torch_reserved_mib", "wddm_dedicated_mib", "wddm_shared_mib")
        if policy.get(f"max_{name}") is not None
    }
    if any(
        not isinstance(budget, (int, float)) or not math.isfinite(budget) or budget <= 0 for budget in budgets.values()
    ):
        raise ValueError("Memory budgets must be positive and finite")
    for name, report in reports.items():
        if any(report.get(key) != reference.get(key) for key in identity) or report.get(
            "language", "zh"
        ) != reference.get("language", "zh"):
            raise ValueError("Pareto reports must share protocol, corpus, split and language")
        if [(row["id"], row["action"], row["anchor"]) for row in report["samples"]] != cases:
            raise ValueError("Pareto reports must share ordered cases and anchors")
        failures = hard_failures(report)
        if promotes:
            regressions = new_behavior_failures(zip(reference["samples"], report["samples"], strict=True))
            if regressions:
                failures["new_behavior_failures"] = regressions
        peaks = memory_peaks(report)
        for metric, budget in budgets.items():
            peak = peaks[metric]
            if peak is None or not math.isfinite(peak) or peak > budget:
                failures[metric] = {"peak": peak, "budget": budget}
        if failures:
            excluded[name] = failures
        else:
            eligible[name] = report

    cohorts = {}
    for name in axes:
        metric, _, item = name.partition(".")
        available = []
        for report in eligible.values():
            available.append(
                {
                    row["id"]
                    for row in report["samples"]
                    if row["anchor"] == anchor
                    and (outcomes[item](row) is not None if metric == "behavior" else row.get(metric) is not None)
                }
            )
        cohorts[name] = frozenset(set.intersection(*available)) if available else frozenset()

    dominated = {}
    comparisons = []
    for left, right in combinations(eligible, 2):
        paired_by_cohort = {}
        intervals = {}
        for name, goal in axes.items():
            cohort = cohorts[name]
            if cohort not in paired_by_cohort:
                filtered = [
                    {**eligible[label], "samples": [row for row in eligible[label]["samples"] if row["id"] in cohort]}
                    for label in (left, right)
                ]
                paired_by_cohort[cohort] = compare_system(*filtered)
            paired = paired_by_cohort[cohort]
            metric, _, item = name.partition(".")
            if metric == "behavior":
                evidence = paired["binary_deltas"].get(item, {})
                interval = evidence.get("ci95")
                if interval is not None:
                    interval = [100 * bound for bound in interval]
            else:
                evidence = paired["latency_delta_ms"].get(metric, {}).get(anchor, {})
                interval = evidence.get(f"{item}_ci95")
            intervals[name] = interval if evidence.get("clusters", 0) >= goal["minimum_clusters"] else None

        left_to_right = zip(eligible[left]["samples"], eligible[right]["samples"], strict=True)
        right_to_left = zip(eligible[right]["samples"], eligible[left]["samples"], strict=True)
        if promotes and dominates(intervals, axes, 1) and not new_behavior_failures(left_to_right):
            dominated.setdefault(left, []).append(right)
        if promotes and dominates(intervals, axes, -1) and not new_behavior_failures(right_to_left):
            dominated.setdefault(right, []).append(left)
        comparisons.append({"baseline": left, "candidate": right, "candidate_minus_baseline_ci95": intervals})

    # With tolerances, dominance can cycle. Only a configuration with no incoming edge removes another.
    certain = {name: [other for other in stronger if other not in dominated] for name, stronger in dominated.items()}
    certain = {name: stronger for name, stronger in certain.items() if stronger}
    return {
        "promotion_enabled": promotes,
        "policy": policy,
        "frontier": [name for name in eligible if name not in certain],
        "excluded": excluded,
        "dominated_by": certain,
        "comparisons": comparisons,
        "common_cases_by_objective": {name: len(cohort) for name, cohort in cohorts.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, action="append", required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    reports = {}
    for path in args.report:
        report = json.loads(path.read_text(encoding="utf-8"))
        label = f"{report['asr']}:{report['tts']}"
        if label in reports:
            parser.error(f"Duplicate configuration: {label}")
        reports[label] = report
    if args.out.exists():
        parser.error("Specify a new output file")
    write_report(args.out, rank(reports, json.loads(args.policy.read_text(encoding="utf-8"))))
