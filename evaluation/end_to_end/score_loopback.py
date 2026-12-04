"""Measure audible response and stop latency in a calibrated two-channel capture."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import correlate, correlation_lags

from evaluation import MINIMUM_BOOTSTRAP_CLUSTERS
from evaluation.asr.build_qwen3_corpus import read_rows, sha256

PROTOCOL = "calibrated-two-channel-loopback-v1"
PAIRED_PROTOCOL = "paired-calibrated-loopback-v1"
HARDWARE_ACTIONS = {
    "response": {"respond", "wait_then_respond", "interrupt_then_respond"},
    "stop": {"stop", "interrupt_then_respond"},
}


def read_capture(root, row, recordings):
    path = (root / row["audio"]).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Loopback recording must be inside the manifest directory")
    if path not in recordings:
        recordings[path] = (*sf.read(path, dtype="float32", always_2d=True), sha256(path))
    pcm, rate, digest = recordings[path]
    if digest != row["sha256"] or pcm.shape[1] != 2:
        raise ValueError(f"Expected a verified two-channel recording: {path}")
    return pcm, rate


def channel_lag(row, pcm, rate):
    start, end = row["window_start_sample"], row["window_end_sample"]
    channel = row["playback_channel"]
    max_lag = round(row.get("max_offset_ms", 60) * rate / 1000)
    minimum = row.get("min_correlation", 0.8)
    if (
        not 0 <= start < end <= len(pcm)
        or channel not in (0, 1)
        or not 0 < max_lag < end - start
        or not 0 < minimum <= 1
    ):
        raise ValueError(f"Invalid calibration window: {row['id']}")
    playback = pcm[start:end, channel].astype(np.float64)
    user = pcm[start:end, 1 - channel].astype(np.float64)
    playback -= playback.mean()
    user -= user.mean()
    norm = np.linalg.norm(playback) * np.linalg.norm(user)
    if norm <= 1e-12:
        raise ValueError(f"Silent channel in calibration window: {row['id']}")
    lags = correlation_lags(len(playback), len(user))
    allowed = np.abs(lags) <= max_lag
    match = np.abs(correlate(playback, user, method="fft")[allowed]) / norm
    best = int(np.argmax(match))
    lag = int(lags[allowed][best])
    if match[best] < minimum or abs(lag) == max_lag:
        raise ValueError(f"Weak or out-of-range calibration pulse: {row['id']}")
    return {"id": row["id"], "lag_samples": lag, "correlation": float(match[best])}


def calibrate(manifest):
    rows = read_rows(manifest)
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Calibration manifest is empty or has duplicate marker IDs")
    groups = {}
    cache = {}
    windows = {}
    root = manifest.resolve().parent
    for row in rows:
        if not row["device"] or not row["calibration_id"]:
            raise ValueError("Calibration device and identifier are required")
        pcm, rate = read_capture(root, row, cache)
        start, end = row["window_start_sample"], row["window_end_sample"]
        previous = windows.setdefault(row["sha256"], [])
        if any(start < other_end and end > other_start for other_start, other_end in previous):
            raise ValueError(f"Calibration windows overlap: {row['id']}")
        previous.append((start, end))
        identity = (row["device"], row["calibration_id"], row["playback_channel"], rate)
        groups.setdefault(identity, []).append(channel_lag(row, pcm, rate))
    captures = []
    for (device, calibration_id, channel, rate), markers in groups.items():
        times = [marker["lag_samples"] * 1000 / rate for marker in markers]
        offset = float(np.median(times))
        captures.append(
            dict(
                device=device,
                calibration_id=calibration_id,
                playback_channel=channel,
                rate_hz=rate,
                channel_offset_ms=offset,
                offset_uncertainty_ms=max(abs(t - offset) for t in times) + 1000 / rate,
                markers=markers,
            )
        )
    return {"protocol": "two-channel-calibration-v1", "manifest_sha256": sha256(manifest), "calibrations": captures}


def measure(row, pcm, rate):
    """Score an annotated interval of a separate output track on the same clock as the user."""
    start, end, anchor = (row[key] for key in ("window_start_sample", "window_end_sample", "user_anchor_sample"))
    frame_size = max(1, rate // 100)
    channel = row["playback_channel"]
    event = row["event"]
    relative_calibration = row["channel_offset_ms"]
    if (
        not 0 <= start <= anchor < end <= len(pcm)
        or not 0 <= channel < pcm.shape[1]
        or event not in ("response", "stop")
        or not -100 < row["threshold_dbfs"] < 0
        or not np.isfinite(relative_calibration)
    ):
        raise ValueError(f"Invalid loopback annotation for {row['id']}")
    output = pcm[start:end, channel]
    frames = output[: len(output) // frame_size * frame_size].reshape(-1, frame_size)
    active = np.flatnonzero(np.mean(frames**2, axis=1) >= 10 ** (row["threshold_dbfs"] / 10))
    failure = None
    timestamp = None
    if not active.size:
        failure = "no_audible_output"
    elif event == "response":
        timestamp = start + int(active[0]) * frame_size
    else:
        timestamp = start + int(active[-1] + 1) * frame_size
        minimum_quiet = round(row.get("confirm_silence_ms", 200) * rate / 1000)
        if minimum_quiet < frame_size:
            raise ValueError("Stop requires a positive confirmation window")
        playback_anchor = anchor + round(relative_calibration * rate / 1000)
        frame_starts = start + active * frame_size
        if not np.any((frame_starts <= playback_anchor) & (frame_starts + 2 * frame_size >= playback_anchor)):
            failure = "no_overlap_at_anchor"
        elif end - timestamp < minimum_quiet:
            failure = "stop_not_observed"
    latency = (timestamp - anchor) * 1000 / rate - relative_calibration if failure is None else None
    return {"id": row["id"], "event": event, "latency_ms": latency, "failure": failure}


def score(manifest, calibration=None):
    root = manifest.resolve().parent
    rows = read_rows(manifest)
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Loopback manifest is empty or has duplicate IDs")
    results = []
    recordings = {}
    validated = {}
    if calibration is not None:
        reference = json.loads(calibration.read_text(encoding="utf-8"))
        if reference.get("protocol") != "two-channel-calibration-v1":
            raise ValueError("Unsupported device calibration protocol")
        for item in reference["calibrations"]:
            identity = (item["device"], item["calibration_id"], item["playback_channel"], item["rate_hz"])
            if identity in validated:
                raise ValueError("Duplicate device calibration identity")
            validated[identity] = item
    for row in rows:
        if not row["device"] or not row["calibration_id"]:
            raise ValueError("Loopback device and calibration identifier are required")
        pcm, rate = read_capture(root, row, recordings)
        uncertainty = None
        if calibration is not None:
            identity = (row["device"], row["calibration_id"], row["playback_channel"], rate)
            if identity not in validated:
                raise ValueError(f"No matching equipment calibration for {row['id']}")
            item = validated[identity]
            if "channel_offset_ms" in row and not np.isclose(row["channel_offset_ms"], item["channel_offset_ms"]):
                raise ValueError(f"Annotated channel offset conflicts with calibration: {row['id']}")
            row = {**row, "channel_offset_ms": item["channel_offset_ms"]}
            uncertainty = item["offset_uncertainty_ms"]
        results.append(
            dict(
                **measure(row, pcm, rate),
                device=row["device"],
                calibration_id=row["calibration_id"],
                offset_uncertainty_ms=uncertainty,
                input_sha256=row.get("input_sha256"),
                source_sample_id=row.get("source_sample_id"),
                session_id=row.get("session_id"),
                acceptance_lock_sha256=row.get("acceptance_lock_sha256"),
                side=row.get("side"),
                configuration=row.get("configuration"),
                capture_sha256=row["sha256"],
                rate_hz=rate,
                playback_channel=row["playback_channel"],
                threshold_dbfs=row["threshold_dbfs"],
                confirm_silence_ms=row.get("confirm_silence_ms", 200) if row["event"] == "stop" else None,
            )
        )
    by_device = {}
    for device, event in sorted({(row["device"], row["event"]) for row in results}):
        subset = [row for row in results if row["device"] == device and row["event"] == event]
        latencies = [row["latency_ms"] for row in subset if row["latency_ms"] is not None]
        by_device.setdefault(device, {})[event] = dict(
            samples=len(subset),
            failures=len(subset) - len(latencies),
            p50_ms=float(np.median(latencies)) if latencies else None,
            p95_ms=float(np.percentile(latencies, 95)) if latencies else None,
        )
    return {
        "protocol": PROTOCOL,
        "manifest_sha256": sha256(manifest),
        "calibration_sha256": sha256(calibration) if calibration else None,
        "by_device": by_device,
        "rows": results,
    }


def paired_row_failure(row):
    if row["failure"]:
        return row["failure"]
    latency, uncertainty = row["latency_ms"], row["offset_uncertainty_ms"]
    if latency is None or not np.isfinite(latency):
        raise ValueError(f"No finite latency or explicit failure for {row['id']}")
    if latency < -(10 + uncertainty):
        return "early_response" if row["event"] == "response" else "stop_before_anchor"
    return None


def paired_reports(baseline, candidate):
    from evaluation.runner import latency_delta

    for report in (baseline, candidate):
        if report.get("protocol") != PROTOCOL or not report.get("calibration_sha256"):
            raise ValueError("Pairing requires two calibrated physical capture reports")
    first, second = ({row["id"]: row for row in report["rows"]} for report in (baseline, candidate))
    if (
        not first
        or first.keys() != second.keys()
        or len(first) != len(baseline["rows"])
        or len(second) != len(candidate["rows"])
    ):
        raise ValueError("Paired capture reports must have the same unique event IDs")
    if {row.get("capture_sha256") for row in first.values()} & {row.get("capture_sha256") for row in second.values()}:
        raise ValueError("Baseline and candidate must use separate capture recordings")
    fields = (
        "input_sha256",
        "source_sample_id",
        "session_id",
        "event",
        "device",
        "rate_hz",
        "playback_channel",
        "threshold_dbfs",
        "confirm_silence_ms",
    )
    cohorts = defaultdict(list)
    for sample_id, old in first.items():
        new = second[sample_id]
        if (
            any(old.get(key) != new.get(key) for key in fields)
            or not old.get("session_id")
            or not re.fullmatch(r"[0-9a-f]{64}", old.get("input_sha256") or "")
        ):
            raise ValueError(f"Frozen input or capture protocol differs: {sample_id}")
        for row in (old, new):
            uncertainty = row.get("offset_uncertainty_ms")
            if (
                uncertainty is None
                or not np.isfinite(uncertainty)
                or uncertainty < 0
                or not re.fullmatch(r"[0-9a-f]{64}", row.get("capture_sha256") or "")
            ):
                raise ValueError(f"Missing verified capture or calibration uncertainty: {sample_id}")
        cohorts[(old["device"], old["event"])].append((old, new))

    devices = {}
    for (device, event), rows in cohorts.items():
        groups = defaultdict(list)
        failures_old, failures_new = {}, {}
        uncertainty = 0
        for old, new in rows:
            sample_id = old["id"]
            old_failure, new_failure = paired_row_failure(old), paired_row_failure(new)
            if old_failure:
                failures_old[sample_id] = old_failure
            if new_failure:
                failures_new[sample_id] = new_failure
            if not (old_failure or new_failure):
                groups[old["session_id"]].append((max(0, old["latency_ms"]), max(0, new["latency_ms"])))
                uncertainty = max(uncertainty, old["offset_uncertainty_ms"] + new["offset_uncertainty_ms"])
        timing = latency_delta(groups) if groups else None
        if timing:
            for metric in ("p50_ci95", "p95_ci95"):
                if timing[metric] is not None:
                    low, high = timing[metric]
                    timing[metric] = [low - uncertainty, high + uncertainty]
        devices.setdefault(device, {})[event] = {
            "scheduled_pairs": len(rows),
            "latency_delta_ms": timing,
            "calibration_allowance_ms": uncertainty,
            "baseline_failures": failures_old,
            "candidate_failures": failures_new,
            "new_failures": sorted(failures_new.keys() - failures_old.keys()),
            "fixed_failures": sorted(failures_old.keys() - failures_new.keys()),
        }
    return {
        "protocol": PAIRED_PROTOCOL,
        "baseline_manifest_sha256": baseline["manifest_sha256"],
        "candidate_manifest_sha256": candidate["manifest_sha256"],
        "calibration_sha256": {
            "baseline": baseline["calibration_sha256"],
            "candidate": candidate["calibration_sha256"],
        },
        "by_device": devices,
    }


def hardware_eligible(row, event):
    return row.get("speech_end_annotation") == "human_reviewed" and row.get("action") in HARDWARE_ACTIONS.get(event, ())


def hardware_goals(gates, held):
    if not gates or any(not device or not events for device, events in gates.items()):
        raise ValueError("Declare the hardware devices and event thresholds before acceptance")
    for device, events in gates.items():
        for event, goal in events.items():
            minimum = goal.get("minimum_sessions")
            max_failures = goal.get("max_candidate_failures")
            limit = goal.get("max_p95_regression_ms")
            gain = goal.get("minimum_p95_gain_ms")
            expected = goal.get("source_sample_ids")
            if (
                event not in HARDWARE_ACTIONS
                or type(minimum) is not int
                or minimum < 2
                or type(max_failures) is not int
                or max_failures < 0
                or type(limit) not in (int, float)
                or not 0 <= limit < np.inf
                or gain is not None
                and (type(gain) not in (int, float) or not 0 < gain < np.inf)
                or not isinstance(expected, list)
                or not expected
                or any(not isinstance(sample, str) for sample in expected)
                or len(set(expected)) != len(expected)
                or not set(expected).issubset(held)
                or not all(hardware_eligible(held[sample], event) for sample in expected)
                or len({held[sample]["session_id"] for sample in expected}) < minimum
            ):
                raise ValueError(f"Invalid hardware acceptance thresholds: {device}/{event}")
            yield device, event, minimum, max_failures, limit, gain, expected


def acceptance_gate(comparison, reports, locked, reviewed, policy_path):
    from evaluation.acceptance import PROTOCOL as LOCK_PROTOCOL

    lock_hash = sha256(locked)
    lock = json.loads(locked.read_text(encoding="utf-8"))
    if (
        lock.get("protocol") != LOCK_PROTOCOL
        or lock.get("manifest_sha256") != sha256(reviewed)
        or lock.get("policy_sha256") != sha256(policy_path)
        or not lock.get("audit", {}).get("used_inventory_hashes")
        or not lock.get("baseline")
        or not lock.get("candidate")
    ):
        raise ValueError("Hardware acceptance requires matching frozen data and policy")
    rows = read_rows(reviewed)
    held = {row["sample_id"]: row for row in rows if row["split"] == "acceptance"}
    scheduled = defaultdict(list)
    for side, report in zip(("baseline", "candidate"), reports, strict=True):
        for row in report["rows"]:
            ref = held.get(row.get("source_sample_id"))
            if (
                row.get("acceptance_lock_sha256") != lock_hash
                or row.get("side") != side
                or row.get("configuration") != lock[side]
                or not ref
                or not hardware_eligible(ref, row["event"])
                or row["input_sha256"] != ref["sha256"]
                or row["session_id"] != ref["session_id"]
            ):
                raise ValueError(f"Capture is outside the frozen acceptance cohort: {row['id']}")
            if side == "baseline":
                scheduled[row["device"], row["event"]].append(row["source_sample_id"])

    gates = json.loads(policy_path.read_text(encoding="utf-8")).get("hardware", {})
    goals = list(hardware_goals(gates, held))
    if scheduled.keys() - {(goal[0], goal[1]) for goal in goals}:
        raise ValueError("Hardware capture includes an unscheduled device or event")
    results = {}
    for device, event, minimum, max_failures, limit, gain, expected in goals:
        cohort = comparison["by_device"].get(device, {}).get(event, {})
        timing = cohort.get("latency_delta_ms") or {}
        sessions = timing.get("clusters", 0)
        interval = timing.get("p95_ci95") if sessions >= MINIMUM_BOOTSTRAP_CLUSTERS else None
        failures = len(cohort["candidate_failures"]) if cohort else None
        actual = scheduled[device, event]
        if set(actual) - set(expected) or len(set(actual)) != len(actual):
            raise ValueError(f"Hardware capture includes unscheduled or duplicate inputs: {device}/{event}")
        status = "insufficient_evidence"
        if failures is not None and failures > max_failures:
            status = "regressed"
        elif len(actual) == len(expected) and interval is not None and sessions >= minimum:
            if interval[0] > limit:
                status = "regressed"
            elif gain is not None and interval[1] <= -gain:
                status = "improved"
            elif gain is None and interval[1] <= limit:
                status = "noninferior"
        results.setdefault(device, {})[event] = {
            "status": status,
            "paired_sessions": sessions,
            "candidate_failures": failures,
            "p95_delta_ci95_ms": interval,
            "observed_cases": len(actual),
            "scheduled_cases": len(expected),
        }
    statuses = {entry["status"] for events in results.values() for entry in events.values()}
    verdict = next(
        status for status in ("regressed", "insufficient_evidence", "improved", "noninferior") if status in statuses
    )
    return {"acceptance_lock_sha256": lock_hash, "verdict": verdict, "by_device": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--manifest", type=Path, help="Response and stop audio windows")
    task.add_argument("--calibration-manifest", type=Path, help="Same-source pulse windows on the recorder channels")
    task.add_argument(
        "--compare", nargs=2, type=Path, metavar=("BASELINE", "CANDIDATE"), help="Compare two verified capture reports"
    )
    parser.add_argument("--calibration", type=Path, help="Match captures to measured channel offsets")
    parser.add_argument("--acceptance-lock", type=Path, help="Frozen experiment lock for the hardware gate")
    parser.add_argument("--reviewed", type=Path, help="Frozen held-out input manifest for the hardware gate")
    parser.add_argument("--policy", type=Path, help="Frozen policy with per-device hardware thresholds")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.calibration and not args.manifest:
        parser.error("--calibration applies to response and stop scoring")
    gate = (args.acceptance_lock, args.reviewed, args.policy)
    if any(gate) and (not all(gate) or not args.compare):
        parser.error("The hardware gate requires --compare, --acceptance-lock, --reviewed and --policy")
    if args.compare:
        reports = [json.loads(path.read_text(encoding="utf-8")) for path in args.compare]
        result = paired_reports(*reports)
        result["capture_report_sha256"] = {
            side: sha256(path) for side, path in zip(("baseline", "candidate"), args.compare, strict=True)
        }
        if args.acceptance_lock:
            result["hardware_decision"] = acceptance_gate(result, reports, *gate)
    else:
        result = score(args.manifest, args.calibration) if args.manifest else calibrate(args.calibration_manifest)
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)
