"""Score independent hardware playback soak runs against a frozen acceptance policy."""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from evaluation.acceptance import PROTOCOL
from evaluation.asr.build_qwen3_corpus import read_rows, sha256


def stability_thresholds(policy):
    required, seconds, active, max_underflows = (
        policy.get(key) for key in ("minimum_runs", "minimum_seconds", "minimum_active_callbacks", "max_underflows")
    )
    if (
        type(required) is not int
        or required < 3
        or type(seconds) is not int
        or seconds < 1800
        or type(active) is not int
        or active < 1
        or type(max_underflows) is not int
        or max_underflows < 0
        or not isinstance(policy.get("input_device_name"), str)
        or not policy["input_device_name"].strip()
    ):
        raise ValueError("Stability requires a frozen hardware policy for at least three 30-minute runs")
    return required, seconds, active, max_underflows


def score(manifest, lock_path, policy_path):
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    policy = json.loads(policy_path.read_text(encoding="utf-8"))["stability"]
    if (
        lock.get("protocol") != PROTOCOL
        or lock.get("policy_sha256") != sha256(policy_path)
        or not lock.get("audit", {}).get("used_inventory_hashes")
    ):
        raise ValueError("Stability requires a matching frozen experiment")
    required, seconds, active, max_underflows = stability_thresholds(policy)
    lock_hash = sha256(lock_path)
    root = manifest.resolve().parent
    runs, seen_ids, seen_daemons, seen_audio = [], set(), set(), set()
    for row in read_rows(manifest):
        identity = row["id"]
        metadata = (root / row["capture"]).resolve()
        if not metadata.is_relative_to(root) or sha256(metadata) != row["capture_sha256"]:
            raise ValueError(f"Capture metadata changed: {identity}")
        capture = json.loads(metadata.read_text(encoding="utf-8"))
        audio = (metadata.parent / capture["audio"]).resolve()
        if (
            identity in seen_ids
            or row["acceptance_lock_sha256"] != lock_hash
            or capture["protocol"] != "voice-agent-two-channel-capture-v1"
            or capture["device_name"] != policy["input_device_name"]
            or not audio.is_relative_to(metadata.parent)
            or sha256(audio) != capture["sha256"]
            or capture["sha256"] in seen_audio
        ):
            raise ValueError(f"Capture is outside the frozen device and run set: {identity}")
        info = sf.info(audio)
        if (info.channels, info.subtype, info.samplerate, info.frames) != (
            2,
            "PCM_16",
            capture["rate_hz"],
            capture["frames"],
        ):
            raise ValueError(f"Capture format conflicts with its metadata: {identity}")
        start, end = row["before_health"], row["after_health"]
        model_pair = tuple(lock["candidate"].split(":"))
        model_identity = []
        for health in (start, end):
            models = [health["models"][kind] for kind in ("asr", "tts")]
            if tuple(model["engine"] for model in models) != model_pair or any(
                model["backend"].startswith(("unloaded", "offline", "fast-harmonic")) for model in models
            ):
                raise ValueError(f"Runtime model changed or fell back: {identity}")
            model_identity.append([(row["backend"], row.get("model_id"), row.get("checkpoint")) for row in models])
        if model_identity[0] != model_identity[1]:
            raise ValueError(f"Runtime model identity changed: {identity}")
        before, after = start["audio_output"], end["audio_output"]
        run_id = before["run_id"]
        if not run_id or run_id != after["run_id"] or run_id in seen_daemons or before["headless"] or after["headless"]:
            raise ValueError(f"Expected a new hardware daemon that stayed active: {identity}")
        deltas = {key: after[key] - before[key] for key in ("callbacks", "active_callbacks", "underflows")}
        if min(deltas.values()) < 0 or max(deltas["active_callbacks"], deltas["underflows"]) > deltas["callbacks"]:
            raise ValueError(f"Invalid hardware counter change: {identity}")
        duration = info.frames / info.samplerate
        signal = np.zeros(2, dtype=bool)
        for block in sf.blocks(audio, blocksize=65536, dtype="int16", always_2d=True):
            signal |= block.any(axis=0)
            if signal.all():
                break
        status = (
            "passed"
            if duration >= seconds and deltas["active_callbacks"] >= active and signal.all()
            else "insufficient_evidence"
        )
        if deltas["underflows"] > max_underflows:
            status = "failed"
        runs.append(
            {"id": identity, "seconds": duration, "capture_sha256": capture["sha256"], **deltas, "status": status}
        )
        seen_ids.add(identity)
        seen_daemons.add(run_id)
        seen_audio.add(capture["sha256"])
    verdict = (
        "failed"
        if any(row["status"] == "failed" for row in runs)
        else ("passed" if sum(row["status"] == "passed" for row in runs) >= required else "insufficient_evidence")
    )
    return {
        "protocol": "voice-agent-hardware-stability-v1",
        "acceptance_lock_sha256": lock_hash,
        "manifest_sha256": sha256(manifest),
        "verdict": verdict,
        "runs": runs,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "acceptance-lock", "policy", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    result = score(args.manifest, args.acceptance_lock, args.policy)
    with args.out.open("x", encoding="utf-8") as report_file:
        json.dump(result, report_file, ensure_ascii=False, indent=2)
