"""Export randomized listening sheets and score paired human ratings."""

import argparse
import csv
import json
import math
import random
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from evaluation.acceptance import listening_lock
from evaluation.asr.build_qwen3_corpus import sha256
from evaluation.tts.benchmark import read_prompts, verified_wav

PROTOCOL = "voice-agent-tts-listening-panel-v1"
DIMENSIONS = ("naturalness", "pronunciation", "phrasing")
LISTENING_RATE = 24000


def prepare_clip(path):
    wave, rate = sf.read(path, dtype="float32")
    if wave.ndim != 1 or not wave.size or not np.isfinite(wave).all():
        raise ValueError(f"Expected nonempty mono synthesis for the listener: {path}")
    if rate != LISTENING_RATE:
        divisor = math.gcd(rate, LISTENING_RATE)
        wave = resample_poly(wave, LISTENING_RATE // divisor, rate // divisor)
    return np.clip(wave, -1, 32767 / 32768)


def export_panel(baseline, candidate, selection, out, listener_count, lock_path=None):
    prompts = read_prompts(selection)
    identities = {row["id"] for row in prompts}
    if not prompts or len(identities) != len(prompts) or listener_count < 3:
        raise ValueError("A panel requires unique prompts and at least three listeners")
    audio = {}
    manifests = {}
    engines = {}
    selection_hash = sha256(selection)
    lock_hash = sha256(lock_path) if lock_path else None
    lock = listening_lock(lock_path) if lock_path else None
    if lock and lock["listening"]["selection_sha256"] != selection_hash:
        raise ValueError("Panel selection differs from the frozen listening holdout")
    for side, folder in (("baseline", baseline), ("candidate", candidate)):
        manifest = folder / "synthesis.json"
        data = json.loads(manifest.read_text(encoding="utf-8"))
        manifests[side] = sha256(manifest)
        engines[side] = data.get("engine")
        if lock and (
            data.get("acceptance_lock_sha256") != lock_hash
            or data.get("acceptance_side") != side
            or data.get("code_sha256") != lock["code_sha256"]
            or data.get("prompts_sha256") != selection_hash
            or engines[side] != lock[side].split(":", 1)[1]
        ):
            raise ValueError(f"Panel synthesis does not match the frozen {side} configuration")
        indexed = {row["id"]: row for row in data["rows"]}
        if lock and (indexed.keys() != identities or len(data["rows"]) != len(identities)):
            raise ValueError(f"Panel synthesis does not cover the frozen {side} selection")
        for prompt in prompts:
            row = indexed[prompt["id"]]
            if row["text"] != prompt["text"]:
                raise ValueError(f"Synthesis text changed: {prompt['id']}")
            audio[side, prompt["id"]] = prepare_clip(verified_wav(folder, row))
    out.mkdir(parents=True, exist_ok=False)
    key = {
        "protocol": PROTOCOL,
        "selection_sha256": selection_hash,
        "synthesis_manifest_hashes": manifests,
        "synthesis_engines": engines,
        "listening_rate_hz": LISTENING_RATE,
        "prompts": {p["id"]: p.get("text_group_id", p["id"]) for p in prompts},
        "prompt_text": {p["id"]: p["text"] for p in prompts},
        "listeners": {},
    }
    if lock_hash is not None:
        key["acceptance_lock_sha256"] = lock_hash
    fields = (
        "listener_id",
        "pair",
        "text",
        "audio_a",
        "audio_b",
        *(f"{dimension}_{variant}" for dimension in DIMENSIONS for variant in "ab"),
        "preference",
    )
    for index in range(1, listener_count + 1):
        listener = f"listener-{index:02}"
        directory = out / "listening" / listener
        directory.mkdir(parents=True)
        decode = key["listeners"][listener] = {}
        rng = random.Random(20261203 + index)
        order = rng.sample(prompts, len(prompts))
        sides = ["a" if number % 2 == 0 else "b" for number in range(len(prompts))]
        rng.shuffle(sides)
        with (directory / "ratings.tsv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fields, delimiter="\t", lineterminator="\n")
            writer.writeheader()
            for number, (prompt, baseline_side) in enumerate(zip(order, sides, strict=True), start=1):
                pair = f"pair-{number:03}"
                audio_a, audio_b = f"{pair}-a.wav", f"{pair}-b.wav"
                source_a, source_b = ("baseline", "candidate") if baseline_side == "a" else ("candidate", "baseline")
                sf.write(directory / audio_a, audio[source_a, prompt["id"]], LISTENING_RATE, subtype="PCM_16")
                sf.write(directory / audio_b, audio[source_b, prompt["id"]], LISTENING_RATE, subtype="PCM_16")
                writer.writerow(
                    dict(listener_id=listener, pair=pair, text=prompt["text"], audio_a=audio_a, audio_b=audio_b)
                )
                decode[pair] = {
                    "prompt": prompt["id"],
                    "baseline": baseline_side,
                    "clip_sha256": {side: sha256(directory / name) for side, name in (("a", audio_a), ("b", audio_b))},
                }
    (out / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def listening_thresholds(policy):
    minimum_listeners = policy.get("minimum_listeners")
    minimum_groups = policy.get("minimum_prompt_groups")
    targets = policy.get("metrics")
    if (
        type(minimum_listeners) is not int
        or minimum_listeners < 3
        or type(minimum_groups) is not int
        or minimum_groups < 2
        or not targets
        or targets.keys() - set(DIMENSIONS)
    ):
        raise ValueError("Invalid listening acceptance cohort or dimensions")
    for dimension, target in targets.items():
        tolerance, gain = target.get("max_regression"), target.get("minimum_gain")
        if (
            type(tolerance) not in (int, float)
            or not 0 <= tolerance <= 4
            or gain is not None and (type(gain) not in (int, float) or not 0 < gain <= 4)
        ):
            raise ValueError(f"Invalid MOS thresholds for {dimension}")
    return minimum_listeners, minimum_groups, targets


def listening_decision(result, policy):
    minimum_listeners, minimum_groups, targets = listening_thresholds(policy)
    sufficient = result["listeners"] >= minimum_listeners and result["prompt_groups"] >= minimum_groups
    decisions = {}
    for dimension, target in targets.items():
        tolerance, gain = target["max_regression"], target.get("minimum_gain")
        low, high = result["scores"][dimension]["ci95"]
        status = "insufficient_evidence"
        if sufficient:
            if high < -tolerance:
                status = "regressed"
            elif gain is not None and low >= gain:
                status = "improved"
            elif gain is None and low >= -tolerance:
                status = "noninferior"
        decisions[dimension] = status
    statuses = set(decisions.values())
    return {
        "verdict": next(
            status for status in ("regressed", "insufficient_evidence", "improved", "noninferior") if status in statuses
        ),
        "metrics": decisions,
    }


def score_panel(key_path, sheets, lock_path=None, policy_path=None):
    if bool(lock_path) != bool(policy_path):
        raise ValueError("Locked listening score requires both the acceptance lock and policy")
    key = json.loads(key_path.read_text(encoding="utf-8"))
    if key.get("protocol") != PROTOCOL or len(sheets) < 3:
        raise ValueError("A valid panel key and at least three completed listener sheets are required")
    lock = listening_lock(lock_path, policy_path) if lock_path else None
    if lock and (
        key.get("acceptance_lock_sha256") != sha256(lock_path)
        or key["selection_sha256"] != lock["listening"]["selection_sha256"]
        or key.get("synthesis_engines") != {side: lock[side].split(":", 1)[1] for side in ("baseline", "candidate")}
        or len(key["prompts"]) != lock["listening"]["prompts"]
        or len(set(key["prompts"].values())) != lock["listening"]["prompt_groups"]
    ):
        raise ValueError("Panel key does not match the frozen listening experiment")
    prompts = list(key["prompts"])
    ratings = []
    seen = set()
    for path in sheets:
        with path.open(encoding="utf-8-sig", newline="") as file:
            rows = list(csv.DictReader(file, delimiter="\t"))
        labels = {row["listener_id"] for row in rows}
        if len(labels) != 1:
            raise ValueError(f"Expected a single listener ID in {path}")
        (listener,) = labels
        if listener in seen or listener not in key["listeners"]:
            raise ValueError(f"Duplicate or unknown listener: {listener}")
        seen.add(listener)
        decode = key["listeners"][listener]
        if len(rows) != len(decode) or {row["pair"] for row in rows} != decode.keys():
            raise ValueError(f"Expected one complete rating per pair in {path}")
        scores = {}
        original = key_path.resolve().parent / "listening" / listener
        for row in rows:
            mapping = decode[row["pair"]]
            if lock:
                if row["text"] != key["prompt_text"][mapping["prompt"]]:
                    raise ValueError(f"Listening text changed in {path}")
                for label in ("a", "b"):
                    name = f"{row['pair']}-{label}.wav"
                    clip = (original / name).resolve()
                    if (
                        row[f"audio_{label}"] != name
                        or not clip.is_relative_to(original.resolve())
                        or not clip.is_file()
                        or sha256(clip) != mapping["clip_sha256"][label]
                    ):
                        raise ValueError(f"Listening audio changed or is missing: {name}")
            old = mapping["baseline"]
            new = "b" if old == "a" else "a"
            pair_ratings = [[int(row[f"{dimension}_{side}"]) for dimension in DIMENSIONS] for side in (old, new)]
            choice = row["preference"].strip().lower()
            if any(not 1 <= rating <= 5 for side in pair_ratings for rating in side) or choice not in ("a", "b", "tie"):
                raise ValueError(f"Ratings must use 1–5 and preference a, b or tie in {path}")
            pair_ratings[0].append(int(choice == old))
            pair_ratings[1].append(int(choice == new))
            scores[mapping["prompt"]] = pair_ratings
        if set(scores) != set(prompts):
            raise ValueError(f"Prompt coverage differs from the key for {listener}")
        ratings.append([scores[prompt] for prompt in prompts])

    array = np.asarray(ratings)
    means = array.mean(axis=(0, 1))
    deltas = array[:, :, 1, :] - array[:, :, 0, :]
    groups = {}
    for index, prompt in enumerate(prompts):
        groups.setdefault(key["prompts"][prompt], []).append(index)
    clusters = list(groups.values())
    rng = np.random.default_rng(20261203)
    draws = []
    for _ in range(4000):
        listeners = rng.integers(len(ratings), size=len(ratings))
        selected = rng.integers(len(clusters), size=len(clusters))
        texts = [index for cluster in selected for index in clusters[cluster]]
        draws.append(deltas[np.ix_(listeners, texts)].mean(axis=(0, 1)))
    ci = np.percentile(draws, [2.5, 97.5], axis=0).T.tolist()
    result = {
        "protocol": PROTOCOL,
        "panel_key_sha256": sha256(key_path),
        "selection_sha256": key["selection_sha256"],
        "synthesis_manifest_hashes": key["synthesis_manifest_hashes"],
        "rating_sheet_sha256": [sha256(path) for path in sheets],
        "listeners": len(ratings),
        "prompts": len(prompts),
        "prompt_groups": len(groups),
        "scores": {
            dimension: {
                "baseline": float(means[0, i]),
                "candidate": float(means[1, i]),
                "delta": float(means[1, i] - means[0, i]),
                "ci95": ci[i],
            }
            for i, dimension in enumerate((*DIMENSIONS, "preference_fraction"))
        },
        "preferences": {
            "baseline": int(array[:, :, 0, -1].sum()),
            "candidate": int(array[:, :, 1, -1].sum()),
            "tie": int((array[:, :, :, -1].sum(axis=2) == 0).sum()),
        },
    }
    if lock:
        result["acceptance_lock_sha256"] = key["acceptance_lock_sha256"]
        policy = json.loads(policy_path.read_text(encoding="utf-8"))["listening"]
        result["listening_decision"] = listening_decision(result, policy)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export")
    for name in ("baseline", "candidate", "selection", "out"):
        export.add_argument(f"--{name}", type=Path, required=True)
    export.add_argument("--listeners", type=int, default=3)
    export.add_argument("--acceptance-lock", type=Path)
    score = commands.add_parser("score")
    score.add_argument("--key", type=Path, required=True)
    score.add_argument("--out", type=Path, required=True)
    score.add_argument("--acceptance-lock", type=Path)
    score.add_argument("--policy", type=Path)
    score.add_argument("sheets", type=Path, nargs="+")
    args = parser.parse_args()
    if args.command == "export":
        export_panel(args.baseline, args.candidate, args.selection, args.out, args.listeners, args.acceptance_lock)
    else:
        result = score_panel(args.key, args.sheets, args.acceptance_lock, args.policy)
        with args.out.open("x", encoding="utf-8") as output:
            json.dump(result, output, ensure_ascii=False, indent=2)
