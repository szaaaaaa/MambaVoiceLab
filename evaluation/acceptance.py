"""Audit held-out data and freeze a system, ASR or TTS acceptance experiment."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import soundfile as sf

from evaluation.asr.build_qwen3_corpus import read_rows, sha256
from evaluation.asr.mixed_metrics import LATIN_WORD, mixed_tokens
from inference.model_hub import REPO_ROOT

PROTOCOL = "voice-agent-acceptance-lock-v1"
CODE_PATHS = (
    "inference",
    "evaluation",
    "packages",
    "apps",
    "configs",
    "models/registry.json",
    "pyproject.toml",
    "package.json",
    "pnpm-lock.yaml",
    "uv.lock",
)


def code_sha256():
    paths = (
        subprocess.check_output(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", *CODE_PATHS],
            cwd=REPO_ROOT,
        )
        .decode("utf-8")
        .split("\0")
    )
    digest = hashlib.sha256()
    for name in sorted(set(paths) - {""}):
        path = REPO_ROOT / name
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(sha256(path).encode("ascii") if path.is_file() else b"missing")
    return digest.hexdigest()


def keys(row, cross_speaker):
    for text in (row.get("reference", row.get("text", "")), row.get("context_reference", "")):
        normalized = tuple(mixed_tokens(text))
        if normalized:
            yield "text", normalized
    for key in ("sample_id", "session_id", "text_group_id"):
        value = row.get(key, row.get("id") if key == "sample_id" else None)
        if value:
            yield key, value
    if cross_speaker and row.get("speaker_id"):
        yield "speaker_id", row["speaker_id"]
    for key in (
        "sha256",
        "context_sha256",
        "context_source_sha256",
        "background_sha256",
        "parent_audio_id",
        "source_recording_id",
    ):
        if row.get(key):
            yield ("audio_hash" if key.endswith("sha256") else "audio_group"), row[key]
    if row.get("source_sha256") and row.get("source_recording_id") and not row.get("source_path"):
        yield "audio_hash", row["source_sha256"]
    source_id = row.get("source_id") or row.get("source_path")
    source = row.get("source") or row.get("source_set")
    if source_id and source:
        yield "source_item", (source, source_id)


def verify_reviewed_audio(root, row):
    for audio_key, digest_key in (("audio", "sha256"), ("context_audio", "context_sha256")):
        if audio_key == "context_audio" and audio_key not in row:
            continue
        audio = (root / row[audio_key]).resolve()
        if not audio.is_relative_to(root) or sha256(audio) != row[digest_key]:
            raise ValueError(f"Acceptance audio changed or escapes its manifest directory: {row['sample_id']}")


def audit(reviewed, used, mode):
    if mode not in ("cross-speaker", "personal-session") or not used:
        raise ValueError("An acceptance mode and at least one used inventory are required")
    cross_speaker = mode == "cross-speaker"
    inventories = [read_rows(path) for path in used]
    if not any(inventories):
        raise ValueError("Used-data inventories are empty")
    rows = read_rows(reviewed)
    acceptance = [row for row in rows if row["split"] == "acceptance"]
    if not acceptance or len({row["sample_id"] for row in acceptance}) != len(acceptance):
        raise ValueError("Acceptance data is empty or has duplicate sample IDs")
    indexed = {
        key
        for inventory in [*inventories, [row for row in rows if row["split"] != "acceptance"]]
        for row in inventory
        for key in keys(row, cross_speaker)
    }
    root = reviewed.resolve().parent
    for row in acceptance:
        sample_id = row["sample_id"]
        if (
            row["speech_end_annotation"] != "human_reviewed"
            or not row.get("session_id")
            or not row.get("text_group_id")
            or row["action"] != "ignore"
            and not row.get("speaker_id")
        ):
            raise ValueError(f"Missing human review, session, task group, or speaker: {sample_id}")
        overlaps = sorted({kind for kind, value in keys(row, cross_speaker) if (kind, value) in indexed})
        if overlaps:
            raise ValueError(f"Acceptance overlap for {sample_id}: {', '.join(overlaps)}")
        verify_reviewed_audio(root, row)
    return {
        "mode": mode,
        "acceptance_cases": len(acceptance),
        "sessions": len({row["session_id"] for row in acceptance}),
        "used_inventory_hashes": [sha256(path) for path in used],
        "used_cases": sum(map(len, inventories)),
        "used_rows_with_speaker_id": sum(bool(row.get("speaker_id")) for inventory in inventories for row in inventory),
    }


def audit_tts(selection, used):
    from evaluation.tts.benchmark import read_prompts

    selected = read_prompts(selection)
    used_rows = [row for path in used for row in read_prompts(path)]
    if not used_rows or not selected or len({row["id"] for row in selected}) != len(selected):
        raise ValueError("Listening acceptance requires a nonempty used inventory and unique held-out IDs")
    seen = {key for row in used_rows for key in keys(row, False)}
    texts = set()
    for row in selected:
        normalized = tuple(mixed_tokens(row["text"]))
        if not normalized or normalized in texts or any(key in seen for key in keys(row, False)):
            raise ValueError(f"Listening holdout repeats or overlaps used prompts: {row['id']}")
        texts.add(normalized)
    return {
        "selection_sha256": sha256(selection),
        "used_inventory_hashes": [sha256(path) for path in used],
        "prompts": len(selected),
        "prompt_groups": len({row.get("text_group_id", row["id"]) for row in selected}),
    }


def tts_lock(path, policy=None, *, scope=None):
    lock = json.loads(path.read_text(encoding="utf-8"))
    cohort = lock.get(scope or ("tts" if "tts" in lock else "listening"), {})
    if (
        lock.get("protocol") != PROTOCOL
        or not cohort.get("used_inventory_hashes")
        or not cohort.get("selection_sha256")
        or any(":" not in lock.get(side, "") for side in ("baseline", "candidate"))
        or policy is not None
        and sha256(policy) != lock.get("policy_sha256")
    ):
        raise ValueError("TTS acceptance requires the frozen holdout audit and policy")
    return lock


def listening_lock(path, policy=None):
    return tts_lock(path, policy, scope="listening")


def lock_identity(reviewed, policy, baseline, candidate):
    return {
        "protocol": PROTOCOL,
        "code_sha256": code_sha256(),
        **({"manifest_sha256": sha256(reviewed)} if reviewed else {}),
        "policy_sha256": sha256(policy),
        "baseline": baseline,
        "candidate": candidate,
    }


def verify_lock(path, reviewed, policy, baseline, candidate):
    frozen = json.loads(path.read_text(encoding="utf-8"))
    for key, value in lock_identity(reviewed, policy, baseline, candidate).items():
        if frozen.get(key) != value:
            raise ValueError(f"Acceptance lock mismatch: {key}")
    if not frozen.get("audit", {}).get("used_inventory_hashes"):
        raise ValueError("Acceptance lock lacks used-data audit evidence")
    return sha256(path)


def asr_holdout(manifest, report_path):
    from evaluation.asr.build_ascend_corpus import REVISION, SPLITS

    report = json.loads(report_path.read_text(encoding="utf-8"))
    corpus = sha256(manifest)
    known_inputs = report.get("compared", [])
    if (
        corpus != SPLITS["test"][1]
        or report.get("protocol") != "voice-agent-ascend-held-out-audit-v1"
        or report.get("verdict") != "no_overlap_in_registered_manifests"
        or report.get("manifest_sha256") != corpus
        or report.get("source_revision") != REVISION
        or report.get("samples") != SPLITS["test"][2]
        or any(item.get("overlap") != {} for item in known_inputs)
        or SPLITS["validation"][1] not in {item.get("sha256") for item in known_inputs}
    ):
        raise ValueError("ASR acceptance needs the frozen ASCEND test manifest and its matching audit")
    return {"manifest_sha256": corpus, "audit_sha256": sha256(report_path), "samples": report["samples"]}


def reviewed_asr_rows(manifest):
    root = manifest.resolve().parent
    selected = []
    for row in read_rows(manifest):
        if row["split"] != "acceptance" or row["action"] == "ignore":
            continue
        tokens = mixed_tokens(row["reference"])
        has_latin = any(LATIN_WORD.fullmatch(word) for word in tokens)
        has_han = any("\u3400" <= word <= "\u9fff" for word in tokens)
        if not (has_latin and has_han):
            continue
        if row["speech_end_annotation"] != "human_reviewed" or not row.get("speaker_id") or not row.get("session_id"):
            raise ValueError(f"Reviewed ASR sample lacks speaker, session, or human review: {row['sample_id']}")
        verify_reviewed_audio(root, row)
        info = sf.info(root / row["audio"])
        if (info.samplerate, info.channels, info.subtype) != (16000, 1, "PCM_16") or not info.frames:
            raise ValueError(f"Invalid reviewed PCM: {row['sample_id']}")
        selected.append(
            dict(
                id=row["sample_id"],
                wav=row["audio"],
                samples=info.frames,
                sha256=row["sha256"],
                source="reviewed",
                speaker_id=row["speaker_id"],
                session_id=row["session_id"],
                category="mixed",
                text=row["reference"],
            )
        )
    if not selected:
        raise ValueError("Reviewed ASR acceptance needs mixed Chinese-English utterances")
    if len({(row["session_id"], row["speaker_id"]) for row in selected}) != len({row["session_id"] for row in selected}):
        raise ValueError("Reviewed ASR acceptance needs sessions with one speaker each")
    return selected


def verify_asr_lock(path, manifest, policy, baseline, candidate):
    from evaluation.asr.build_ascend_corpus import SPLITS

    frozen = json.loads(path.read_text(encoding="utf-8"))
    expected = lock_identity(None, policy, baseline, candidate)
    selection = frozen.get("asr", {})
    corpus = sha256(manifest)
    if selection.get("source") == "reviewed":
        audit = frozen.get("audit", {})
        audited = (
            frozen.get("manifest_sha256") == corpus
            and audit.get("mode") == "cross-speaker"
            and audit.get("used_inventory_hashes")
        )
    else:
        audited = corpus == SPLITS["test"][1] and selection.get("audit_sha256")
    if (
        any(frozen.get(key) != value for key, value in expected.items())
        or selection.get("manifest_sha256") != corpus
        or not audited
    ):
        raise ValueError("ASR acceptance lock mismatch")
    return sha256(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reviewed", type=Path)
    parser.add_argument("--used", action="append", type=Path)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--asr-held-out", type=Path, help="Frozen ASCEND test manifest JSONL")
    parser.add_argument("--asr-audit", type=Path, help="ASCEND holdout overlap audit JSON")
    parser.add_argument("--tts-held-out", type=Path, help="Frozen listening selection TSV")
    parser.add_argument(
        "--tts-used", type=Path, action="append", help="Previously used TTS prompt TSV, repeat as needed"
    )
    parser.add_argument("--baseline", required=True, help="Explicit ASR:TTS configuration")
    parser.add_argument("--candidate", required=True, help="Explicit ASR:TTS configuration")
    parser.add_argument("--mode", choices=("cross-speaker", "personal-session"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if any(":" not in item for item in (args.baseline, args.candidate)):
        parser.error("Use explicit ASR:TTS configurations")
    system = (args.reviewed, args.used, args.mode)
    if any(system) and not all(system):
        parser.error("A system gate needs --reviewed, --used and --mode")
    result = lock_identity(args.reviewed, args.policy, args.baseline, args.candidate)
    if all(system):
        result["audit"] = audit(args.reviewed, args.used, args.mode)
    policy = json.loads(args.policy.read_text(encoding="utf-8"))
    if args.asr_held_out or args.asr_audit:
        if not (args.asr_held_out and args.asr_audit and policy.get("asr")):
            parser.error("An ASR gate needs --asr-held-out, --asr-audit and an ASR policy")
        result["asr"] = asr_holdout(args.asr_held_out, args.asr_audit)
    elif "asr" in policy:
        if not policy["asr"] or not all(system) or args.mode != "cross-speaker":
            parser.error("An ASR gate needs an ASR policy and an audited ASCEND or reviewed cross-speaker holdout")
        selected = reviewed_asr_rows(args.reviewed)
        result["asr"] = {
            "source": "reviewed",
            "manifest_sha256": result["manifest_sha256"],
            "samples": len(selected),
        }
    tts_scopes = {"tts", "listening"} & policy.keys()
    if any((args.tts_held_out, args.tts_used, tts_scopes)):
        if not (args.tts_held_out and args.tts_used and len(tts_scopes) == 1):
            parser.error("A TTS gate needs --tts-held-out, --tts-used and one tts or listening policy")
        (scope,) = tts_scopes
        result[scope] = audit_tts(args.tts_held_out, args.tts_used)
        if result[scope]["prompt_groups"] < policy[scope]["minimum_prompt_groups"]:
            raise ValueError("The frozen TTS selection cannot reach its minimum prompt groups")
    if not {"audit", "listening", "tts", "asr"} & result.keys():
        parser.error("Provide a system, ASR or TTS gate to freeze")
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
