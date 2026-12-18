"""Frozen E12 synthetic diagnostic split. Run from the repository root."""

from evaluation.asr.build_qwen3_corpus import DEFAULT_CORPUS, TECHNICAL_CORPUS, read_rows, sha256, verify

FIT_SHA256 = "548d2adcfa4df276151024d8ebb605a78b08cdf179962adec6af9cafe5e97c1e"
PROBE_SHA256 = "3243946b620acc4d807a5193600ea5042c5368c56c35bf0850c44d63b6a96266"


def _source(directory, expected, *, technical=False):
    manifest = directory / "manifest.jsonl"
    if sha256(manifest) != expected:
        raise ValueError(f"E12 manifest changed: {manifest}")
    entries = read_rows(manifest)
    verify(directory, entries, technical=technical)
    return entries


def validate(samples: list[dict]) -> None:
    """Check the exact row layout used for fitting and paired retrieval."""
    if len(samples) != 148:
        raise ValueError("Expected 100 fit samples and two sets of 24 probes")
    fit, ryan, uncle = samples[:100], samples[100:124], samples[124:]
    for block, speaker, split, prefix in (
        (fit, "Vivian", "fit", ""),
        (ryan, "Ryan", "probe", "tech-"),
        (uncle, "Uncle_Fu", "probe", "tech-"),
    ):
        for index, sample in enumerate(block, 1):
            group = f"{prefix}{index:03}"
            if (sample["group_id"], sample["sample_id"], sample["speaker"], sample["split"]) != (
                group,
                f"{group}-{speaker}",
                speaker,
                split,
            ):
                raise ValueError(f"Unexpected E12 sample or order at {group}-{speaker}")
    for left, right in zip(ryan, uncle, strict=True):
        if (left["text"], left["keyword"]) != (right["text"], right["keyword"]):
            raise ValueError(f"Probe targets differ at {left['group_id']}")
    if len({s["text"].strip().casefold() for s in fit + ryan}) != 124:
        raise ValueError("Duplicate text within or across E12 splits")
    for field in ("wav", "sha256"):
        if len({s[field] for s in samples}) != len(samples):
            raise ValueError(f"Duplicate E12 audio {field}")


def rows() -> list[dict]:
    fit = _source(DEFAULT_CORPUS, FIT_SHA256)
    probe = _source(TECHNICAL_CORPUS, PROBE_SHA256, technical=True)
    samples = [
        {
            "sample_id": row["id"],
            "group_id": row["id"].rsplit("-", 1)[0],
            "split": split,
            "speaker": speaker,
            "text": row["text"],
            "keyword": row.get("keyword", ""),
            "wav": (directory / row["wav"]).as_posix(),
            "sha256": row["sha256"],
        }
        for directory, entries, speaker, split in (
            (DEFAULT_CORPUS, fit, "Vivian", "fit"),
            (TECHNICAL_CORPUS, probe, "Ryan", "probe"),
            (TECHNICAL_CORPUS, probe, "Uncle_Fu", "probe"),
        )
        for row in entries
        if row["speaker"] == speaker
    ]
    validate(samples)
    return samples
