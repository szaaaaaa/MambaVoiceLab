"""Add fixed samples from public ASR test splits to the frozen Qwen3 corpus."""

import argparse
import json
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from io import BytesIO
from pathlib import Path

import numpy as np
import soundfile as sf
from filelock import FileLock
from scipy.signal import resample_poly

from evaluation.asr.build_ascend_corpus import verify_ascend
from evaluation.asr.build_qwen3_corpus import DEFAULT_CORPUS, read_rows, sha256, verify, verify_wav

COMBINED_CORPUS = Path("data/eval_sets/asr/qwen3-asr-public-v2")
VIEWER = "https://datasets-server.huggingface.co"
HUB = "https://huggingface.co/datasets"


@dataclass(frozen=True)
class Dataset:
    repo: str
    revision: str
    config: str
    start: int
    stop: int
    per_window: int
    language: str = "Chinese"


DATASETS = {
    "aishell1": Dataset("shenyunhang/AISHELL-1", "2724409d538167445e43ebf846990319f12a1cbf", "default", 57, 7100, 5),
    "wenetspeech": Dataset(
        "zxsddcs/wenetspeech_S", "996d25b89a5220d4b19c6bfa87ae74c4fe504fea", "default", 9000, 32500, 5
    ),
    "librispeech": Dataset(
        "openslr/librispeech_asr", "71cacbfb7e2354c4226d01e70d77d5fca3d04ba1", "clean", 53, 2560, 3, "English"
    ),
}
QUOTAS = {name: 10 * dataset.per_window for name, dataset in DATASETS.items()}


def verify_benchmark_corpus(directory, rows):
    if rows and rows[0].get("source") == "ascend":
        verify_ascend(directory, rows)
        return
    if rows and rows[0]["id"].startswith("tech-"):
        verify(directory, rows, technical=True)
        return
    synthetic = [row for row in rows if "source" not in row]
    verify(directory, synthetic)
    public = [row for row in rows if "source" in row]
    if not public:
        return
    if Counter(row["source"] for row in public) != QUOTAS or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Unexpected public corpus counts or duplicate sample IDs")
    for row in public:
        name = row["source"]
        dataset = DATASETS[name]
        if (
            row["source_revision"] != dataset.revision
            or row["language"] != dataset.language
            or row["id"] != f"{name}-{row['source_id']}"
            or not any(c.isalnum() for c in row["text"])
        ):
            raise ValueError(f"Invalid public sample metadata: {row['id']}")
        verify_wav(directory, row)


def get(url, **kwargs):
    import requests

    with requests.Session() as session:
        session.mount(
            "https://",
            requests.adapters.HTTPAdapter(
                max_retries=requests.adapters.Retry(
                    total=3, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504)
                )
            ),
        )
        response = session.get(url, timeout=(10, 35), **kwargs)
    response.raise_for_status()
    return response


def sample_window(dataset, offset):
    result = get(
        f"{VIEWER}/rows",
        params={
            "dataset": dataset.repo,
            "config": dataset.config,
            "split": "test",
            "offset": offset,
            "length": dataset.per_window,
        },
    ).json()["rows"]
    if [item["row_idx"] for item in result] != list(range(offset, offset + dataset.per_window)):
        raise ValueError(f"Incomplete test window for {dataset.repo} at {offset}")
    return result


def write_sample(directory, name, dataset, entry, transcripts):
    index, row = entry["row_idx"], entry["row"]
    url = row["audio"][0]["src"]
    resolve = f"{HUB}/{dataset.repo}/resolve/{dataset.revision}/"
    cached = f"{VIEWER}/cached-assets/{dataset.repo}/--/{dataset.revision}/--/{dataset.config}/test/{index}/"
    if not url.startswith((resolve, cached)):
        raise ValueError(f"Unexpected audio source for {dataset.repo} row {index}")
    if name == "aishell1":
        source_id = Path(url.split("?")[0]).stem
        reference = transcripts[source_id]
        split = "test"
    elif name == "wenetspeech":
        source_id = Path(row["audio_path"]).stem
        if row["split"] != "test-net" or not source_id.startswith("TEST_NET_"):
            raise ValueError(f"Expected a WenetSpeech TEST_NET clip, got {source_id}")
        reference = row["text"]
        split = "TEST_NET"
    else:
        source_id, reference = row["id"], row["text"]
        split = "test-clean"
    if not source_id.replace("_", "").replace("-", "").isalnum():
        raise ValueError(f"Invalid source utterance ID: {source_id}")
    audio, rate = sf.read(BytesIO(get(url).content), dtype="float32", always_2d=True)
    pcm = audio.mean(axis=1)
    if rate != 16000:
        factor = int(np.gcd(rate, 16000))
        pcm = resample_poly(pcm, 16000 // factor, rate // factor)
    if not pcm.size or not np.isfinite(pcm).all() or np.max(np.abs(pcm)) < 0.001:
        raise ValueError(f"Empty or invalid speech: {source_id}")
    sample_id = f"{name}-{source_id}"
    path = directory / f"{sample_id}.wav"
    sf.write(path, pcm, 16000, subtype="PCM_16")
    return dict(
        id=sample_id,
        wav=path.name,
        text=reference.strip(),
        category="en" if dataset.language == "English" else "zh",
        language=dataset.language,
        samples=len(pcm),
        sha256=sha256(path),
        source=name,
        source_id=source_id,
        source_repo=dataset.repo,
        source_revision=dataset.revision,
        source_split=split,
        source_row=index,
    )


def build(synthetic, directory):
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / "manifest.jsonl"
    with FileLock(str(directory / ".build.lock"), timeout=0):
        if manifest.exists():
            rows = read_rows(manifest)
            if not any("source" in row for row in rows):
                raise ValueError("Use a separate output directory for the combined corpus")
            verify_benchmark_corpus(directory, rows)
            return
        rows = read_rows(synthetic / "manifest.jsonl")
        verify(synthetic, rows)
        for row in rows:
            shutil.copyfile(synthetic / row["wav"], directory / row["wav"])
        with ThreadPoolExecutor(max_workers=6) as pool:
            for name, dataset in DATASETS.items():
                offsets = [int(offset) for offset in np.linspace(dataset.start, dataset.stop, 10)]
                windows = pool.map(partial(sample_window, dataset), offsets)
                entries = [entry for window in windows for entry in window]
                transcripts = {}
                if name == "aishell1":
                    transcript_url = f"{HUB}/{dataset.repo}/resolve/{dataset.revision}/data_aishell/transcript/aishell_transcript_v0.8.txt"
                    transcripts = dict(
                        line.split(maxsplit=1)
                        for line in get(transcript_url).content.decode("utf-8-sig").splitlines()
                        if line.strip()
                    )
                rows.extend(pool.map(partial(write_sample, directory, name, dataset, transcripts=transcripts), entries))
                print(f"{name}: {len(entries)} clips", flush=True)
        verify_benchmark_corpus(directory, rows)
        tmp = manifest.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        tmp.replace(manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--out", type=Path, default=COMBINED_CORPUS)
    args = parser.parse_args()
    build(args.synthetic, args.out)
