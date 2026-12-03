"""Download ASR weights strictly into D:\\voice-agent\\models (HF cache & Sherpa-ONNX)."""

from __future__ import annotations

import argparse
import os
import shutil
import tarfile
import urllib.request
from pathlib import Path

from inference.asr.nemotron_streaming import DEFAULT_WHISPER_MODEL
from inference.model_hub import MODELS_ROOT, configure_local_model_caches, default_hf_home

SENSEVOICE_DIR_NAME = "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
SENSEVOICE_HF_REPO = "csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
SENSEVOICE_TARBALL_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    f"{SENSEVOICE_DIR_NAME}.tar.bz2"
)


def download_hf_asr_model(repo_id: str) -> Path:
    os.environ["HF_HUB_OFFLINE"] = "0"
    os.environ["TRANSFORMERS_OFFLINE"] = "0"
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    configure_local_model_caches()
    from huggingface_hub import snapshot_download  # type: ignore[import-untyped]

    cache_dir = default_hf_home() / "hub"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return Path(
        snapshot_download(
            repo_id=repo_id,
            cache_dir=str(cache_dir),
            ignore_patterns=["*.h5", "*.msgpack", "*.ot", "flax_model*", "tf_model*", "pytorch_model*"],
            local_files_only=False,
            max_workers=1,
        )
    )


# Backward-compatible alias.
download_whisper_model = download_hf_asr_model


def download_sensevoice_onnx(target_dir: Path | None = None) -> Path:
    os.environ["HF_HUB_OFFLINE"] = "0"
    os.environ["TRANSFORMERS_OFFLINE"] = "0"
    configure_local_model_caches()
    dest = target_dir or (MODELS_ROOT / "asr" / "onnx" / SENSEVOICE_DIR_NAME)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if (dest / "tokens.txt").is_file() and (
        (dest / "model.int8.onnx").is_file() or (dest / "model.onnx").is_file()
    ):
        return dest

    try:
        from huggingface_hub import snapshot_download  # type: ignore[import-untyped]

        snapshot_download(
            repo_id=SENSEVOICE_HF_REPO,
            local_dir=str(dest),
            allow_patterns=["model.int8.onnx", "model.onnx", "tokens.txt", "README.md", "LICENSE"],
            local_files_only=False,
            max_workers=1,
        )
        if (dest / "tokens.txt").is_file() and (
            (dest / "model.int8.onnx").is_file() or (dest / "model.onnx").is_file()
        ):
            return dest
    except Exception:
        pass

    archive = dest.parent / f"{SENSEVOICE_DIR_NAME}.tar.bz2"
    try:
        urllib.request.urlretrieve(SENSEVOICE_TARBALL_URL, archive)
        with tarfile.open(archive, "r:bz2") as tf:
            tf.extractall(dest.parent, filter="data")
    finally:
        if archive.exists():
            archive.unlink()

    if not dest.is_dir():
        extracted = dest.parent / SENSEVOICE_DIR_NAME
        if extracted.is_dir():
            shutil.move(str(extracted), str(dest))
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", action="append", help="Hugging Face ASR repo id (repeatable)")
    parser.add_argument("--sensevoice", action="store_true", help="Download Sherpa-ONNX SenseVoice-Small")
    parser.add_argument(
        "--all-compare",
        action="store_true",
        help="Download Qwen/Qwen3-ASR-0.6B, openai/whisper-large-v3-turbo, and SenseVoice-Small ONNX",
    )
    args = parser.parse_args()

    repos: list[str] = list(args.repo_id or [])
    want_sv = bool(args.sensevoice)
    if args.all_compare:
        for repo in ("Qwen/Qwen3-ASR-0.6B", "openai/whisper-large-v3-turbo"):
            if repo not in repos:
                repos.append(repo)
        want_sv = True
    elif not repos and not want_sv:
        repos = [DEFAULT_WHISPER_MODEL]

    for repo in repos:
        snap = download_hf_asr_model(repo)
        size_mb = sum(f.stat().st_size for f in snap.rglob("*") if f.is_file()) / (1024 * 1024)
        print(f"Downloaded {repo} -> {snap} ({size_mb:.1f} MB)", flush=True)

    if want_sv:
        sv_dir = download_sensevoice_onnx()
        size_mb = sum(f.stat().st_size for f in sv_dir.rglob("*") if f.is_file()) / (1024 * 1024)
        print(f"Downloaded SenseVoice-Small ONNX -> {sv_dir} ({size_mb:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
