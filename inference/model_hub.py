"""Local Hugging Face snapshot resolver and runtime model-loading policy."""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def default_hf_home() -> Path:
    return Path(os.environ.get("HF_HOME") or (REPO_ROOT / "models" / "hf_cache"))


if default_hf_home().is_dir():
    os.environ.setdefault("HF_HOME", str(default_hf_home()))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def resolve_local_hf_snapshot(model_ref: str) -> tuple[str, bool]:
    """Resolves a Hugging Face repo ID to its local cached snapshot dir when present.

    Returns `(resolved_path_or_ref, is_local_dir)` so transformers / qwen_tts load
    strictly offline from disk without hitting huggingface.co or proxy ports.
    """
    ref_path = Path(model_ref)
    if ref_path.exists():
        return str(ref_path), True

    hub_dir = default_hf_home() / "hub" / f"models--{model_ref.replace('/', '--')}"
    snapshots_dir = hub_dir / "snapshots"
    if not snapshots_dir.is_dir():
        return model_ref, False

    ref_main = hub_dir / "refs" / "main"
    if ref_main.is_file():
        rev = ref_main.read_text(encoding="utf-8").strip()
        cand = snapshots_dir / rev
        if cand.is_dir():
            return str(cand), True

    snaps = sorted(p for p in snapshots_dir.iterdir() if p.is_dir())
    if snaps:
        return str(snaps[-1]), True
    return model_ref, False


def should_load_heavy_models(explicit: bool = False) -> bool:
    """Determines whether real ASR/TTS weights should load at startup.

    Loads by default in real runtime when local cache exists, while staying fast and
    deterministic under pytest or when VOICE_AGENT_LOAD_HEAVY_MODELS=0 is explicitly set.
    """
    if explicit:
        return True
    if os.getenv("VOICE_AGENT_LIGHTWEIGHT_STUB") == "1":
        return False
    flag = os.getenv("VOICE_AGENT_LOAD_HEAVY_MODELS")
    if flag == "1":
        return True
    if flag == "0":
        return False
    if "pytest" in sys.modules or os.getenv("PYTEST_CURRENT_TEST") or os.getenv("VITEST"):
        return False
    return default_hf_home().is_dir()
