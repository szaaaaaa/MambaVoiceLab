"""Local model cache confinement (D:\\voice-agent\\models) and runtime model-loading policy."""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_ROOT = REPO_ROOT / "models"
# Serializes Hugging Face `from_pretrained` calls that toggle PyTorch's global meta-device context.
HF_LOAD_LOCK = threading.Lock()


def _is_within_repo(path_str: str | None) -> bool:
    if not path_str:
        return False
    try:
        Path(path_str).resolve().relative_to(REPO_ROOT.resolve())
        return True
    except ValueError:
        return False


def configure_local_model_caches() -> dict[str, str]:
    """Forces all HF/PyTorch/NeMo/XDG caches under `<repo>/models` so nothing writes to C:."""
    hf_home = MODELS_ROOT / "hf_cache"
    cache_root = MODELS_ROOT / "cache"
    targets = {
        "HF_HOME": hf_home,
        "HUGGINGFACE_HUB_CACHE": hf_home / "hub",
        "HF_DATASETS_CACHE": hf_home / "datasets",
        "TORCH_HOME": cache_root / "torch",
        "NEMO_CACHE_DIR": cache_root / "nemo",
        "XDG_CACHE_HOME": cache_root,
        "MODELSCOPE_CACHE": cache_root / "modelscope",
    }
    resolved: dict[str, str] = {}
    for env_key, default_dir in targets.items():
        current = os.environ.get(env_key)
        # Keep explicit in-repo overrides (e.g. pytest tmp or custom project subfolder);
        # override unset or external (C:\Users\...) paths into `<repo>/models`.
        chosen = Path(current) if current and _is_within_repo(current) else default_dir
        chosen_str = str(chosen)
        os.environ[env_key] = chosen_str
        resolved[env_key] = chosen_str

    if hf_home.is_dir():
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    return resolved


def default_hf_home() -> Path:
    current = os.environ.get("HF_HOME")
    if _is_within_repo(current):
        return Path(str(current))
    return MODELS_ROOT / "hf_cache"


def default_nemo_cache_dir() -> Path:
    current = os.environ.get("NEMO_CACHE_DIR")
    if _is_within_repo(current):
        return Path(str(current))
    return MODELS_ROOT / "cache" / "nemo"


configure_local_model_caches()


def resolve_local_hf_snapshot(model_ref: str) -> tuple[str, bool]:
    """Resolves a Hugging Face repo ID to its local cached snapshot dir when present.

    Returns `(resolved_path_or_ref, is_local_dir)` so models load strictly from disk
    under `<repo>/models/hf_cache` without hitting huggingface.co when cached.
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

    Loads by default in real runtime, while staying fast and deterministic under pytest
    or when VOICE_AGENT_LOAD_HEAVY_MODELS=0 is explicitly set.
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
    return default_hf_home().is_dir() or default_nemo_cache_dir().is_dir()
