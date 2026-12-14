"""Run .venv/Scripts/python.exe scripts/prepare_rush.py from the Windows project root.

Requires git, uv and the project's CUDA .venv. Reuses its PyTorch and audio
dependencies read-only, with transformers 5.7 in .venv-rush taking precedence.
"""
from __future__ import annotations

import hashlib
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "models/local-voice/Rush-0.8B"
SOURCE = "1d1fa4c7eff26f3802a534d2cc0811993c88ad6f"
ASR = "5eb144179a02acc5e5ba31e748d22b0cf3e303b0"
LOCAL_ASR = REPO / f"models/hf_cache/hub/models--Qwen--Qwen3-ASR-0.6B/snapshots/{ASR}"
REVISIONS = {
    "adapter": "swmt/Rush-0.8B/resolve/51fe71a2c6c31cadcda3e1321a26ff7d21d47eb8",
    "base": "Qwen/Qwen3.5-0.8B/resolve/2fc06364715b967f1860aea9cf38778875588b17",
    "asr": f"Qwen/Qwen3-ASR-0.6B/resolve/{ASR}",
}
FILES = {
    "adapter/ls_mopd_08b_adapter.safetensors": "0f9bc9ca9545cccadf3787f36f4655ab4efe12db33ebc7e3f80d34cec15dcfb6",
    "adapter/config.json": "71173a45ca1f218a23452b079efd5378af7c2a974276953daa671a2139a0cc7b",
    "adapter/README.md": "69c58624913592e41a2ebdd581474588cc30d25b2c5beaebd62bb87f6fd59f50",
    "base/model.safetensors-00001-of-00001.safetensors": "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696",
    "base/model.safetensors.index.json": "d8a08838a613b025eb7952ed9db11696213e57e76a375661ef5c12f9dd5dcf4e",
    "base/config.json": "b90b86f35c8e6925ef74ee04d0e758f0a845c83a42089ad82bbaa948de9b4204",
    "base/tokenizer.json": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "base/tokenizer_config.json": "49e2b6e395f959f077f1e992b338919c0d4a9732fc6e613995e06557f843500c",
    "asr/config.json": "76d3ae4601ce939830b2517f4a6cadb86cc51316c3900af6b020b051c21a478c",
    "asr/preprocessor_config.json": "45e120a4eda2c20c5d7f2ea9354e63536bf35e27aa573fb7cdf78017b378770d",
    "asr/model.safetensors": "79d6cbd4c98c7bbffe9db2edac07f56cd6637d0d5944b27f6c2b8353840323ea",
}


def verify(path: Path, digest: str) -> None:
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch: {path}")


def fetch(relative: str) -> None:
    directory, name = relative.split("/")
    if directory == "asr" and (LOCAL_ASR / "model.safetensors").is_file():
        verify(LOCAL_ASR / name, FILES[relative])
        return
    dest = ROOT / directory / name
    if dest.exists():
        verify(dest, FILES[relative])
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".partial")
    for attempt in range(4):
        host = "huggingface.co" if attempt % 2 == 0 else "hf-mirror.com"
        try:
            url = f"https://{host}/{REVISIONS[directory]}/{name}"
            with requests.get(url, stream=True, timeout=(10, 45)) as response:
                response.raise_for_status()
                with part.open("wb") as stream:
                    for chunk in response.iter_content(1024 * 1024):
                        stream.write(chunk)
            verify(part, FILES[relative])
            part.replace(dest)
            print(name, dest.stat().st_size, flush=True)
            return
        except requests.RequestException as err:
            print(f"{host} {name}: {type(err).__name__}", flush=True)
            time.sleep(2)
    raise RuntimeError(f"Failed to fetch {relative}")


def environment() -> None:
    env = REPO / ".venv-rush"
    packages = env / "Lib/site-packages"
    python = env / "Scripts/python.exe"
    if not python.is_file():
        subprocess.run([REPO / ".venv/Scripts/python.exe", "-m", "venv", "--without-pip", env], check=True)
        (env / ".gitignore").write_text("*\n", encoding="ascii")
    if not (packages / "voice_agent_base.pth").is_file():
        subprocess.run(["uv", "pip", "install", "--python", python, "--cache-dir", ROOT / "uv-cache",
                        "transformers==5.7.0", "numpy==2.4.6", "soundfile==0.13.1"], check=True)
        (packages / "voice_agent_base.pth").write_text("../../../.venv/Lib/site-packages\n", encoding="ascii")
    subprocess.run([python, "-B", "-c", "import torch, transformers, soundfile, scipy, sounddevice, sherpa_onnx, "
                    "onnxruntime, silero_vad; assert transformers.__version__ == '5.7.0'"], check=True)


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    source = ROOT / "source"
    if not source.is_dir():
        subprocess.run(["git", "clone", "https://github.com/Shiyao-Huang/rush.git", str(source)], check=True)
        subprocess.run(["git", "-C", str(source), "checkout", "--detach", SOURCE], check=True)
    if subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip() != SOURCE:
        raise RuntimeError(f"Expected Rush source revision {SOURCE}")
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, FILES))
    environment()
    print("Rush-0.8B files and environment verified.")
