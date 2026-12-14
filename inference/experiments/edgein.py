"""E01, local-only EdgeIn. See `python -m inference.experiments.edgein -h` for setup."""

from __future__ import annotations

import argparse
import hashlib
from collections.abc import Iterator

import numpy as np

from inference.model_hub import MODELS_ROOT, configure_local_model_caches

REPO = "chenjz24/EdgeIn"
REVISION = "e8c2e4c2390c2e27f65c0507eff4e9efa0e65249"
MODEL = MODELS_ROOT / "local-voice" / "EdgeIn"
REVIEW = MODEL.with_suffix(".reviewed.sha256")  # Outside the download directory.


def _fingerprint() -> str:
    for name in ("config.json", "processing_edgeinstant.py", "modeling_edgeinstant.py",
                 "model.safetensors.index.json", *(f"model-{i:05}-of-00003.safetensors" for i in range(1, 4))):
        path = MODEL / name
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(f"EdgeIn 缺少 {name}。请在 https://huggingface.co/{REPO} 申请访问并下载。")
    # Review covers the local executable code, configs and tokenizer, not multi-GB tensor data.
    digest = hashlib.sha256(REVISION.encode())
    for path in sorted(MODEL.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".py", ".json", ".jinja", ".txt"}:
            digest.update(path.relative_to(MODEL).as_posix().encode() + b"\0")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _check_review() -> None:
    current = _fingerprint()
    if not REVIEW.is_file() or REVIEW.read_text(encoding="ascii").strip() != current:
        raise RuntimeError("EdgeIn 的本地自定义代码尚未审阅或已变更，拒绝加载。")


class EdgeIn:
    sample_rate = 24000

    def __init__(self) -> None:
        _check_review()
        configure_local_model_caches()
        from transformers import AutoModel, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(
            MODEL, local_files_only=True, trust_remote_code=True, use_safetensors=True,
            dtype="auto", device_map="cuda:0",
        ).eval()

    def reply(self, audio: np.ndarray) -> Iterator[tuple[str, str | np.ndarray]]:
        if audio.ndim != 1 or not 0 < audio.size <= 30 * 16000:
            raise ValueError("EdgeIn 需要 16 kHz 单声道音频，长度大于 0 且不超过 30 秒。")
        if audio.dtype != np.float32 or not np.isfinite(audio).all() or np.abs(audio).max() > 1:
            raise ValueError("EdgeIn 输入必须为 [-1, 1] 内的 float32 采样。")

        import torch

        with torch.inference_mode():
            inputs = self.processor(audio=audio, sampling_rate=16000).to("cuda:0")
            ids = []
            sent = ""
            for event in self.model.stream_generate(**inputs):
                if event["type"] == "text":
                    # UTF-8 characters may span multiple BPE tokens.
                    ids.append(event["token_id"])
                    text = self.processor.decode(
                        ids, skip_special_tokens=True, clean_up_tokenization_spaces=False,
                    ).rstrip("\ufffd")
                    if len(text) > len(sent):
                        yield "text", text[len(sent):]
                        sent = text
                elif event["type"] == "audio":
                    chunk = event["audio"].cpu().numpy().astype(np.float32, copy=False).reshape(-1)
                    if not np.isfinite(chunk).all():
                        raise ValueError("EdgeIn 输出包含无效采样。")
                    if chunk.size:
                        yield "audio", chunk.clip(-1, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=(
        f"先在 https://huggingface.co/{REPO} 获得访问权限并运行 hf auth login。"
        "download 只下载文件。审阅模型目录的源码和依赖后，用 trust <指纹> 记录审阅版本。"
    ))
    parser.add_argument("action", choices=("download", "fingerprint", "trust"))
    parser.add_argument("sha256", nargs="?")
    args = parser.parse_args()
    if args.action == "download":
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import GatedRepoError, LocalTokenNotFoundError

        try:
            snapshot_download(REPO, revision=REVISION, local_dir=MODEL, token=True)
        except (GatedRepoError, LocalTokenNotFoundError):
            parser.error(f"请先在 https://huggingface.co/{REPO} 获批并运行 hf auth login。")
    try:
        current = _fingerprint()
    except FileNotFoundError as exc:
        parser.error(str(exc))
    if args.action == "trust":
        if args.sha256 != current:
            parser.error("请先核对本机代码和配置，提供已审阅版本的完整 SHA-256 指纹。")
        REVIEW.write_text(current + "\n", encoding="ascii")
    print(MODEL, current)


if __name__ == "__main__":
    main()
