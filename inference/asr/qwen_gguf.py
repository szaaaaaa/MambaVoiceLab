"""Local Qwen3-ASR Q4_K via the speech.cpp v4 worker protocol."""

from __future__ import annotations

import base64
import json
import subprocess
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Timer

from inference.model_hub import MODELS_ROOT

WORKER = MODELS_ROOT / "haru" / "speech-0.12.0" / "speech.exe"
MODEL = MODELS_ROOT / "asr" / "speech-cpp" / "Qwen3-ASR-0.6B-Q4_K.gguf"


class QwenGGUF:
    """Serialize requests on one resident model. Only the worker thread reads its stdout."""

    def __init__(self, device: str, language: str):
        if device not in ("cpu", "Vulkan0"):
            raise ValueError(f"Unsupported Qwen3-ASR device: {device}")
        for file in (WORKER, MODEL):
            if not file.is_file():
                raise RuntimeError(f"Qwen3-ASR 缺少文件 {file}")
        self.language = language
        self.process = subprocess.Popen(
            [str(WORKER), "worker", str(MODEL), "--device", device, "--threads", "8"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="qwen-asr")
        try:
            ready = self.pool.submit(self._read).result(timeout=40)
            model = ready.get("model", {})
            if (ready.get("type") != "ready" or ready.get("protocol") != 4
                    or model.get("name") != "Qwen3-ASR-0.6B" or model.get("weight_type") != "Q4_K"
                    or model.get("sample_rate") != 16000 or model.get("device", "").lower() != device.lower()):
                raise RuntimeError(f"Qwen3-ASR 模型或设备不匹配，请检查 {MODEL.name} 和 {device}")
            self.device = model["device"]
            if self.device != "CPU":
                # Vulkan compiles pipelines lazily for different audio lengths. Prime them
                # with synthetic silence before announcing readiness, never microphone data.
                for samples in (8000, 32000, 64000, 96000, 144000):
                    self.submit(bytes(samples * 2), "").result(timeout=18)
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        self.process.kill()
        self.process.wait(timeout=5)
        self.pool.shutdown(cancel_futures=True)
        self.process.stdin.close()
        self.process.stdout.close()

    def _read(self) -> dict:
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("Qwen3-ASR 进程已退出，请重启本地通话")
        return json.loads(line)

    def submit(self, pcm: bytes, draft: str) -> Future[str]:
        return self.pool.submit(self._decode, pcm, draft)

    def _decode(self, pcm: bytes, draft: str) -> str:
        # A stuck native worker must not block the next utterance or application shutdown.
        deadline = Timer(15, self.process.kill)
        deadline.start()
        try:
            for seq, pos in enumerate(range(0, len(pcm), 32000)):
                chunk = base64.b64encode(pcm[pos:pos + 32000]).decode("ascii")
                self.process.stdin.write(json.dumps(
                    dict(type="chunk", id="s", seq=seq, pcm=chunk)
                ).encode() + b"\n")
            request = dict(type="transcribe", id="s", sample_rate=16000, draft=draft)
            if self.language and self.language != "auto":
                request["language"] = self.language
            self.process.stdin.write(json.dumps(request).encode() + b"\n")
            self.process.stdin.flush()
            while True:
                msg = self._read()
                if msg.get("id") != "s" or msg["type"] not in ("progress", "end"):
                    raise RuntimeError("Qwen3-ASR 识别失败，请检查本地模型和设备")
                if msg["type"] == "end":
                    return msg["text"]
        finally:
            deadline.cancel()
