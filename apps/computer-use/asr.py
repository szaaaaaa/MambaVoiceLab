"""One resident Qwen3-ASR worker. Each input line is a complete PCM16 prefix."""

import base64
import json
import sys

from inference.asr.nemotron_streaming import normalize_asr_text
from inference.asr.qwen_gguf import QwenGGUF


def reply(**fields) -> None:
    print(json.dumps(fields, ensure_ascii=False), flush=True)


def main() -> int:
    try:
        worker = QwenGGUF("Vulkan0", "zh")
        try:
            reply(ready=True)
            for line in sys.stdin.buffer:
                pcm = base64.b64decode(line.rstrip(b"\r\n"), validate=True)
                if not pcm or len(pcm) % 2 or len(pcm) > 16000 * 2 * 10:
                    raise ValueError("PCM16 输入长度无效")
                text = worker.submit(pcm, "").result(timeout=18)
                reply(text=normalize_asr_text(text, language="zh"))
        finally:
            worker.close()
    except Exception as exc:
        reply(error=str(exc) or type(exc).__name__)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
