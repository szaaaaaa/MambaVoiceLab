"""Compare Qwen4's initial TensorRT packet at matched seeds, without audio devices."""

import asyncio
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from scipy.signal import resample_poly

from evaluation.tts.metrics import evaluate_tts_samples

TEXTS = [
    "位置编码让模型知道词序。",
    "这个问题我需要确认一下。",
    "你说的是哪一个？",
    "我无法直接查看配置。",
    "我听到你说话了。",
    "你好，今天感觉怎么样？",
]


async def measure(engine, asr, text: str, seed: int, fast: bool) -> dict:
    engine.fast_start = fast
    torch.manual_seed(seed)
    start = time.perf_counter()
    parts, times = [], []
    async for packet in engine.synthesize_stream(text, base_char_start=0):
        times.append((time.perf_counter() - start) * 1000)
        parts.append(packet.pcm16)
    elapsed = time.perf_counter() - start
    pcm = np.concatenate(parts)
    rate = engine.sample_rate
    active = np.flatnonzero(np.abs(pcm.astype(np.int32)) > 164)
    if not active.size:
        raise ValueError("No speech in synthesized audio")
    deadlines = times[0] + np.cumsum([p.size for p in parts]) * 1000 / rate
    gap = max([0.0, *(t - d for t, d in zip(times[1:], deadlines[:-1], strict=True))])
    samples = np.clip(resample_poly(pcm.astype(np.float32), 16000, rate), -32768, 32767).astype(np.int16)
    asr.process_chunk("tts", samples, is_speech=True, extract_features=False)
    return dict(
        text=text,
        hypothesis=asr.finalize_utterance("tts").partial_text,
        ttfa=times[0],
        rtf=elapsed * rate / pcm.size,
        first_duration=parts[0].size * 1000 / rate,
        onset=times[0] + active[0] * 1000 / rate,
        gap=gap,
    )


async def main() -> None:
    os.environ.update(
        HF_HUB_OFFLINE="1",
        VOICE_AGENT_LOCAL_QWEN_TTS="1",
        VOICE_AGENT_SHARED_TALKER="1",
        VOICE_AGENT_SENSEVOICE_INT8="1",
        VOICE_AGENT_LOAD_HEAVY_MODELS="0",
    )
    from inference.asr.nemotron_streaming import NemotronStreamingASR
    from inference.tts.qwen3_trt_tts import Qwen3TensorRTTTS

    engine = Qwen3TensorRTTTS()
    asr = NemotronStreamingASR(device="cpu")
    asr.switch_backend("sensevoice", load_weights=True)
    groups: dict[str, list[dict]] = {"normal": [], "ten_frames": []}
    await measure(engine, asr, "准备好了。", 41, False)
    for i, text in enumerate(TEXTS):
        for name in list(groups) if i % 2 == 0 else list(reversed(groups)):
            groups[name].append(await measure(engine, asr, text, 42 + i, name == "ten_frames"))
    report = {}
    for name, rows in groups.items():
        metrics = evaluate_tts_samples(
            TEXTS,
            [r["hypothesis"] for r in rows],
            ttfa_ms_list=[r["ttfa"] for r in rows],
            rtf_list=[r["rtf"] for r in rows],
        )
        scores = asdict(metrics)
        scores.pop("mean_speaker_similarity")
        print(name, scores, "max_gap_ms", max(r["gap"] for r in rows))
        report[name] = dict(metrics=scores, samples=rows)
    out = Path("outputs/qwen4-first-packet.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
