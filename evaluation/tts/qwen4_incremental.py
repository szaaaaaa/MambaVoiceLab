"""Offline TTS probe. Release pre-tokenized text on a clock, without running a live LLM."""

import asyncio
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import torch

from evaluation.tts.metrics import evaluate_tts_samples
from evaluation.tts.qwen4_first_packet import TEXTS, measure


class PacedTail:
    """Expose only the trailing vector requested by the current codec step."""

    def __init__(self, vectors, started, interval):
        self.vectors = vectors
        self.shape = vectors.shape
        self.started = started
        self.interval = interval

    def __getitem__(self, key):
        index = key[1].start
        # First token goes into prefill. EOS is available with the last text token.
        deadline = self.started + min(index + 1, self.shape[1] - 1) * self.interval
        if (remaining := deadline - time.perf_counter()) > 0:
            time.sleep(remaining)
        return self.vectors[key]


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
    original = engine._input_builder
    interval = 0.060
    groups = {"full": [], "incremental": [], "paced": []}

    def build(*args, **kwargs):
        kwargs["non_streaming_mode"] = False
        start = time.perf_counter()
        prefix, mask, tail, pad = original(*args, **kwargs)
        if name == "paced":
            tail = PacedTail(tail, start, interval)
        return prefix, mask, tail, pad

    await measure(engine, asr, "准备好了。", 41, False)
    name = "incremental"
    engine._input_builder = build
    with torch.inference_mode():
        a, _, ta, _ = engine._prepare_prompt("今天感觉如何？", "Chinese", "Vivian")
        b, _, tb, _ = engine._prepare_prompt("今天感觉还不错。", "Chinese", "Vivian")
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        torch.testing.assert_close(ta[:, :1], tb[:, :1], rtol=0, atol=0)
    await measure(engine, asr, "准备好了。", 41, False)
    for i, text in enumerate(TEXTS):
        ids = engine._qwen._tokenize_texts([engine._qwen._build_assistant_text(text)])[0]
        count = ids[:, 3:-5].shape[1]
        names = list(groups)
        for name in names[i % 3:] + names[:i % 3]:
            engine._input_builder = original if name == "full" else build
            row = await measure(engine, asr, text, 42 + i, False)
            row["text_tokens"] = count
            row["from_first_token_ms"] = row["ttfa"] + ((count - 1) * interval * 1000 if name == "full" else 0)
            groups[name].append(row)
    report = {}
    for name, rows in groups.items():
        scores = asdict(evaluate_tts_samples(
            TEXTS, [r["hypothesis"] for r in rows],
            ttfa_ms_list=[r["ttfa"] for r in rows], rtf_list=[r["rtf"] for r in rows],
        ))
        scores.pop("mean_speaker_similarity")
        print(name, scores, "max_gap_ms", max(r["gap"] for r in rows))
        report[name] = dict(metrics=scores, samples=rows, interval_ms=interval * 1000)
    out = Path("outputs/e09/incremental.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
