"""Real-time replay of local speech QA through Pi's experimental controller, no audio devices."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from inference.audio_io import LocalAudioDaemon
from inference.experiments.live import Conversation, load_captions, load_model


def replay(case, model, tts, captions, *, skip_tail=False):
    raw = Path(case["pcm"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != case["sha256"]:
        raise ValueError("PCM hash mismatch for " + case["id"])
    pcm = np.frombuffer(raw, dtype="<i2")
    pcm = np.pad(pcm, (0, (-pcm.size) % 320 + 16000))
    audio = LocalAudioDaemon(headless=True)
    turns = {}
    events = []
    timings = {}

    def before_forward(module, args, kwargs):
        if kwargs.get("past_key_values") is None:
            timings["input_positions"] = kwargs["inputs_embeds"].shape[1]
            begin.record()

    def after_forward(module, args, result):
        if "input_positions" in timings and not timings.get("prefilled"):
            finish.record()
            timings["prefilled"] = True

    def transcribe(samples):
        started = time.perf_counter()
        text = captions(samples)
        timings["asr_ms"] = round((time.perf_counter() - started) * 1000, 2)
        timings["asr_audio_s"] = samples.size / 16000
        return text

    def emit(event):
        if "id" in event:
            previous = turns.get(event["id"], {})
            if event["assistant"] and not previous.get("assistant"):
                events.append(["首个文字增量", round((time.perf_counter() - end) * 1000)])
            turns[event["id"]] = event
        elif "status" in event:
            events.append([event["status"], round((time.perf_counter() - end) * 1000)])

    chat = Conversation(model, tts, transcribe if captions else None, audio, None, emit)
    hooks = []
    if hasattr(model, "lm") and model.device.type == "cuda":
        import torch

        torch.cuda.reset_peak_memory_stats()
        begin, finish = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        hooks = [model.lm.register_forward_pre_hook(before_forward, with_kwargs=True),
                 model.lm.register_forward_hook(after_forward)]
    start = time.perf_counter()
    end = start + case["speech_end_sample"] / 16000
    first = None
    try:
        for i in range(0, len(pcm) + 320 * 50 * 90, 320):
            time.sleep(max(0, start + (i + 320) / 16000 - time.perf_counter()))
            if i < len(pcm):
                chat.frame(pcm[i:i + 320])
            else:
                chat.poll()
            at = time.perf_counter()
            samples = audio.drain_software_output(480)
            if first is None:
                active = np.flatnonzero(np.abs(samples) > 0.005)
                if active.size:
                    first = round((at - end + active[0] / 24000) * 1000)
            if i >= len(pcm) and not chat.frames and not chat.generating and (
                audio.current_cursor().mode == "idle" or (skip_tail and first is not None)
            ):
                break
        else:
            raise TimeoutError(case["id"])
        if hooks and timings.pop("prefilled", False):
            finish.synchronize()
            timings["prefill_ms"] = round(begin.elapsed_time(finish), 2)
            timings["torch_peak_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 2)
        return dict(id=case["id"], ms=first, events=events, turns=list(turns.values()), **timings)
    finally:
        for hook in hooks:
            hook.remove()
        chat.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["rush", "rush-text", "edgein"])
    parser.add_argument("cases", type=Path)
    parser.add_argument("--skip-tail", action="store_true", help="Stop after first sound and full synthesis")
    parser.add_argument("--matched-prompt", action="store_true", help="Match Rush instructions and decoding budget")
    args = parser.parse_args()
    if args.matched_prompt and args.model != "rush-text":
        parser.error("--matched-prompt requires rush-text")
    cases = [c for c in json.loads(args.cases.read_text(encoding="utf-8"))
             if c["action"] in ("respond", "wait_then_respond")]
    captions = load_captions()
    if args.model == "rush-text" and not captions:
        parser.error("rush-text requires SenseVoice")
    model, tts = load_model(args.model)
    if args.matched_prompt:
        model.concise = False
    for i, case in enumerate([cases[0], *cases]):
        result = replay(case, model, tts, captions, skip_tail=args.skip_tail)
        print(json.dumps({"warmup": i == 0, "model": args.model, "matched_prompt": args.matched_prompt,
                          "sha256": case["sha256"], **result}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
