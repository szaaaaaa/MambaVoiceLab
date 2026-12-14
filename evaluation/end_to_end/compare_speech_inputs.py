"""Compare device-free E02 replays on a single manifest, excluding warmup."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from evaluation.asr.metrics import evaluate_asr_predictions
from evaluation.asr.mixed_metrics import mixed_scores, mixed_tokens, summarize_mixed


def summarize(cases, rows):
    rows = [r for r in rows if not r["warmup"]]
    ids = [c["id"] for c in cases]
    if not ids or len(set(ids)) != len(ids) or ids != [r["id"] for r in rows]:
        raise ValueError("Missing, duplicate or reordered cases")
    if any("sha256" in r and r["sha256"] != c.get("sha256") for c, r in zip(cases, rows, strict=True)):
        raise ValueError("Mismatched PCM digest")
    if any(len(r["turns"]) != 1 or r["turns"][0]["interrupted"] for r in rows):
        raise ValueError("Review turn detection before comparing single-turn inputs")
    refs = [c["reference"] for c in cases]
    hyps = [r["turns"][0]["user"] for r in rows]
    if any(not h or h.startswith("（语音提问") for h in hyps):
        raise ValueError("Missing SenseVoice transcript")
    mixed = mixed_scores([dict(id=i, text=ref, hypothesis=hyp, category="mixed", keyword=True)
                          for i, ref, hyp in zip(ids, refs, hyps, strict=True)])
    asr = evaluate_asr_predictions(
        [" ".join(mixed_tokens(s)) for s in refs], [" ".join(mixed_tokens(s)) for s in hyps],
        audio_durations_s=[r["asr_audio_s"] for r in rows], compute_times_s=[r["asr_ms"] / 1000 for r in rows],
    )
    asr.cer = evaluate_asr_predictions(
        ["".join(mixed_tokens(s)) for s in refs], ["".join(mixed_tokens(s)) for s in hyps],
    ).cer

    def percentiles(values):
        return np.percentile(values, [50, 95]).round(2).tolist() if values else None

    first = [r["ms"] for r in rows if r["ms"] is not None]
    text = [ms for r in rows for name, ms in r["events"] if name == "首个文字增量"]
    return dict(
        count=len(rows), audible=len(first), under_one_second=sum(ms < 1000 for ms in first),
        sound_ms=percentiles(first), first_text_ms=percentiles(text),
        positions=percentiles([r["input_positions"] for r in rows]),
        prefill_ms=percentiles([r["prefill_ms"] for r in rows]),
        torch_peak_mib=max(r["torch_peak_mib"] for r in rows),
        asr_ms=percentiles([r["asr_ms"] for r in rows]), asr=asdict(asr), mixed=summarize_mixed(mixed),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cases", type=Path)
    parser.add_argument("results", type=Path, nargs="+")
    args = parser.parse_args()
    cases = [c for c in json.loads(args.cases.read_text(encoding="utf-8"))
             if c["action"] in ("respond", "wait_then_respond")]
    reports = {str(path): summarize(cases, [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()])
               for path in args.results}
    print(json.dumps(reports, ensure_ascii=False, indent=2))
