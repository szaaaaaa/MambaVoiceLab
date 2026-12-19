"""E16 v2: replay the real listener's semantic and stability gates without audio output."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

from evaluation.interruption.listener_timing import SPM, frozen_clip
from evaluation.turn_taking.resume_probe import DIGEST, MANIFEST, RATE, keywords, sha256
from inference.turn_adapter.listener import Listener, choose_cue

SOURCES = {"ack": "narrative", "celebrate": "success", "check": "budget"}


def candidate(previous, current):
    # Both observations share a nominal 2 s voice tail. Only their spacing matters here.
    listener = Listener()
    listener.observe(previous, 2020, 20, True)
    decision = listener.observe(current, 2180, 180, True)
    return decision[1] if decision else None


def decide(action, lengths, risk):
    base = action in lengths
    return {"listener": base, "with_veto": base and risk < .5}


def collision(action, played, lengths, delay):
    return played and delay is not None and delay < lengths[action]


def replay(root, parent, output):
    import sherpa_onnx

    output.mkdir(parents=True, exist_ok=False)
    if sha256(root / MANIFEST) != DIGEST:
        raise ValueError("Source split changed")
    split = (root / MANIFEST).read_text("utf8").splitlines()
    paths = {r["sample_id"]: root / r["wav"] for r in map(json.loads, split)}
    rows = list(map(json.loads, (parent / "native/features.jsonl").read_text("utf8").splitlines()))
    risk = {r["sample_id"]: r for r in map(json.loads, (parent / "samples.jsonl").read_text("utf8").splitlines())
            if r["arm"] == "E"}
    if len(rows) != 1189 or len(risk) != len(rows) or {r["sample_id"] for r in rows} != risk.keys():
        raise ValueError("Incomplete parent run")
    model = root / "models/asr/onnx/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
    rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=str(model / "model.int8.onnx"), tokens=str(model / "tokens.txt"),
        num_threads=4, provider="cpu", language="auto", use_itn=True,
    )

    def decode(pcm):
        stream = rec.create_stream()
        stream.accept_waveform(RATE, pcm.astype(np.float32) / 32768)
        rec.decode_stream(stream)
        return stream.result.text.strip()

    lengths = {kind: len(frozen_clip(name)) / SPM for kind, name in SOURCES.items()}
    totals = {arm: Counter(played=0, collision=0, clear=0) for arm in ("listener", "with_veto")}
    nominated, stable = Counter(), Counter()
    speakers = set()
    with (output / "samples.jsonl").open("x", encoding="utf8") as out:
        for i, row in enumerate(rows, 1):
            key, cut = row["sample_id"], row["cut_ms"]
            ref = risk[key]
            path = paths[key]
            if (sha256(path) != row["sha256"] or ref["group_id"] != row["group_id"]
                    or ref["cut_ms"] != cut or ref["reference"] != (row["resume_ms"] is not None)):
                raise ValueError(f"Parent mismatch: {key}")
            pcm, rate = sf.read(path, frames=cut * (RATE // 1000), dtype="int16")
            if rate != RATE or len(pcm) != cut * (RATE // 1000):
                raise ValueError(key)
            text = decode(pcm)
            if keywords(text) != row["words"] or (not text) != row["empty"]:
                raise ValueError(f"Unmatched ASR features: {key}")
            action = choose_cue(text)
            chosen = None
            if action:
                nominated[action] += 1
                chosen = candidate(decode(pcm[:-160 * (RATE // 1000)]), text)
                if chosen:
                    stable[chosen] += 1
                    if chosen in lengths:
                        speakers.add(row["group_id"])
            for arm, play in decide(chosen, lengths, ref["score"]).items():
                conflict = collision(chosen, play, lengths, row["resume_ms"])
                totals[arm].update(played=int(play), collision=int(conflict), clear=int(play and not conflict))
                print(json.dumps(dict(sample_id=key, group_id=row["group_id"], repeat=1, arm=arm, status="ok",
                                      cut_ms=cut, action=action, stable=chosen, score=ref["score"], prediction=play,
                                      resume_ms=row["resume_ms"], reference=collision(
                                          chosen, chosen in lengths, lengths, row["resume_ms"]), conflict=conflict)), file=out)
            if i % 200 == 0:
                out.flush()
                print(f"{i} checked", flush=True)
    a, b = totals.values()
    summary = dict(inputs=len(rows), lengths=lengths, nominated=nominated, stable=stable, speakers=len(speakers),
                   arms=totals, avoided=a["collision"] - b["collision"], lost=a["clear"] - b["clear"],
                   uniform_expected=b["played"] * a["collision"] / a["played"] if a["played"] else None)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "parent", "output"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    replay(args.root, args.parent, args.output)
