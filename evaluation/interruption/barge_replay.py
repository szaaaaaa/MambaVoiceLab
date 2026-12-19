"""E19: paired partial/final barge-in decisions on fixed HumDial speech boundaries."""

import argparse
import json
import os
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

from evaluation.asr.build_qwen3_corpus import sha256
from evaluation.interruption.metrics import evaluate_interruption
from inference.asr.nemotron_streaming import SENSEVOICE_ONNX_DIR_NAME, NemotronStreamingASR

MANIFESTS = {
    "voice-agent-system-70-zh-v1": "3d624d2b01fb55af673b861846b58fec35e1cdba3354875790fdc59c91b088b4",
    "humdial-cn-regression-v1": "ec5d11e7504b3a72b881476b72e590f063549aa305fffde8bd4a969d7e233172",
}
ARMS = ("final", "partial", "reference")
KEEP = "keep_playing"


def cases(root):
    seen = {}
    seen_paths = set()
    for name, digest in MANIFESTS.items():
        folder = root / "data/eval_sets/system" / name
        path = folder / "manifest.jsonl"
        if sha256(path) != digest:
            raise ValueError("Unexpected regression manifest")
        for r in map(json.loads, path.read_text("utf8").splitlines()):
            key = r["sample_id"]
            if r["split"] != "regression" or not key.startswith("humdial-cn-"):
                continue
            identity = tuple(r[k] for k in ("action", "reference", "speech_start_sample", "speech_end_sample", "sha256"))
            if seen.setdefault(key, identity) != identity:
                raise ValueError(f"Conflicting references for {key}")
            if r["action"] == "wait_then_respond" or key in seen_paths:
                continue
            audio = (folder / r["audio"]).resolve()
            if not audio.is_relative_to(folder.resolve()) or sha256(audio) != r["sha256"]:
                raise ValueError(key)
            info = sf.info(audio)
            if (info.samplerate, info.channels, info.subtype) != (16000, 1, "PCM_16"):
                raise ValueError(key)
            if not 0 <= r["speech_start_sample"] < r["speech_end_sample"] <= info.frames:
                raise ValueError(key)
            seen_paths.add(key)
            yield r, audio


def decode(asr, pcm, start, end):
    """Use the annotated boundaries only to drive speech-frame state."""
    if not 0 <= start < end <= len(pcm):
        raise ValueError("Invalid speech range")
    prior = np.pad(pcm[:start], (1600 + (-start % 320), 0))
    voice = np.pad(pcm[start:end], (0, -(end - start) % 320))
    session = "fixed"
    asr.reset_state(session)
    for frame in prior.reshape(-1, 320):
        asr.process_chunk(session, frame, is_speech=False, realtime=True, extract_features=False)
    asr.begin_realtime_utterance(session)
    frames = np.pad(voice, (0, 9600)).reshape(-1, 320)
    duration = len(voice) // 16
    updates = []
    for i, frame in enumerate(frames):
        at = (i + 1) * 20
        step = asr.process_chunk(session, frame, is_speech=True, realtime=True, extract_features=False,
                                 speech_frame=at <= duration)
        if step.partial_text and step.partial_stability is not None:
            updates.append(dict(text=step.partial_text, at=at, speech=min(at, duration) - 20))
    final = asr.finalize_utterance(session).partial_text
    return dict(updates=updates, final=final, end=duration + 600, duration=duration - 20)


def decisions(batch, *, playback_rules=False):
    for x in batch:
        if any(not 0 < u["at"] <= x["end"] or u["speech"] > u["at"] for u in x["updates"]):
            raise ValueError("Invalid update time")
    command = ["node", str(Path(__file__).with_suffix(".mjs"))]
    if playback_rules:
        command.append("--playback-rules")
    result = subprocess.run(command, check=True,
                            input=json.dumps(batch), encoding="utf8", stdout=subprocess.PIPE)
    return json.loads(result.stdout)


def summarize(rows):
    result = {}
    for arm in ARMS:
        items = [r for r in rows if r["arm"] == arm]
        labels = ["backchannel" if r["reference"] == KEEP else "interruption" for r in items]
        metrics = evaluate_interruption(labels, [r["prediction"] != KEEP for r in items])
        counts = Counter((r["reference"], r["prediction"]) for r in items)
        result[arm] = dict(recall=metrics.interruption_recall, false_cancel=metrics.backchannel_false_cancel_rate,
                           exact=sum(r["reference"] == r["prediction"] for r in items),
                           confusion={a: dict((b, n) for (k, b), n in counts.items() if k == a)
                                      for a in sorted(set(r["reference"] for r in items))})
    base = [r for r in rows if r["arm"] == "final"]
    early = [r for r in rows if r["arm"] == "partial"]
    both = [(a["at"], b["at"]) for a, b in zip(base, early, strict=True)
            if a["reference"] != KEEP and a["at"] is not None and b["at"] is not None]
    result["shared"] = len(both)
    result["shared_p50_p95"] = np.percentile(both, [50, 95], axis=0).tolist() if both else None
    result["before_final"] = sum(r["reference"] != KEEP and r["at"] is not None and r["at"] < r["end"]
                                 for r in early)
    return result


def run(root, output):
    output.mkdir(parents=True, exist_ok=False)
    data = list(cases(root))
    if len(data) != 26 or len({r["sha256"] for r, _ in data}) != 26:
        raise ValueError("Incomplete or repeated audio")
    os.environ.update(VOICE_AGENT_LOAD_HEAVY_MODELS="0", VOICE_AGENT_ASR_LANGUAGE="zh",
                      VOICE_AGENT_SENSEVOICE_INT8="1", VOICE_AGENT_SENSEVOICE_LANGUAGE="",
                      VOICE_AGENT_ASR_SIMPLIFIED_ZH="1")
    model = root / "models/asr/onnx" / SENSEVOICE_ONNX_DIR_NAME
    if sha256(model / "model.int8.onnx") != "c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51":
        raise ValueError("Unexpected ASR model")
    if sha256(model / "tokens.txt") != "f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc":
        raise ValueError("Unexpected ASR tokens")
    asr = NemotronStreamingASR(asr_engine="sensevoice", device="cpu", language="zh")
    asr._load_sensevoice_onnx(model)
    if asr._sensevoice_zh is None or not asr.active_backend.startswith("sherpa-onnx:"):
        raise RuntimeError("Expected SenseVoice with Mandarin retry")
    batch = []
    with (output / "traces.jsonl").open("x", encoding="utf8") as log:
        for r, audio in data:
            pcm, _ = sf.read(audio, dtype="int16")
            trace = decode(asr, pcm, r["speech_start_sample"], r["speech_end_sample"])
            batch.append(trace)
            print(json.dumps(dict(sample_id=r["sample_id"], **trace)), file=log, flush=True)
    reference = [dict(t, final=r["reference"], updates=[]) for t, (r, _) in zip(batch, data, strict=True)]
    observed, oracle = decisions(batch), decisions(reference)
    rows = []
    for (r, _), trace, pred, ref in zip(data, batch, observed, oracle, strict=True):
        pred["reference"] = ref["final"]
        for arm in ARMS:
            outcome = pred[arm]
            rows.append(dict(sample_id=r["sample_id"], group_id=r["session_id"], arm=arm, repeat=1,
                             status="ok", reference=r["action"], prediction=outcome["action"], at=outcome["at"],
                             source=outcome["source"], end=trace["end"], sha256=r["sha256"]))
    with (output / "samples.jsonl").open("x", encoding="utf8") as f:
        for row in rows:
            print(json.dumps(row), file=f)
    summary = summarize(rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.root, args.output)
