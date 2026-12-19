"""Causal pause probe on local ASCEND train audio. Each prediction sees one prefix only."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import find_peaks

from evaluation.asr.build_qwen3_corpus import sha256
from evaluation.end_to_end.build_controlled_corpus import HOP, RATE, voiced_blocks

MANIFEST = Path("data/splits/ascend-alignment-v1/train.jsonl")
DIGEST = "23bb314633b6bacbc4f024246e9b829beae7853dd083805e7383a816bc61b8b1"


def pause(pcm):
    """First eligible 180 ms decision and subsequent energy label, in 10 ms blocks."""
    n = len(pcm) // HOP
    if n < 218:
        return None
    voiced = np.zeros(n, dtype=bool)
    voiced[voiced_blocks(pcm[:n * HOP])] = True
    on = np.flatnonzero(voiced)
    if not len(on):
        return None
    for end in on[np.diff(on, append=n) >= 19] + 1:
        if end - on[0] < 200 or voiced[end - 5:end].sum() < 3:
            continue
        cut = int(end + 18)
        future = voiced[cut:cut + 34]
        if len(future) != 34:
            return cut, None
        runs = np.flatnonzero(future[:-2] & future[1:-1] & future[2:])
        return cut, int(runs[0]) if len(runs) else 32
    return None


def inputs(root):
    manifest = root / MANIFEST
    if sha256(manifest) != DIGEST:
        raise ValueError("Unexpected source split")
    seen = set()
    for line in manifest.read_text(encoding="utf8").splitlines():
        row = json.loads(line)
        path = root / row["wav"]
        if (row["source_split"] != "train" or row["split"] != "train" or row["sha256"] in seen
                or sha256(path) != row["sha256"]):
            raise ValueError(row["sample_id"])
        seen.add(row["sha256"])
        pcm, rate = sf.read(path, dtype="int16")
        if rate != RATE or pcm.ndim != 1 or len(pcm) != row["samples"] or sf.info(path).subtype != "PCM_16":
            raise ValueError(row["sample_id"])
        yield row, pcm


def inventory(root):
    selected, missing = [], 0
    for row, pcm in inputs(root):
        point = pause(pcm)
        if point is None:
            continue
        cut, delay = point
        if delay is None:
            missing += 1
            continue
        selected.append(dict(sample_id=row["sample_id"], group_id=row["speaker_id"], session=row["session_id"],
                             sha256=row["sha256"], cut_ms=cut * 10))
    return selected, missing


ARMS = {"A": (), "B": ("level",), "C": ("level", "tempo"), "D": ("level", "tempo", "pitch"),
        "E": ("level", "tempo", "pitch", "words"), "B_pitch": ("level", "pitch"),
        "B_words": ("level", "words")}


def pitch_hz(frame):
    x = frame.astype(float) - frame.mean()
    energy = np.r_[0., np.cumsum(x * x)]
    if energy[-1] < len(x) * 10 ** -4.5:
        return 0.
    lags = np.arange(RATE // 400, RATE // 70 + 1)
    corr = np.correlate(x, x, mode="full")[len(x) - 1 + lags]
    norm = np.sqrt(energy[len(x) - lags] * (energy[-1] - energy[lags]))
    scores = corr / np.maximum(norm, 1e-12)
    # Prefer the shortest near-equal period over its integer multiples.
    best = scores.max()
    if best < .5:
        return 0.
    return float(RATE / lags[np.flatnonzero(scores >= best - 1e-5)[0]])


def acoustic(prefix):
    # Exclude the common 180 ms quiet interval. No normalization on the full file.
    audio = prefix[-218 * HOP:-18 * HOP].astype(float) / 32768
    if len(audio) != 2 * RATE:
        raise ValueError("Need two seconds before the pause")
    power = np.mean(audio.reshape(-1, HOP) ** 2, axis=1)
    envelope = np.convolve(power, np.ones(5) / 5, mode="same")
    peaks, _ = find_peaks(10 * np.log10(envelope + 1e-12), height=-45, prominence=6, distance=10)
    levels = 10 * np.log10(power[-80:].reshape(4, 20).mean(axis=1) + 1e-12)
    blocks = audio[-80 * HOP:].reshape(4, 20 * HOP)
    pitch = []
    for block in blocks:
        hz = np.array([pitch_hz(block[i:i + 4 * HOP]) for i in range(0, 17 * HOP, HOP)])
        voiced = hz[hz > 0]
        pitch.extend([float(np.median(voiced)) if len(voiced) else 0., len(voiced) / len(hz)])
    return {"level": levels.tolist(), "tempo": [len(peaks), int(2 * (peaks >= 100).sum() - len(peaks))],
            "pitch": pitch}


def keywords(text):
    text = re.sub(r"[\s。！？，、,.?!…]+$", "", text.lower())
    return [int(text.endswith(("然后", "就是", "但是", "因为", "所以", "如果", "或者", "比如说", "接下来"))
                or bool(re.search(r"\b(and|but|or|because|if|then)$", text))),
            int(text.endswith(("嗯", "呃", "那个")) or bool(re.search(r"\b(um|uh)$", text))),
            int(text.endswith(("吗", "呢", "么")))]


def extract(root, recognizer):
    for row, pcm in inputs(root):
        point = pause(pcm)
        if point is None or point[1] is None:
            continue
        cut, delay = point
        prefix = pcm[:cut * HOP].copy()
        stream = recognizer.create_stream()
        stream.accept_waveform(RATE, prefix.astype(np.float32) / 32768)
        recognizer.decode_stream(stream)
        text = stream.result.text.strip()
        yield dict(sample_id=row["sample_id"], group_id=row["speaker_id"], session=row["session_id"],
                   sha256=row["sha256"], cut_ms=cut * 10, resume_ms=delay * 10 if delay < 32 else None,
                   empty=not text, words=keywords(text), **acoustic(prefix))


def predict(rows):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import LeaveOneGroupOut
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    y = np.array([r["resume_ms"] is not None for r in rows])
    groups = np.array([r["group_id"] for r in rows])
    scores = {}
    for name, fields in ARMS.items():
        if not fields:
            scores[name] = np.full(len(rows), 0.5)
            continue
        x = np.array([[v for field in fields for v in r[field]] for r in rows])
        p = np.full(len(rows), np.nan)
        for train, test in LeaveOneGroupOut().split(x, y, groups):
            if np.intersect1d(groups[train], groups[test]).size:
                raise ValueError("Speaker overlap")
            model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
            model.fit(x[train], y[train])
            p[test] = model.predict_proba(x[test])[:, 1]
        if not np.isfinite(p).all():
            raise ValueError("Invalid out-of-fold score")
        scores[name] = p
    return y, groups, scores


def summarize(y, groups, scores):
    from sklearn.metrics import roc_auc_score

    speakers = np.unique(groups)
    valid = [int(g) for g in speakers if np.unique(y[groups == g]).size == 2]
    if not valid:
        raise ValueError("No speaker with both outcomes")
    # Rank within a held-out speaker. Ties keep the frozen manifest order.
    def half(p):
        idx = []
        for g in speakers:
            ids = np.flatnonzero(groups == g)
            idx.extend(ids[np.argsort(p[ids], kind="stable")[:len(ids) // 2]])
        return np.array(idx)

    auc = {arm: np.array([roc_auc_score(y[groups == g], p[groups == g]) for g in valid])
           for arm, p in scores.items()}
    draws = np.random.default_rng(1218).integers(len(valid), size=(5000, len(valid)))

    def change(a, b):
        diff = auc[a] - auc[b]
        ci = np.quantile(diff[draws].mean(axis=1), [.025, .975]).tolist() if len(valid) >= 10 else None
        return dict(delta=float(diff.mean()), ci=ci, better=int((diff > 0).sum()), worse=int((diff < 0).sum()))

    results = {}
    for arm, p in scores.items():
        idx = half(p)
        calls = p >= .5
        baseline = scores["B"] >= .5
        results[arm] = dict(auc=float(auc[arm].mean()), speaker_auc=dict(zip(valid, auc[arm].tolist(), strict=True)),
                            hits=int((calls & y).sum()), false_alarms=int((calls & ~y).sum()),
                            corrected=int(((calls == y) & (baseline != y)).sum()),
                            regressed=int(((calls != y) & (baseline == y)).sum()),
                            released=len(idx), collisions=int(y[idx].sum()), risk=float(y[idx].mean()),
                            vs_energy=change(arm, "B"))
    e, b = results["E"], results["B"]
    passed = (len(valid) >= 10 and min(y.sum(), (~y).sum()) >= 50 and e["vs_energy"]["delta"] >= .03
              and e["vs_energy"]["ci"][0] > 0 and e["risk"] <= b["risk"])
    return dict(n=len(y), positive=int(y.sum()), negative=int((~y).sum()), speakers=len(speakers),
                valid_speakers=valid, results=results, passed=bool(passed), tempo=change("C", "B"),
                pitch=change("D", "C"), lexical=change("E", "D"))


def main():
    import argparse

    import sherpa_onnx

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Workspace with frozen ASCEND train WAVs and SenseVoice")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    model = args.root / "models/asr/onnx/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
    engine = sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=str(model / "model.int8.onnx"), tokens=str(model / "tokens.txt"), num_threads=4,
        provider="cpu", language="auto", use_itn=True,
    )
    rows = []
    with (args.output / "features.jsonl").open("x", encoding="utf8") as out:
        for row in extract(args.root, engine):
            rows.append(row)
            print(json.dumps(row), file=out)
            if len(rows) % 100 == 0:
                out.flush()
                print(f"{len(rows)} prefixes decoded", flush=True)
    y, groups, scores = predict(rows)
    report = summarize(y, groups, scores)
    report["empty_asr"] = sum(r["empty"] for r in rows)
    report["words_seen"] = np.sum([r["words"] for r in rows], axis=0).tolist()
    with (args.output / "samples.jsonl").open("x", encoding="utf8") as out:
        for arm, p in scores.items():
            for r, score in zip(rows, p, strict=True):
                print(json.dumps(dict(sample_id=r["sample_id"], group_id=r["group_id"], arm=arm, repeat=1,
                                      cut_ms=r["cut_ms"], reference=r["resume_ms"] is not None,
                                      prediction=bool(score >= .5), score=float(score), status="ok")), file=out)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
