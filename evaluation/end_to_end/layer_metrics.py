"""E13 paired retrieval. Select on A only and confirm a locked layer on B."""

import numpy as np

from evaluation.end_to_end.alignment_metrics import SEED, SHUFFLES, centered, paired_delta, ranks, ridge_weights, unit

FIT, SIZE, WIDTH = 100, 24, 1024


def _validate(rows, features, tts, voices):
    n = FIT + voices * SIZE
    if len(rows) != n or features.shape != (n, 3, 25, WIDTH) or tts.shape != (n, WIDTH):
        raise ValueError("Missing samples or unexpected E13 feature shape")
    if not np.isfinite(features).all() or not np.isfinite(tts).all():
        raise ValueError("Non-finite E13 features")
    if (
        len({r["sample_id"] for r in rows}) != n
        or len({r["text"].strip().casefold() for r in rows[: FIT + SIZE]}) != FIT + SIZE
    ):
        raise ValueError("Duplicate sample or overlapping fit and gallery texts")
    gallery = [(r["group_id"], r["text"]) for r in rows[FIT : FIT + SIZE]]
    speakers = [r["speaker"] for r in rows[FIT::SIZE]]
    if len(set(speakers)) != voices or len({g for g, _ in gallery}) != SIZE:
        raise ValueError("Repeated speaker or gallery ID")
    for i, speaker in enumerate(speakers):
        start = FIT + i * SIZE
        block = slice(start, start + SIZE)
        if [(r["group_id"], r["text"], r["speaker"]) for r in rows[block]] != [(g, t, speaker) for g, t in gallery]:
            raise ValueError("Probe speaker or gallery order changed")
        for target in (features[:, 0], tts):
            if not np.array_equal(target[block], target[FIT : FIT + SIZE]):
                raise ValueError("Text target changed across voices")
    return speakers


def evaluate(rows, features, tts, candidate=None):
    confirm = candidate is not None
    if confirm and (type(candidate) is not int or not 1 <= candidate <= 24):
        raise ValueError("Expected a locked layer from 1 to 24")
    speakers = _validate(rows, features, tts, 4 if confirm else 2)
    probes = rows[FIT:]
    truth = np.tile(np.arange(SIZE), len(speakers))
    targets = centered(tts, FIT)
    arms, hits, samples = {}, {}, []
    rng = np.random.default_rng(SEED)
    swaps = np.array([rng.permutation(FIT) for _ in range(SHUFFLES)]) if confirm else None

    def measure(arm, source, target, fit=None):
        x, y = source[FIT:], target[FIT : FIT + SIZE]
        null = None
        if fit is not None:
            weights = ridge_weights(fit[:FIT], x)
            x = unit(weights @ target[:FIT])
            if swaps is not None and arm.endswith("_audio_fit"):
                shuffled = weights @ (target[:FIT] @ y.T)[swaps]
                null = float(np.percentile([(ranks(s, truth) == 1).sum() for s in shuffled], 95))
        scores = x @ y.T
        rank = ranks(scores, truth)
        hits[arm] = (rank == 1).reshape(len(speakers), SIZE)
        arms[arm] = dict(
            hits=int(hits[arm].sum()),
            total=len(probes),
            by_voice=hits[arm].sum(axis=1).tolist(),
            mrr=float(np.mean(1 / rank)),
            shuffle_p95_hits=null,
        )
        for i, row in enumerate(probes):
            top = np.flatnonzero(scores[i] == scores[i].max())
            samples.append(
                dict(
                    sample_id=row["sample_id"],
                    group_id=row["group_id"],
                    speaker=row["speaker"],
                    arm=arm,
                    repeat=1,
                    reference=row["group_id"],
                    prediction=probes[top[0]]["group_id"] if len(top) == 1 else None,
                    rank=int(rank[i]),
                    matched_cosine=float(scores[i, truth[i]]),
                    status="ok",
                )
            )

    layers = dict.fromkeys((12, 24, "final", candidate)) if confirm else [*range(1, 25), "final"]
    for layer in layers:
        index = 24 if layer == "final" else layer - 1
        text, base, rush = (centered(features[:, branch, index], FIT) for branch in range(3))
        measure(f"{layer}_audio_fit", rush, targets, rush)
        measure(f"{layer}_text_fit", rush, targets, text)
        measure(f"{layer}_base_fit", base, targets, base)
        measure(f"{layer}_projector", base, text)
        measure(f"{layer}_adapter", rush, text)

    def priority(depth):
        arm = arms[f"{depth}_audio_fit"]
        return min(arm["by_voice"]), arm["hits"], arm["mrr"], -depth

    if not confirm:
        candidate = max(range(1, 25), key=priority)
    baseline = "final_audio_fit"
    comparisons = {}
    for depth in dict.fromkeys((12, 24, candidate)):
        key = f"{depth}_audio_fit"
        comparisons[key] = dict(baseline=baseline, **paired_delta(hits[baseline], hits[key]))

    decision = "筛选"
    if confirm:
        key = f"{candidate}_audio_fit"
        old, new = arms[baseline], arms[key]
        low, high = comparisons[key]["ci95_pp"]
        if high < 0:
            decision = "退化"
        elif (
            new["hits"] - old["hits"] >= 12
            and all(b >= a for a, b in zip(old["by_voice"], new["by_voice"], strict=True))
            and low > 0
            and new["hits"] > new["shuffle_p95_hits"]
        ):
            decision = "保留"
        else:
            decision = "证据不足"
    expected = len(probes) * len(layers) * 5
    if len(samples) != expected or len({(s["sample_id"], s["arm"], s["repeat"]) for s in samples}) != expected:
        raise ValueError("Missing or duplicate prediction")
    return dict(
        candidate=candidate,
        speakers=speakers,
        fit=FIT,
        groups=SIZE,
        counts=dict(planned=expected, actual=len(samples), valid=len(samples), failed=0),
        arms=arms,
        comparisons=comparisons,
        decision=decision,
    ), samples
