"""E12 paired sentence retrieval. Fit the centering and linear map on the reference split only."""

import numpy as np

from evaluation import MINIMUM_BOOTSTRAP_CLUSTERS

SEED = 1217
RIDGE = 0.1
SHUFFLES = 200


def unit(x):
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(norm).all() or np.any(norm < 1e-12):
        raise ValueError("Unusable feature vector")
    return x / norm


def centered(x, n):
    if x.ndim != 2 or not 1 < n < len(x):
        raise ValueError("Expected disjoint fit and probe matrices")
    x = x.astype(np.float64)
    return unit(x - x[:n].mean(axis=0))


def ridge_weights(fit, queries):
    # Dual ridge, so the solve is only n_fit by n_fit. No test targets enter the solve.
    return np.linalg.solve(fit @ fit.T + RIDGE * np.eye(len(fit)), fit @ queries.T).T


def ranks(scores, truth):
    if not np.isfinite(scores).all():
        raise ValueError("Invalid similarity")
    correct = scores[np.arange(len(scores)), truth]
    # Count ties against the match. Row order must not earn a hit.
    return (scores >= correct[:, None]).sum(axis=1)


def paired_delta(before, after):
    """Resample sentence groups, keeping all voices of each sentence together."""
    if before.shape != after.shape or before.ndim != 2:
        raise ValueError("Expected paired voice by sentence matrices")
    d = after.astype(float) - before
    by_sentence = d.mean(axis=0)
    interval = None
    if len(by_sentence) >= MINIMUM_BOOTSTRAP_CLUSTERS:
        draws = np.random.default_rng(SEED).choice(by_sentence, (5000, len(by_sentence)))
        interval = np.percentile(100 * draws.mean(axis=1), [2.5, 97.5]).tolist()
    return dict(delta_pp=100 * d.mean(), ci95_pp=interval, fixed=int((d > 0).sum()), lost=int((d < 0).sum()))


def evaluate(rows, vectors):
    n = sum(r["split"] == "fit" for r in rows)
    gallery = list(dict.fromkeys(r["group_id"] for r in rows[n:]))
    k = len(gallery)
    if k < 2 or [r["group_id"] for r in rows[n:]] != gallery * 2:
        raise ValueError("Expected the same ordered gallery for both probe voices")
    for name, values in vectors.items():
        if len(values) != len(rows):
            raise ValueError(f"Wrong feature count for {name}")
        if name.startswith(("text_", "tts_")) and not np.array_equal(values[n : n + k], values[n + k :]):
            raise ValueError(f"Text reference changed across voices: {name}")
    if not np.array_equal(vectors["base_in"], vectors["rush_in"]):
        raise ValueError("Projector mismatch")
    z = {key: centered(v, n) for key, v in vectors.items()}
    rng = np.random.default_rng(SEED)
    swaps = np.array([rng.permutation(n) for _ in range(SHUFFLES)])
    keys = np.array([r["keyword"] for r in rows[n : n + k]])
    metrics, hits, samples = {}, {}, []

    def measure(arm, source, target, *, fit_on=None):
        # Text-only probes count once, even though the audio side has two voices.
        audio = not source.startswith("text_")
        queries = z[source][n:] if audio else z[source][n : n + k]
        targets = z[target][n : n + k]
        truth = np.tile(np.arange(k), len(queries) // k)
        if fit_on is None:
            scores = queries @ targets.T
            null = None
        else:
            weights = ridge_weights(z[fit_on][:n], queries)
            scores = unit(weights @ z[target][:n]) @ targets.T
            # The row norm is constant over the gallery, so normalization cannot change shuffled ranks.
            shuffled = weights @ (z[target][:n] @ targets.T)[swaps]
            null = np.array([(ranks(s, truth) == 1).sum() for s in shuffled])
        rank = ranks(scores, truth)
        correct = rank == 1
        hits[arm] = correct.reshape(-1, k)
        hard = []
        for i, j in enumerate(truth):
            row = rows[n + i]
            same = keys == keys[j]
            same_rank = None
            if same.sum() > 1:
                same_rank = int((scores[i, same] >= scores[i, j]).sum())
                hard.append(same_rank == 1)
            top = np.flatnonzero(scores[i] == scores[i].max())
            samples.append(
                dict(
                    sample_id=row["sample_id"] if audio else gallery[j],
                    group_id=gallery[j],
                    arm=arm,
                    repeat=1,
                    reference=gallery[j],
                    prediction=gallery[top[0]] if len(top) == 1 else None,
                    rank=int(rank[i]),
                    keyword_rank=same_rank,
                    speaker=row["speaker"] if audio else None,
                    matched_cosine=float(scores[i, j]),
                    status="ok",
                )
            )
        metrics[arm] = dict(
            hits=int(correct.sum()),
            total=len(correct),
            mrr=float(np.mean(1 / rank)),
            by_voice=hits[arm].sum(axis=1).tolist() if audio else None,
            same_keyword_hits=sum(hard),
            same_keyword_n=len(hard),
            shuffle_p95_hits=float(np.percentile(null, 95)) if null is not None else None,
        )

    # Each primary comparison changes only the residual, or only the cross-model map.
    measure("projector", "base_last", "text_last")
    measure("adapter", "rush_last", "text_last")
    measure("direct", "text_last", "tts_in")
    measure("mapped", "text_last", "tts_in", fit_on="text_last")
    measure("chain_base", "base_last", "tts_in", fit_on="text_last")
    measure("chain_rush", "rush_last", "tts_in", fit_on="text_last")
    # Prespecified localization controls. Never use these results to retune the primary arms.
    measure("asr_linear", "asr", "text_last", fit_on="asr")
    measure("projected_input", "base_in", "text_in")
    measure("projector_mid", "base_mid", "text_mid")
    measure("adapter_mid", "rush_mid", "text_mid")
    measure("lexical", "text_in", "tts_in", fit_on="text_in")
    measure("middle", "text_mid", "tts_in", fit_on="text_mid")
    measure("talker_mid", "text_last", "tts_mid", fit_on="text_last")
    measure("talker_last", "text_last", "tts_last", fit_on="text_last")
    measure("audio_fit", "rush_last", "tts_in", fit_on="rush_last")
    pairs = [("projector", "adapter"), ("direct", "mapped"), ("chain_base", "chain_rush")]
    differences = {b: dict(baseline=a, **paired_delta(hits[a], hits[b])) for a, b in pairs}
    return dict(arms=metrics, comparisons=differences, gallery_size=k, fit=n), samples
