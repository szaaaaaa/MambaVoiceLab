"""Offline Qwen3-ASR backend check and controlled pause probe. No audio devices."""

import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from evaluation.asr.build_qwen3_corpus import TECHNICAL_CORPUS, read_rows, verify
from evaluation.asr.compare_asr_models import normalize
from evaluation.asr.metrics import evaluate_asr_predictions
from evaluation.asr.qwen3_benchmark import keyword_hit
from inference.asr.nemotron_streaming import normalize_asr_text
from inference.asr.qwen_gguf import QwenGGUF
from inference.model_hub import MODELS_ROOT, configure_local_model_caches

REVISION = "5eb144179a02acc5e5ba31e748d22b0cf3e303b0"
SNAPSHOT = MODELS_ROOT / "hf_cache/hub/models--Qwen--Qwen3-ASR-0.6B/snapshots" / REVISION
RATE = 16000


def pause_pair(pcm: np.ndarray, *, pad: bool = True) -> list[np.ndarray]:
    """Same source cut and same 320 ms after resumption. Never include later samples."""
    if pcm.ndim != 1 or pcm.size < (15360 if pad else 34560):
        raise ValueError("Insufficient mono speech for the fixed context")
    mid = pcm.size // 2
    # Move 600 ms of zeros between the left pad and the gap. Even total energy is matched.
    before, after = pcm[mid - 7680:mid], pcm[mid:mid + 5120]
    if not np.any(before) or not np.any(after):
        raise ValueError("Missing signal on one side of the cut")
    # In the transfer control replace the leading zeros with earlier speech from the same clip.
    prefix = np.zeros(9600, dtype=pcm.dtype) if pad else pcm[mid - 17280:mid - 7680]
    return [np.concatenate((prefix[:12800 - gap], before, np.zeros(gap, dtype=pcm.dtype), after))
            for gap in (3200, 12800)]


def probe_scores(features: np.ndarray, train_pairs: int, *, group_size: int = 1) -> dict:
    """Fit two centroids on paired examples, with a fixed balanced label-swap control."""
    if features.ndim != 3 or features.shape[1] != 2 or not 0 < train_pairs < len(features) or train_pairs % 2:
        raise ValueError("Expected short/long pairs with even training count and separate evaluation pairs")
    train, test = features[:train_pairs], features[train_pairs:]

    def correct(x):
        centers = x.mean(axis=0)
        distances = np.linalg.norm(test[:, :, None, :] - centers, axis=-1)
        return distances.argmin(axis=2) == np.arange(2)

    swapped = train.copy()
    swapped[::2] = train[::2, ::-1]
    # Keep both durations and all voices for a given sentence together when resampling.
    groups = correct(train).reshape(-1, group_size * 2).mean(axis=1)
    draws = np.random.default_rng(1215).choice(groups, size=(2000, len(groups)))
    return {"accuracy": float(groups.mean()), "swapped": float(correct(swapped).mean()),
            "sentence_ci95": np.percentile(draws.mean(axis=1), [2.5, 97.5]).tolist()}


def compare_decoder(rows, audio, decode):
    decode(audio[0])
    hypotheses, times = [], []
    for pcm in audio:
        start = time.perf_counter()
        hypotheses.append(normalize_asr_text(decode(pcm), language="zh"))
        times.append(time.perf_counter() - start)
    refs = [r["text"] for r in rows]
    metrics = evaluate_asr_predictions(
        list(map(normalize, refs)), list(map(normalize, hypotheses)),
        audio_durations_s=[len(x) / RATE for x in audio], compute_times_s=times,
    )
    hits = [keyword_hit(dict(row, hypothesis=h)) for row, h in zip(rows, hypotheses, strict=True)]
    return dict(asdict(metrics), keyword_recall=sum(hits) / len(hits), hypotheses=hypotheses)


@torch.inference_mode()
def run():
    configure_local_model_caches()
    from qwen_asr import Qwen3ASRModel

    rows = read_rows(TECHNICAL_CORPUS / "manifest.jsonl")
    verify(TECHNICAL_CORPUS, rows, technical=True)
    train = [r for r in rows[:30] if r["speaker"] == "Vivian"]
    test = [r for r in rows[30:] if r["speaker"] in ("Ryan", "Uncle_Fu")]
    if {r["text"] for r in train} & {r["text"] for r in test}:
        raise ValueError("Repeated sentence across splits")
    audio = [sf.read(TECHNICAL_CORPUS / r["wav"], dtype="int16")[0] for r in train + test]
    original = audio[:len(train)]
    worker = QwenGGUF("Vulkan0", "zh")
    try:
        gguf = compare_decoder(train, original, lambda x: worker.submit(x.tobytes(), "").result())
    finally:
        worker.close()
    model = Qwen3ASRModel.from_pretrained(
        str(SNAPSHOT), local_files_only=True, dtype=torch.bfloat16, device_map="cuda:0", max_new_tokens=128,
    )
    model.model.eval()
    bf16 = compare_decoder(train, original, lambda x: model.transcribe(
        audio=(x.astype(np.float32) / 32768, RATE), language="Chinese",
    )[0].text)
    print("Transcription comparison complete", gguf["cer"], bf16["cer"], flush=True)
    encoder = model.model.thinker.audio_tower
    captures = []

    def capture(module, args, output):
        if output[0].shape[0] != shape[0]:
            raise ValueError("Unexpected encoder time axis")
        captures.append(output[0][-3:].float().mean(0))

    def encode(pcm):
        mel = model.processor.feature_extractor(
            pcm, sampling_rate=RATE, padding=True, return_tensors="pt",
        ).input_features[0].to(device="cuda", dtype=torch.bfloat16)
        return encoder(mel, feature_lens=torch.tensor([mel.shape[-1]], device="cuda")).last_hidden_state

    pairs = [pause_pair(x.astype(np.float32) / 32768) for x in audio]
    pairs.extend(pause_pair(x.astype(np.float32) / 32768, pad=False) for x in audio[len(train):])
    sample = pairs[0][0]
    shape = list(encode(sample).shape)
    torch.cuda.synchronize()
    times = {"encoder_ms": [], "with_probe_ms": []}
    vectors, rms = [], []
    # Warm each path, then alternate measurement order across the paired inputs.
    for i, pcm in enumerate([sample, *(x for pair in pairs for x in pair)]):
        if i:
            rms.append(np.sqrt(np.mean(pcm.reshape(-1, 320) ** 2, axis=1)))
        for probe in (bool(i % 2), not bool(i % 2)):
            captures.clear()
            handles = [layer.register_forward_hook(capture) for layer in encoder.layers] if probe else []
            try:
                start = time.perf_counter()
                projected = encode(pcm)
                if probe:
                    if len(captures) != len(encoder.layers):
                        raise ValueError("Missing encoder activations")
                    values = torch.stack(captures).cpu().numpy()
                    if i:
                        vectors.append(values)
                torch.cuda.synchronize()
                if i:
                    times["with_probe_ms" if probe else "encoder_ms"].append((time.perf_counter() - start) * 1000)
                if list(projected.shape) != shape:
                    raise ValueError("Unexpected time axis")
            finally:
                for handle in handles:
                    handle.remove()
    def score(x):
        x = x.reshape(len(pairs), 2, -1)
        padded = probe_scores(x[:len(audio)], len(train), group_size=2)
        transfer = probe_scores(np.concatenate((x[:len(train)], x[len(audio):])), len(train), group_size=2)
        return dict(padded, transfer=transfer)

    layers = np.stack(vectors)
    scores = {str(i + 1): score(x) for i, x in enumerate(layers.transpose(1, 0, 2))}
    return dict(
        revision=REVISION, gguf=gguf, bf16=bf16, train=[r["id"] for r in train], validation=[r["id"] for r in test],
        layer_shape=[shape[0], layers.shape[-1]], projected_shape=shape, layers=scores,
        rms=score(np.array(rms)), tail_rms=score(np.array(rms)[:, -16:]),
        # Diagnostic upper bound given the known resumption time, not an online decision.
        gap_rms=score(np.array(rms)[:, -56:-16]),
        p50_p95={k: np.percentile(v, [50, 95]).round(2).tolist() for k, v in times.items()},
        peak_torch_mib=round(torch.cuda.max_memory_allocated() / 2**20),
    )


if __name__ == "__main__":
    out = Path("outputs/qwen-pause-probe.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(run(), ensure_ascii=False, indent=2), encoding="utf-8")
