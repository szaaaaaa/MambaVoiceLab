"""Measure the production microphone echo gate on reproducible PCM mixes."""

import argparse
import json
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from evaluation.asr.build_qwen3_corpus import sha256
from evaluation.interruption.metrics import compute_erle_db
from inference.audio_io import LocalAudioDaemon

RATE = 16000
FRAME = 320
ECHO_TAPS = ((192, 0.25), (560, 0.12))


def read_mono(path):
    wave, sr = sf.read(path, dtype="float32", always_2d=True)
    mono = wave.mean(axis=1)
    if sr != RATE:
        common = gcd(RATE, sr)
        mono = resample_poly(mono, RATE // common, sr // common)
    return mono


def rms(wave):
    return float(np.sqrt(np.mean(wave**2)))


def replay(far, near, aec_enabled, frontend="legacy"):
    daemon = LocalAudioDaemon(output_sample_rate=RATE, aec_enabled=aec_enabled, headless=True)
    daemon.set_audio_frontend(frontend)
    speaker = np.pad(np.round(np.clip(far * 32768, -32768, 32767)).astype(np.int16), (0, FRAME))
    daemon.enqueue_tts_pcm24k(
        speaker,
        turn_id="echo",
        generation_id="echo-output",
        generation_tag=1,
        char_start=0,
        char_end=1,
        sample_rate=RATE,
    )
    reference = speaker[: len(far)].astype(np.float32) / 32768
    echo = sum(np.pad(reference[:-delay], (delay, 0)) * gain for delay, gain in ECHO_TAPS)
    mic = echo + near
    residual = np.empty_like(mic)
    for start in range(0, len(far), FRAME):
        stop = start + FRAME
        daemon.drain_software_output(FRAME)
        residual[start:stop] = daemon._apply_aec_attenuation(mic[start:stop])
    return echo, residual


def measure(far, near, frontend="legacy"):
    count = min(len(far), len(near)) // FRAME * FRAME
    if count < RATE or min(rms(far[:count]), rms(near[:count])) < 1e-5:
        raise ValueError("Need at least one second of non-silent signals")
    far = far[:count] / rms(far[:count]) * 0.08
    near = near[:count] / rms(near[:count]) * 0.08
    result = {}
    for enabled in (False, True):
        echo, residual = replay(far, np.zeros_like(near), enabled, frontend)
        doubletalk = {}
        for level_db in (-20, 0):
            target = near * 10 ** (level_db / 20)
            _, output = replay(far, target, enabled, frontend)
            active = np.abs(target) >= max(1e-5, rms(target) * 0.25)
            doubletalk[str(level_db)] = {
                "near_end_signal_to_error_db": compute_erle_db(target[active], (output - target)[active]),
                "near_end_active_samples": int(active.sum()),
            }
        result["on" if enabled else "off"] = {
            "echo_only_erle_db": compute_erle_db(echo, residual),
            "doubletalk": doubletalk,
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--far", type=Path, required=True)
    parser.add_argument("--near", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frontend", choices=("legacy", "webrtc"), default="legacy")
    args = parser.parse_args()
    scores = measure(read_mono(args.far), read_mono(args.near), args.frontend)
    report = {
        "protocol": "software-echo-gate-fir-v1",
        "frontend": args.frontend,
        "rate_hz": RATE,
        "echo_taps_delay_samples_and_gain": ECHO_TAPS,
        "far_sha256": sha256(args.far),
        "near_sha256": sha256(args.near),
        "aec": scores,
    }
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    print(json.dumps(scores))
