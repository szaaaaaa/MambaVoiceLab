"""Record two sample-aligned input channels for the loopback scorer."""

import argparse
import json
import math
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import soundfile as sf

from evaluation.asr.build_qwen3_corpus import sha256


def capture(device_index, duration, out):
    if device_index < 0 or not math.isfinite(duration) or duration <= 0:
        raise ValueError("An explicit input device and a positive recording duration are required")
    import sounddevice as sd

    device = sd.query_devices(device_index, "input")
    rate = round(device["default_samplerate"])
    if device["max_input_channels"] < 2:
        raise ValueError("Choose a single input device with two recording channels")
    if duration >= (2**32 - 4096) / (4 * rate):
        raise ValueError("Recording duration exceeds the PCM16 WAV size limit")
    frames = round(duration * rate)
    if frames < 1:
        raise ValueError("Recording duration is shorter than one sample")
    host_api = sd.query_hostapis(device["hostapi"])["name"]
    out.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(dir=out) as stage:
        wav = Path(stage) / "capture.wav"
        started = datetime.now(UTC).isoformat()
        with (
            sf.SoundFile(wav, "w", samplerate=rate, channels=2, subtype="PCM_16") as target,
            sd.RawInputStream(device=device_index, channels=2, samplerate=rate, dtype="int16") as stream,
        ):
            remaining = frames
            while remaining:
                count = min(remaining, rate // 10)
                pcm, overflow = stream.read(count)
                if overflow or len(pcm) != count * 4:
                    raise RuntimeError(f"Input lost samples at frame {frames - remaining}")
                target.buffer_write(pcm, dtype="int16")
                remaining -= count
        report = {
            "protocol": "voice-agent-two-channel-capture-v1",
            "audio": wav.name,
            "sha256": sha256(wav),
            "device_index": device_index,
            "device_name": device["name"],
            "host_api": host_api,
            "rate_hz": rate,
            "frames": frames,
            "started_at": started,
        }
        metadata = Path(stage) / "capture.json"
        metadata.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        wav.rename(out / wav.name)
        metadata.rename(out / metadata.name)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-device", type=int, required=True, help="Explicit two-channel input device index")
    parser.add_argument("--duration", type=float, required=True, help="Recording duration in seconds")
    parser.add_argument("--out", type=Path, required=True, help="New directory for the WAV and capture metadata")
    args = parser.parse_args()
    print(json.dumps(capture(args.input_device, args.duration, args.out)))
