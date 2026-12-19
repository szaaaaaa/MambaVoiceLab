"""Build a local listening sheet for all stable E16 v2 cues without changing scores."""

import argparse
import base64
import json
from pathlib import Path

import soundfile as sf

from evaluation.interruption import listener_review
from evaluation.interruption.listener_timing import RATE, SPM, frozen_clip, mix_audio
from evaluation.turn_taking.resume_probe import DIGEST, MANIFEST, sha256
from evaluation.turn_taking.resume_shadow import SOURCES


def versions(row, duration):
    # Illustrate one 20 ms frame of response time after onset. No real VAD is run.
    yield "quiet", 0
    yield "full", duration
    delay = row["resume_ms"]
    if delay is not None and delay + 20 < duration:
        yield "yield", delay + 20


def build(root, run, directory):
    manifest = json.loads((run / "manifest.json").read_text("utf8"))
    samples = run / "samples.jsonl"
    sample_key = (Path("outputs/research/E16") / run.name / samples.name).as_posix()
    if (manifest["status"] != "complete" or manifest["experiment"] != "E16" or manifest["version"] != 2
            or sha256(samples) != manifest["artifacts"][sample_key] or sha256(root / MANIFEST) != DIGEST):
        raise ValueError("Expected a verified E16 v2 run and the original training split")
    for path, expected in manifest["source"].items():
        if path.endswith(".wav") and sha256(Path(path)) != expected:
            raise ValueError(path)
    source = {r["sample_id"]: r for r in map(json.loads, (root / MANIFEST).read_text("utf8").splitlines())}
    clips = {kind: frozen_clip(name) for kind, name in SOURCES.items()}
    groups = []
    directory.mkdir(parents=True, exist_ok=False)
    for row in map(json.loads, samples.read_text("utf8").splitlines()):
        if row["arm"] != "listener" or not row["prediction"]:
            continue
        key, action = row["sample_id"], row["stable"]
        path = root / source[key]["wav"]
        if sha256(path) != source[key]["sha256"]:
            raise ValueError(key)
        user, rate = sf.read(path, dtype="int16")
        if rate != 16000 or user.ndim != 1:
            raise ValueError(key)
        options = []
        for arm, ms in versions(row, len(clips[action]) / SPM):
            event = dict(action=action if ms else None, start_ms=row["cut_ms"], played_ms=ms)
            audio = mix_audio(user, event, clips)
            wav = directory / f"{key}-{arm}.wav"
            sf.write(wav, audio, RATE, subtype="PCM_16")
            src = "data:audio/wav;base64," + base64.b64encode(wav.read_bytes()).decode()
            if all(v["src"] != src for v in options):
                options.append(dict(arm=arm, src=src))
        if len(options) < 2:
            raise ValueError(f"Missing contrast for {key}")
        groups.append(dict(run=run.name, id=key, versions=options))
    if not groups:
        raise ValueError("No stable cues")
    template = Path(listener_review.__file__).with_suffix(".html").read_text("utf8")
    credit = ("真人录音来自 Lovenia 等的 CAiRE/ASCEND 训练集。已重采样、调节音量并制作合成附和对照。"
              "录音及改编依 CC BY-SA 4.0 使用。<br>"
              "huggingface.co/datasets/CAiRE/ASCEND · creativecommons.org/licenses/by-sa/4.0/<br>")
    html = template.replace("合成语音 · ", credit).replace('"E15-"', '"E16-"')
    html = html.replace("/* E15_AUDIO */ []", json.dumps(groups).replace("<", r"\u003c"))
    if credit not in html or "data:audio/wav;base64," not in html:
        raise ValueError("Listening template changed")
    with (directory / "listen.html").open("x", encoding="utf8") as f:
        f.write(html)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "run", "directory"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    build(args.root, args.run, args.directory)
