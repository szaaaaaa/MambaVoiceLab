"""E15: replay frozen partials at frame end, independently of the scoring labels."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from inference.turn_adapter.listener import Listener, choose_cue

ROOT = Path("data/eval_sets/system/runs/listener-timing")
TRACE = Path("outputs/listener-timing/trial2-play.json")
GAPS = (0, 120, 180, 240, 320, 400, 500)
SCENES = ("budget", "product", "narrative", "correct", "quoted", "repair", "late_repair")
ARMS = ("wait", "early")
RATE = 24000
SPM = RATE // 1000


def source(name):
    pcm, rate = sf.read(ROOT / "trial1" / f"{name}-source.wav", dtype="int16")
    if rate != 16000 or pcm.ndim != 1 or len(pcm) % 320:
        raise ValueError(f"{name}: expected complete 20 ms mono frames")
    quiet = ~np.any(pcm.reshape(-1, 320), axis=1)
    gaps = np.flatnonzero(np.convolve(quiet, np.ones(25), mode="valid") == 25)
    if len(gaps) != 1 or gaps[0] == 0 or gaps[0] + 25 >= len(quiet):
        raise ValueError(f"{name}: expected one internal 500 ms gap")
    i = int(gaps[0]) * 320
    return pcm[:i], pcm[i + 8000:]


def frozen_clip(name):
    # In trial2 left = user + 0.2 * cue, right = 0.25 * user + cue, with one shared gain.
    mix, rate = sf.read(ROOT / "trial2" / f"{name}.wav")
    if rate != RATE or mix.ndim != 2 or mix.shape[1] != 2:
        raise ValueError(f"{name}: expected trial2 stereo")
    cue = mix[:, 1] - 0.25 * mix[:, 0]
    active = np.flatnonzero(abs(cue) > 0.0001)
    if not active.size or not 80 * SPM <= active[-1] - active[0] + 1 <= 320 * SPM:
        raise ValueError(f"{name}: invalid cue")
    return cue[active[0]:active[-1] + 1] / abs(cue).max()


def decide(frames, early):
    """No gap length, future samples or end-of-turn transcript are passed here."""
    listener = Listener()
    last_voice = last_decode = 0
    previous = None
    text = ""
    start = action = None
    talking_at_start = False
    for end, voiced, update in frames:
        resumed = voiced and last_voice != end - 20
        if voiced:
            last_voice = end
        if update is not None:
            last_decode, text = end, update
        if update is not None and early:
            key = re.sub(r"[，,\s]", "", text.partition("按这个数")[0]) if choose_cue(text) == "check" else None
        if talking_at_start:
            if resumed or (update is not None and key != previous[0]):
                return action, start, end
            continue
        if early and start is None and update is not None:
            if (voiced and end >= 2000 and key and previous and previous[0] == key
                    and 160 <= end - previous[1] <= 400):
                action, start, talking_at_start = "check", end, True
                continue
            previous = (key, end) if key and voiced else None
        event = listener.observe(text, end, end - last_voice, last_voice >= 2000,
                                 covered=last_decode >= last_voice)
        if event:
            if event[0] == "withdraw":
                return action, start, end
            _, action = event
            start = end
    return action, start, None


def frames(prefix, gap, updates):
    # trial2 captured the index of each input frame, not the time at which it was processed.
    end = len(prefix) // 16
    for i, pcm in enumerate(prefix.reshape(-1, 320)):
        yield (i + 1) * 20, bool(pcm.any()), updates.get(i * 20)
    for t in range(end, end + gap, 20):
        yield t + 20, False, updates.get(t)
    # The old partials after this splice point would leak the original continuation.
    yield end + gap + 20, True, None


def score(event, clips, tail, gap):
    action, start, stop = event
    if action is None:
        return dict(action=None, start_ms=None, played_ms=0, complete=False, overlap_ms=0, residual_ms=0)
    duration = len(clips[action]) / SPM
    finish = min(start + duration, stop if stop is not None else float("inf"))
    resume = tail + gap
    before = max(0, min(finish, tail) - start)
    after = max(0, finish - max(start, resume))
    return dict(action=action, start_ms=start, played_ms=round(finish - start, 3),
                complete=finish >= start + duration, overlap_ms=round(before + after, 3),
                residual_ms=round(after, 3) if gap else None)


def mix_audio(user, result, clips):
    user = resample_poly(user.astype(float), 3, 2)
    track = user / abs(user).max() * 0.65
    if result["action"]:
        start = result["start_ms"] * SPM
        cue = clips[result["action"]][:round(result["played_ms"] * SPM)]
        track[start:start + len(cue)] += cue * 0.28
    return track


def run(audio_dir):
    traces = {r["name"]: dict(r["hyps"]) for r in json.loads(TRACE.read_text("utf8"))["rows"]}
    clips = {"ack": frozen_clip("narrative"), "check": frozen_clip("budget")}
    audio_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    for scene in SCENES:
        group = "budget" if scene == "late_repair" else scene
        prefix, suffix = source(group)
        if scene == "late_repair":
            suffix = source("repair")[1]
        for gap in GAPS:
            sample = f"{scene}-{gap}"
            user = np.concatenate([prefix, np.zeros(gap * 16, dtype=np.int16), suffix])
            sf.write(audio_dir / f"{sample}-quiet.wav", mix_audio(user, {"action": None}, clips), RATE)
            for arm in ARMS:
                event = decide(frames(prefix, gap, traces[group]), arm == "early")
                result = score(event, clips, len(prefix) // 16, gap)
                path = audio_dir / f"{sample}-{arm}.wav"
                sf.write(path, mix_audio(user, result, clips), RATE)
                rows.append(dict(sample_id=sample, group_id=group, scene=scene, gap_ms=gap, arm=arm, repeat=1,
                                 tail_ms=len(prefix) // 16, file=str(path), **result))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio_dir", type=Path)
    for row in run(parser.parse_args().audio_dir):
        print(json.dumps(row))
