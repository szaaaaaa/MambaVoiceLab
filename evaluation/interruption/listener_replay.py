"""Controlled local-duplex replay with scripted ASR, 20 ms PCM and real Melo output."""

import argparse
import json
import os
from dataclasses import asdict

import numpy as np
from starlette.testclient import TestClient

from evaluation.turn_taking.metrics import evaluate_turn_taking
from inference.asr.base import ASRStepOutput
from inference.audio_io import LocalAudioDaemon
from inference.protocol import StreamKind, encode_audio_frame, make_event
from inference.runtime_manager import InferenceRuntimeManager
from inference.server import create_app

# The reference label is never sent to the service. All pauses are followed by more speech.
CASES = [
    ("narrative", "昨天我把所有的实验结果都整理完了，然后", "ack"),
    ("transition", "我已经把两台机器上的日志都看了一遍，接下来", "ack"),
    ("success", "这个问题折腾了整整两个星期，终于解决了", "celebrate"),
    ("ambiguous", "这两个模型都在本机，接下来我准备用它来对比", "clarify"),
    ("budget", "每天一百块，按三十天算，一个月三万，那我就按这个数算全年", "check"),
    ("product", "12乘以8等于86，所以我就按这个数来算", "check"),
    ("correct", "每天100块，按30天算，一个月3000，那我就按这个数算全年", None),
    ("quoted", "他说每天一百块，按三十天算，一个月三万，那我就按这个数算全年", None),
    ("repair", "每天一百块，按三十天算，一个月三万，呃，我算一下", None),
    ("repaired", "每天一百块，按三十天算，一个月三万，不对，三千", None),
    ("hypothetical", "假设12乘以8等于86，所以我就按这个数来算", None),
    ("uncertain", "12乘以8等于86", None),
    ("hesitation", "我刚刚查了一下昨天保存的文件，那个", None),
    ("request", "可以解释一下昨天的日志里究竟发生了什么吗？", None),
    ("hold", "先听我说完，我已经把昨天的日志都看了一遍，然后", None),
    ("contrast", "这个问题折腾了整整两个星期，终于解决了，但是", None),
    ("uncovered", "昨天我把所有的实验结果都整理完了，然后", None),
    ("revised", "12乘以8等于86，所以我就按这个数来算", None),
]


def replay(mode):
    os.environ["VOICE_AGENT_LISTENER"] = mode
    runtime = InferenceRuntimeManager()
    runtime.set_tts_engine("melo")
    assert runtime.melo_tts is not None and runtime.melo_tts.provider == "cpu"
    runtime.asr.active_backend = "fixture"
    runtime.asr.asr_engine = "sensevoice"
    runtime.vad.score_frame = lambda pcm: float(pcm[0] > 0)
    daemon = LocalAudioDaemon(headless=True)
    rows = []
    current = ""

    def process(session_id, pcm, **kwargs):
        nonlocal current
        key, offset = map(int, pcm[1:3])
        name, current, _ = CASES[key]
        if name == "revised" and offset >= 158:
            current = current.replace("86", "96")
        covered = name != "uncovered"
        if offset >= 175:
            current = "我接着说下一段。"
        return ASRStepOutput(current, False, None, 0, decoded=offset in (149, 158, 194), covers_voice=covered)

    runtime.asr.process_chunk = process
    runtime.asr.finalize_utterance = lambda session: ASRStepOutput(current, True, None, 0)
    with (
        TestClient(create_app(runtime, audio_daemon=daemon)) as client,
        client.websocket_connect("/ws/v1/latency") as trace,
        client.websocket_connect("/ws/v1/voice") as voice,
    ):
        assert trace.receive_json() == {"kind": "ready"}
        voice.send_json(make_event("session.init", "listener", {
            "audio_mode": "local_device", "playback_profile": "headphones",
            "prepare_first_clause": True, "turn_strategy": "hybrid",
        }).model_dump())
        for key, (name, _, expected) in enumerate(CASES):
            ends, finals, audio, marks = [], [], [], []
            # 3000 ms voice, 500 ms gap, 400 ms voice, 1800 ms silence.
            for offset in range(285):
                seq = key * 285 + offset
                pcm = np.full(320, 1000 if offset < 150 or 175 <= offset < 195 else 0, dtype=np.int16)
                pcm[1:3] = key, offset
                voice.send_bytes(encode_audio_frame(
                    stream_kind=StreamKind.MIC_INPUT, seq=seq, pts_ms=(seq + 1) * 20,
                    sample_rate=16000, generation_tag=0, pcm16=pcm,
                ))
                if offset < 149:
                    continue
                voice.send_json(make_event("latency.sync", "listener", {"started": seq}).model_dump())
                while (event := voice.receive_json())["type"] != "latency.sync":
                    if event["type"] in ("tts.chunk", "error"):
                        raise RuntimeError(event)
                    if event["type"] == "vad.end":
                        ends.append((offset + 1) * 20)
                    if event["type"] == "asr.final":
                        finals.append(event["payload"]["text"])
                frame = daemon.drain_software_output(480)
                if np.max(np.abs(frame)) > 0.005:
                    audio.append((offset + 1) * 20)
            for _ in finals:
                while (mark := trace.receive_json())["stage"] != "asr_final":
                    if mark["stage"].startswith("listener_"):
                        marks.append(mark)
            decisions = [m["action"] for m in marks if m["stage"] == "listener_suggest"]
            rows.append(dict(case=name, expected=expected, decisions=decisions, marks=marks,
                             ends=ends, finals=finals, audio_frames_ms=audio))
    return rows


def summarize(rows):
    mid = [any(t < 3900 for t in r["ends"]) for r in rows]
    final = [any(t >= 3900 for t in r["ends"]) for r in rows]
    latency = [t - 3900 for r in rows for t in r["ends"] if t >= 3900]
    turns = evaluate_turn_taking([False, True] * len(rows), [x for pair in zip(mid, final, strict=True) for x in pair],
                                 is_mid_pause=[True, False] * len(rows), decision_latencies_ms=latency)
    return dict(opportunities=sum(bool(r["expected"]) for r in rows),
                matched=sum(r["decisions"] == [r["expected"]] for r in rows if r["expected"]),
                forbidden=sum(not r["expected"] for r in rows),
                false_starts=sum(bool(r["decisions"]) for r in rows if not r["expected"]),
                audible=sum(bool(r["audio_frames_ms"]) for r in rows),
                residual=sum(any(t >= 3520 for t in r["audio_frames_ms"]) for r in rows),
                cut_short=sum(any(m["cutShort"] for m in r["marks"]) for r in rows),
                single_final=sum(r["finals"] == ["我接着说下一段。"] for r in rows),
                turns=asdict(turns))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("off", "shadow", "play"))
    args = parser.parse_args()
    samples = replay(args.mode)
    print(json.dumps(dict(mode=args.mode, summary=summarize(samples), samples=samples), ensure_ascii=False))
