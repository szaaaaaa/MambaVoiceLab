"""Pi local speech experiments with direct audio or a single shared transcript."""

from __future__ import annotations

import argparse
import json
import os
import re
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from queue import Empty, Full, Queue
from time import monotonic
from uuid import uuid4

import numpy as np

from inference.asr.nemotron_streaming import StreamingVAD, normalize_asr_text, resolve_sensevoice_dir
from inference.audio_io import LocalAudioDaemon
from inference.model_hub import configure_local_model_caches


def load_model(name: str):
    configure_local_model_caches()
    if name in ("rush", "rush-text"):
        from inference.experiments.rush import QwenText, Rush
        from inference.tts.sherpa_onnx_tts import SherpaOnnxTTS

        return (QwenText() if name == "rush-text" else Rush()), SherpaOnnxTTS(num_threads=4)
    if name == "edgein":
        from inference.experiments.edgein import EdgeIn

        return EdgeIn(), None
    raise ValueError("未知实验模型")


def load_captions():
    import sherpa_onnx

    folder = resolve_sensevoice_dir()
    if not folder:
        return None
    weights = folder / "model.int8.onnx"
    recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=str(weights if weights.is_file() else folder / "model.onnx"),
        tokens=str(folder / "tokens.txt"), language="auto", use_itn=True, provider="cpu", num_threads=2,
    )

    def transcribe(audio):
        stream = recognizer.create_stream()
        stream.accept_waveform(16000, audio)
        recognizer.decode_stream(stream)
        return normalize_asr_text(stream.result.text)

    return transcribe


class Conversation:
    """Audio thread owns playback and turn changes. Workers never publish directly to Pi."""

    def __init__(self, model, tts, caption, audio, output, emit):
        self.model, self.tts, self.caption = model, tts, caption
        self.audio, self.output, self.emit = audio, output, emit
        self.vad = StreamingVAD()
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.captions = ThreadPoolExecutor(max_workers=1)
        self.events = Queue()
        self.preroll = deque(maxlen=15)
        self.frames = []
        self.voiced = self.quiet = 0
        self.current = None
        self.turn = None
        self.generating = False
        self.started = 0.0
        self.audible = False
        self.paused = False

    def _reply(self, cancel, samples, transcript):
        if cancel.is_set():
            return

        def post(kind, value=None):
            if not cancel.is_set():
                self.events.put((cancel, kind, value))

        def speak(text):
            if text.strip() and not cancel.is_set():
                pcm = self.tts.generate_pcm16(text.strip())
                post("audio", (pcm, self.tts.sample_rate))

        try:
            question = transcript.result() if getattr(self.model, "text_input", False) else samples
            if cancel.is_set():
                return
            if question is None:
                post("empty")
                return
            pending = ""
            for kind, value in self.model.reply(question):
                if cancel.is_set():
                    return
                if kind == "text":
                    post("text", value)
                    if self.tts is not None:
                        pending += value
                        if pending.endswith(("。", "！", "？", "!", "?", "\n")) or (
                            len(pending) >= 8 and pending.endswith(("，", "；", "：", ",", "、"))
                        ) or len(pending) >= 48:
                            speak(pending)
                            pending = ""
                elif kind == "audio" and self.tts is None:
                    pcm = np.clip(value * 32767.0, -32768, 32767).astype("<i2")
                    post("audio", (pcm, self.model.sample_rate))
            if pending:
                speak(pending)
            post("done")
        except Exception as exc:
            post("error", exc)

    def _caption(self, cancel, samples):
        if cancel.is_set():
            return
        try:
            user = self.caption(samples) if self.caption else ""
        except Exception as exc:
            if getattr(self.model, "text_input", False):
                raise RuntimeError(f"SenseVoice 转写失败，{exc}") from exc
            user = ""
        self.events.put((cancel, "user", user or "（语音提问，暂无字幕）"))
        return user or None

    def submit(self, pcm):
        samples = pcm.astype(np.float32) / 32768
        self.current = threading.Event()
        self.turn = dict(id=uuid4().hex, user="（语音提问）", assistant="", interrupted=False)
        self.generating, self.audible = True, False
        self.started = monotonic()
        self.emit({"status": "正在回答"})
        self.emit(self.turn.copy())
        transcript = self.captions.submit(self._caption, self.current, samples)
        self.pool.submit(self._reply, self.current, samples, transcript)

    def interrupt(self):
        if self.current:
            self.current.set()
            self.current = None
        self.generating = self.audible = self.paused = False
        self.audio.cancel()
        if self.turn:
            self.turn["interrupted"] = True
            self.emit(self.turn.copy())

    def _check_interruption(self):
        # Stop sound immediately, but keep queued speech until a short acknowledgment is ruled out.
        if len(self.frames) - self.quiet > 45:
            self.interrupt()
        elif self.quiet >= 10:
            samples = np.concatenate(self.frames).astype(np.float32) / 32768
            try:
                words = self.captions.submit(self.caption, samples).result(timeout=.3)
            except Exception:
                words = ""
            words = re.sub(r"[\W_]", "", words.lower())
            if re.fullmatch(r"(?:[嗯哦对好]|好的|明白|继续说|你继续|mm|mhm|uhhuh|yeah|う){1,4}", words):
                self.frames.clear()
                self.paused = False
                self.audio.resume()
                self.emit({"status": "正在播报，可开口打断"})
            else:
                self.interrupt()

    def poll(self):
        if self.generating and monotonic() - self.started > 60:
            raise RuntimeError("模型回答超时，请结束通话后重试")
        changed = False
        while not self.events.empty():
            cancel, kind, value = self.events.get_nowait()
            if cancel is not self.current:
                continue
            if kind == "error":
                raise value
            if kind == "empty":
                self.generating = False
                self.emit({"status": "未识别出文字，请再说一次"})
            elif kind == "done":
                self.generating = False
                if not self.audible:
                    self.emit({"status": "本轮没有生成声音，请换个说法"})
            elif kind == "audio":
                pcm, rate = value
                if not pcm.size:
                    continue
                if not self.audible and np.max(np.abs(pcm.astype(np.int32))) > 164:
                    self.audible = True
                    self.emit({"status": "正在播报，可开口打断"})
                self.audio.enqueue_tts_pcm24k(
                    pcm, turn_id=self.turn["id"], generation_id=self.turn["id"], generation_tag=0,
                    char_start=0, char_end=len(self.turn["assistant"]), sample_rate=rate, output_device=self.output,
                )
            elif kind == "text":
                self.turn["assistant"] += value
                changed = True
            elif kind == "user":
                self.turn["user"] = value
                changed = True
        if changed:
            self.emit(self.turn.copy())
        if not self.generating and self.audible and self.audio.current_cursor().mode == "idle":
            self.audible = False
            self.emit({"status": "正在倾听"})

    def frame(self, pcm):
        # Pi captures 20 ms per frame. Confirm 120 ms of voice, retain 300 ms of onset.
        score = self.vad.score_frame(pcm)
        if not self.frames:
            self.preroll.append(pcm)
            self.voiced = self.voiced + 1 if score >= 0.50 else 0
            if self.voiced >= 6:
                if self.caption and self.audio.current_cursor().mode == "playing":
                    self.audio.pause()
                    self.paused = True
                elif self.generating or self.audio.current_cursor().mode != "idle":
                    self.interrupt()
                self.emit({"status": "正在听你说"})
                self.frames = list(self.preroll)
                self.preroll.clear()
                self.voiced = self.quiet = 0
        else:
            self.frames.append(pcm)
            self.quiet = self.quiet + 1 if score < 0.35 else 0
            if self.paused:
                self._check_interruption()
            if self.quiet >= 30 or len(self.frames) >= 1500:
                # Retain 100 ms of trailing audio after the last voiced frame.
                keep = len(self.frames) - max(0, self.quiet - 5)
                self.submit(np.concatenate(self.frames[:keep]))
                self.frames.clear()
        self.poll()

    def close(self):
        if self.current:
            self.current.set()
        self.audio.close()
        for pool in (self.pool, self.captions):
            pool.shutdown(wait=False, cancel_futures=True)


def run(args, emit):
    captions = load_captions()
    if args.model == "rush-text" and not captions:
        raise RuntimeError("文字对照需要安装 SenseVoice")
    model, tts = load_model(args.model)
    audio = LocalAudioDaemon()
    audio.set_playback_profile(None, args.output)
    if audio.headphones and "webrtc" in audio.audio_frontend_info()["available_engines"]:
        audio.set_audio_frontend("webrtc", noise_suppression=True, auto_gain_control=True)
    chat = Conversation(model, tts, captions, audio, args.output, emit)
    frames = Queue(maxsize=100)
    overflow = threading.Event()

    def capture(pcm, _pts, _db):
        try:
            frames.put_nowait(pcm)
        except Full:
            overflow.set()

    try:
        if not audio.ensure_output_stream(output_device=args.output):
            raise RuntimeError("无法打开所选播放设备")
        if not audio.start_capture(capture, input_device=args.input):
            raise RuntimeError("无法打开所选麦克风")
        ready = False
        while not overflow.is_set():
            try:
                frame = frames.get(timeout=4)
            except Empty as exc:
                raise RuntimeError("所选麦克风未返回音频帧") from exc
            if not ready:
                emit({"status": "正在倾听", "ready": True})
                ready = True
            chat.frame(frame)
        raise RuntimeError("录音积压超过两秒，请检查系统负载")
    finally:
        chat.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=("edgein", "rush", "rush-text"))
    parser.add_argument("--input", type=int)
    parser.add_argument("--output", type=int)
    args = parser.parse_args()
    # Reserve the protocol pipe before importing model libraries with native stdout logs.
    pipe = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)

    def emit(event):
        print(json.dumps(event, ensure_ascii=False), file=pipe, flush=True)

    def watch_parent():
        os.read(0, 1)
        os._exit(0)

    threading.Thread(target=watch_parent, daemon=True).start()
    try:
        run(args, emit)
    except Exception as exc:
        emit({"error": str(exc)[:400] or type(exc).__name__})
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
