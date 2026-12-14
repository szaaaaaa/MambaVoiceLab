"""Run Haru's dialogue API through VoiceAgent's selectable Windows audio input."""

from __future__ import annotations

import argparse
import ctypes as ct
import json
import os
import sys
import time
from collections import deque
from contextlib import ExitStack
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Thread

import numpy as np

from inference.asr.nemotron_streaming import StreamingVAD
from inference.audio_io import LocalAudioDaemon, _CaptureResampler, compute_rms_db

INPUT_RATE = 48000
OUTPUT_RATE = 24000
MODEL_SAMPLES = 3200
FRAME_SECONDS = MODEL_SAMPLES / OUTPUT_RATE
SILENCE_BUFFER_SAMPLES = 3 * MODEL_SAMPLES  # 400 ms
AUDIBLE_DBFS = -35.0  # Model output activity, not a measure of intelligibility.
CAPTURE_HZ = 50  # LocalAudioDaemon delivers 20 ms blocks.
MAX_SECONDS = 300
_POINTER = ct.c_void_p
_OUT = ct.POINTER(_POINTER)
_SAMPLES = ct.POINTER(ct.c_float)
_FRAME_CALLBACK = ct.CFUNCTYPE(ct.c_int, _SAMPLES, ct.c_size_t, ct.c_char_p, _POINTER)


def _wasapi():
    import sounddevice as sd

    wasapi = next((api for api in sd.query_hostapis() if api["name"] == "Windows WASAPI"), None)
    if wasapi is None:
        raise RuntimeError("无法枚举 Windows WASAPI 音频设备。")
    return wasapi


def input_devices(direction: str = "input") -> dict[str, int]:
    import sounddevice as sd

    wasapi = _wasapi()
    return {dev["name"]: index for index in wasapi["devices"]
            if (dev := sd.query_devices(index))[f"max_{direction}_channels"] > 0}


def _device(direction: str, name: str | None) -> tuple[int, str]:
    devices = input_devices(direction)
    index = devices.get(name, -1) if name else _wasapi()[f"default_{direction}_device"]
    if index < 0:
        label = "麦克风" if direction == "input" else "输出设备"
        raise RuntimeError(f"找不到{label}「{name or '系统默认'}」，请检查连接或在语音设置中重新选择。")
    return index, name or next((label for label, i in devices.items() if i == index), "系统默认")


def _model_input(frame: np.ndarray, audio: LocalAudioDaemon) -> np.ndarray:
    # Leave 6 dB of headroom after the headset AGC. Keep unprocessed input at unity.
    if audio.headphones and audio.auto_gain_control:
        return np.rint(frame * 0.5).astype(np.int16)
    return frame


def _check_gpu_memory(dll, weights: Path) -> None:
    dll.speech_device_count.restype = ct.c_size_t
    dll.speech_device_get_kind.argtypes = [ct.c_size_t, ct.POINTER(ct.c_int)]
    dll.speech_device_memory.argtypes = [ct.c_size_t, ct.POINTER(ct.c_uint64), ct.POINTER(ct.c_uint64)]
    kind, total, free = ct.c_int(), ct.c_uint64(), ct.c_uint64()
    for index in range(dll.speech_device_count()):
        if dll.speech_device_get_kind(index, ct.byref(kind)) or kind.value not in (1, 2):
            continue
        # "gpu" selects the first GPU. Only reject severe pressure on a discrete device.
        if kind.value == 1 and dll.speech_device_memory(index, ct.byref(total), ct.byref(free)) == 0:
            required = weights.stat().st_size
            if total.value and required - free.value >= 2 * 1024**3:
                raise RuntimeError(
                    f"Haru 权重约 {required >> 20} MiB，当前可用显存仅 {free.value >> 20} MiB。"
                    "请释放显存后重试，或切回 Pi。"
                )
        return


class HaruDialogue:
    def __init__(self, library: Path, weights: Path, play, cleanup: ExitStack) -> None:
        # Smaller Vulkan weight buffers limit the cost of spilling a block into shared memory.
        os.environ.setdefault("GGML_VK_SUBALLOCATION_BLOCK_SIZE", str(256 * 1024**2))
        self.dll = ct.CDLL(str(library.resolve()))
        for name, params in {
            "load_params_new": [_OUT], "load_params_set_device": [_POINTER, ct.c_char_p],
            "model_load": [ct.c_char_p, _POINTER, _OUT],
            "request_new": [_POINTER, _OUT], "request_set_string": [_POINTER, ct.c_int, ct.c_char_p],
            "request_set_float": [_POINTER, ct.c_int, ct.c_double],
            "dialogue_start": [_POINTER, ct.c_int, _FRAME_CALLBACK, _POINTER, _OUT],
            "dialogue_push": [_POINTER, _SAMPLES, ct.c_size_t],
        }.items():
            getattr(self.dll, f"speech_{name}").argtypes = params
        for name in ("load_params_free", "model_free", "request_free", "dialogue_free"):
            free = getattr(self.dll, f"speech_{name}")
            free.argtypes = [_POINTER]
            free.restype = None
        self.dll.speech_last_error.restype = ct.c_char_p
        self.dll.speech_last_error_option.restype = ct.c_char_p
        _check_gpu_memory(self.dll, weights)

        params, model, self.request, self.dialogue = (_POINTER() for _ in range(4))
        self.check(self.dll.speech_load_params_new(ct.byref(params)))
        cleanup.callback(self.dll.speech_load_params_free, params)
        self.check(self.dll.speech_load_params_set_device(params, b"gpu"))
        self.check(self.dll.speech_model_load(str(weights).encode(), params, ct.byref(model)))
        cleanup.callback(self.dll.speech_model_free, model)
        self.check(self.dll.speech_request_new(model, ct.byref(self.request)))
        cleanup.callback(self.dll.speech_request_free, self.request)
        # Option numbers are part of the speech.cpp C API in speech.h.
        self.check(self.dll.speech_request_set_string(self.request, 1, b"zh"))
        self.check(self.dll.speech_request_set_string(self.request, 66, "用普通话自然地聊天，回答简短。".encode()))
        self.check(self.dll.speech_request_set_float(self.request, 7, MAX_SECONDS))
        cleanup.callback(self.dll.speech_dialogue_free, self.dialogue)

        self.play_error: Exception | None = None

        @_FRAME_CALLBACK
        def frame(samples, count, text, _):
            try:
                audio = np.ctypeslib.as_array(samples, shape=(count,))
                play(np.rint(np.clip(audio, -1, 1) * 32767).astype(np.int16))
                return 0
            except Exception as exc:
                self.play_error = exc
                return 1

        self.frame = frame

    def check(self, status: int) -> None:
        if status:
            if error := getattr(self, "play_error", None):
                raise error
            detail = self.dll.speech_last_error() or f"speech.cpp 返回 {status}".encode()
            raise RuntimeError(detail.decode("utf-8", errors="replace"))

    def check_realtime(self) -> None:
        """Warm up a disposable conversation without playing it or advancing the live context."""
        probe = _POINTER()
        discard = _FRAME_CALLBACK(lambda *_: 0)
        silence = (ct.c_float * MODEL_SAMPLES)()
        try:
            self.check(self.dll.speech_dialogue_start(self.request, OUTPUT_RATE, discard, None, ct.byref(probe)))
            # At the native model rate, a push is exactly one step, including the codec.
            self.check(self.dll.speech_dialogue_push(probe, silence, MODEL_SAMPLES))
            for _ in range(2):
                started = time.perf_counter()
                for _ in range(6):
                    self.check(self.dll.speech_dialogue_push(probe, silence, MODEL_SAMPLES))
                seconds = (time.perf_counter() - started) / 6
                print(f"Haru 预热后每帧平均 {seconds * 1000:.1f} ms。", file=sys.stderr)
                if seconds <= FRAME_SECONDS:
                    return
            raise RuntimeError(
                f"Haru 连续两次测速都跟不上录音，最近每帧平均 {seconds * 1000:.0f} ms，"
                f"实时需要 {FRAME_SECONDS * 1000:.0f} ms 以内。请释放显存后重试，或切回 Pi。"
            )
        finally:
            self.dll.speech_dialogue_free(probe)

    def start(self) -> None:
        if self.dialogue.value:
            self.dll.speech_dialogue_free(self.dialogue)
            self.dialogue.value = None
        self.check(self.dll.speech_dialogue_start(self.request, INPUT_RATE, self.frame, None, ct.byref(self.dialogue)))

    def push(self, pcm16: np.ndarray) -> bool:
        samples = pcm16.astype(np.float32) / 32768.0
        status = self.dll.speech_dialogue_push(self.dialogue, samples.ctypes.data_as(_SAMPLES), samples.size)
        if status == -3 and self.dll.speech_last_error_option() == b"max_seconds":
            return False
        self.check(status)
        return True


def _read_controls(fd: int, restart: Event) -> None:
    # Read the desktop's single-byte command without a buffered stdin lock at shutdown.
    try:
        while command := os.read(fd, 1):
            if command == b"R":
                restart.set()
    except OSError:
        return  # Desktop closed its pipe.


def run(
    library: Path, weights: Path, name: str | None, output: str | None = None, *, restart: Event | None = None,
) -> None:
    device, name = _device("input", name)
    output_device, output = _device("output", output)
    audio = LocalAudioDaemon(input_sample_rate=INPUT_RATE, output_sample_rate=OUTPUT_RATE)
    audio.set_playback_profile(None, output_device)
    # The legacy speaker gate preserves more near-end speech during double talk.
    enhance = audio.headphones and "webrtc" in audio.audio_frontend_info()["available_engines"]
    audio.set_audio_frontend("webrtc" if enhance else "legacy", noise_suppression=enhance, auto_gain_control=enhance)
    sent_samples: int
    previous_silent: bool
    trim_silence: bool
    output_level: float
    first_sound: int | None

    def capture(frame: np.ndarray, _pts_ms: float, _rms_db: float) -> None:
        try:
            pending.put_nowait(frame)
        except Full:
            overflow.set()

    def play(pcm16: np.ndarray) -> None:
        nonlocal sent_samples, previous_silent, trim_silence, output_level, first_sound
        if not listening or not pcm16.size:
            return
        # Catching up after a stall produces a burst. Shorten only sustained
        # codec silence (peak below -72 dBFS) beyond the normal jitter buffer.
        silent = int(pcm16.min()) >= -8 and int(pcm16.max()) <= 8
        if trim_silence and silent and previous_silent:
            played = round(audio.current_cursor().played_duration_ms * OUTPUT_RATE / 1000)
            remaining = SILENCE_BUFFER_SAMPLES - (sent_samples - played)
            if remaining <= 0:
                return
            pcm16 = pcm16[:remaining]
        elif trim_silence and sent_samples and not silent and not previous_silent:
            # If playback ran dry mid-speech, retain the recovered buffer for later stalls.
            trim_silence = audio.current_cursor().mode != "idle"
        audio.enqueue_tts_pcm24k(pcm16, turn_id="haru", generation_id=generation, generation_tag=0, char_start=0, char_end=0, output_device=output_device)
        sent_samples += pcm16.size
        output_level = max(output_level, compute_rms_db(pcm16.astype(np.float32) / 32768))
        if first_sound is None and output_level > AUDIBLE_DBFS:
            first_sound = sent_samples
        previous_silent = silent

    with ExitStack() as cleanup:
        cleanup.callback(audio.close)
        dialogue = HaruDialogue(library, weights, play, cleanup)
        dialogue.check_realtime()
        session = 0
        while True:
            # A manual restart keeps the loaded weights, but no old PCM, playback
            # position, VAD history or dialogue state belongs to the new session.
            session += 1
            generation = f"haru-{session}"
            pending: Queue[np.ndarray] = Queue(maxsize=CAPTURE_HZ)
            overflow = Event()
            listening = False
            sent_samples = 0
            previous_silent = False
            trim_silence = True
            output_level = -90.0
            first_sound = None

            vad = StreamingVAD()
            resampler = _CaptureResampler(INPUT_RATE, 16000)
            preroll: deque[np.ndarray] = deque(maxlen=20)  # 400 ms covers delayed detection of soft onsets.
            silent_frames = 0
            speech_frames = 0
            last_speech: int | None = None
            level = -90.0
            last_played = 0
            stalled = 0
            if not audio.ensure_output_stream(output_device=output_device):
                raise RuntimeError(f"无法打开音频输出设备「{output}」。")
            dialogue.start()
            if not audio.start_capture(capture, input_device=device):
                raise RuntimeError(f"无法打开麦克风「{name}」，请检查连接和麦克风权限。")
            for count in range(1, MAX_SECONDS * CAPTURE_HZ + 1):
                if restart is not None and restart.is_set():
                    restart.clear()
                    audio.stop_capture()
                    audio.cancel()
                    break
                if overflow.is_set():
                    raise RuntimeError("Haru 推理跟不上实时录音，积压已超过 1 秒。请释放显存后重试，或切回 Pi。")
                try:
                    frame = pending.get(timeout=3)
                except Empty:
                    raise RuntimeError(f"麦克风「{name}」未返回音频，请检查连接。") from None
                if count == 1:
                    print(json.dumps({"kind": "ready", "input": name, "output": output}), flush=True)
                frame = _model_input(frame, audio)
                # After the first utterance VAD only drives status. Never gate the
                # live conversation or drop the user's audio while the model speaks.
                voiced = vad.score_frame(resampler.process(frame.astype(np.float32))) >= 0.5
                speech_frames = speech_frames + 1 if voiced else 0
                if speech_frames >= 5:
                    last_speech = count
                silent_frames = 0 if frame.any() else silent_frames + 1
                level = max(level, compute_rms_db(frame.astype(np.float32) / 32768))
                if count % (CAPTURE_HZ // 2) == 0:
                    played = round(audio.current_cursor().played_duration_ms * OUTPUT_RATE / 1000) if sent_samples else 0
                    # A live stream can stop consuming the queue without raising an exception.
                    stalled = stalled + 1 if sent_samples > played and played == last_played else 0
                    if stalled >= 3:
                        raise RuntimeError(f"输出设备「{output}」停止播放，请检查连接或在语音设置中重选输出设备。")
                    last_played = played
                    if output_level > AUDIBLE_DBFS:
                        last_speech = None
                    print(json.dumps({
                        "kind": "level", "dbfs": level, "silent": silent_frames >= 3 * CAPTURE_HZ,
                        "detected": listening, "outputDbfs": output_level,
                        "played": first_sound is not None and played >= first_sound,
                        "waiting": last_speech is not None and count - last_speech >= 4 * CAPTURE_HZ,
                    }), flush=True)
                    level = output_level = -90.0
                if not listening:
                    preroll.append(frame)
                    if not voiced:
                        continue
                    # Gate only the first utterance. Haru needs continuous audio for full duplex.
                    listening = True
                    for buffered in preroll:
                        if not dialogue.push(buffered):
                            return
                    preroll.clear()
                    continue
                if not dialogue.push(frame):
                    return
            else:
                return


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list-inputs", action="store_true")
    parser.add_argument("--list-devices", action="store_true")
    parser.add_argument("--output")
    parser.add_argument("--control-stdin", action="store_true")
    parser.add_argument("--library", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--input", dest="input_name")
    args = parser.parse_args()
    if not (args.list_inputs or args.list_devices or (args.library and args.weights)):
        parser.error("--library, --weights are required for live dialogue")
    try:
        if args.list_devices:
            print(json.dumps({direction: input_devices(direction) for direction in ("input", "output")}))
        elif args.list_inputs:
            print(json.dumps(list(input_devices())))
        else:
            restart = None
            if args.control_stdin:
                restart = Event()
                Thread(target=_read_controls, args=(sys.stdin.fileno(), restart), daemon=True).start()
            run(args.library, args.weights, args.input_name, args.output, restart=restart)
    except (OSError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
