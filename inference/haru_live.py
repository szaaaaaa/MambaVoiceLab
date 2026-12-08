"""Run Haru's dialogue API through VoiceAgent's selectable Windows audio input."""

from __future__ import annotations

import argparse
import ctypes as ct
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event

import numpy as np

from inference.audio_io import LocalAudioDaemon


INPUT_RATE = 48000
OUTPUT_RATE = 24000
MAX_SECONDS = 300
_POINTER = ct.c_void_p
_OUT = ct.POINTER(_POINTER)
_SAMPLES = ct.POINTER(ct.c_float)
_FRAME_CALLBACK = ct.CFUNCTYPE(ct.c_int, _SAMPLES, ct.c_size_t, ct.c_char_p, _POINTER)


def input_devices(direction: str = "input") -> dict[str, int]:
    import sounddevice as sd

    # WASAPI lists each Windows endpoint once and avoids MME/DirectSound aliases.
    wasapi = next((api for api in sd.query_hostapis() if api["name"] == "Windows WASAPI"), None)
    if wasapi is None:
        raise RuntimeError("无法枚举 Windows WASAPI 麦克风。")
    return {dev["name"]: index for index in wasapi["devices"]
            if (dev := sd.query_devices(index))[f"max_{direction}_channels"] > 0}


class HaruDialogue:
    def __init__(self, library: Path, weights: Path, play, cleanup: ExitStack) -> None:
        self.dll = ct.CDLL(str(library.resolve()))
        for name, params in {
            "load_params_new": [_OUT], "load_params_set_device": [_POINTER, ct.c_char_p],
            "load_params_set_warmup": [_POINTER, ct.c_int], "model_load": [ct.c_char_p, _POINTER, _OUT],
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

        params, model, self.request, self.dialogue = (_POINTER() for _ in range(4))
        self.check(self.dll.speech_load_params_new(ct.byref(params)))
        cleanup.callback(self.dll.speech_load_params_free, params)
        self.check(self.dll.speech_load_params_set_device(params, b"gpu"))
        self.check(self.dll.speech_load_params_set_warmup(params, 1))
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

    def start(self) -> None:
        self.check(self.dll.speech_dialogue_start(self.request, INPUT_RATE, self.frame, None, ct.byref(self.dialogue)))

    def push(self, pcm16: np.ndarray) -> bool:
        samples = pcm16.astype(np.float32) / 32768.0
        status = self.dll.speech_dialogue_push(self.dialogue, samples.ctypes.data_as(_SAMPLES), samples.size)
        if status == -3 and self.dll.speech_last_error_option() == b"max_seconds":
            return False
        self.check(status)
        return True


def run(library: Path, weights: Path, name: str | None, output: str | None = None) -> None:
    device = input_devices().get(name) if name else None
    output_device = input_devices("output").get(output) if output else None
    if output and output_device is None:
        raise RuntimeError(f"找不到输出设备「{output}」。")
    if name and device is None:
        raise RuntimeError(f"找不到麦克风「{name}」，请重新连接或在语音设置中选择其他设备。")

    audio = LocalAudioDaemon(input_sample_rate=INPUT_RATE, output_sample_rate=OUTPUT_RATE, aec_enabled=False)
    pending: Queue[np.ndarray] = Queue(maxsize=50)
    overflow = Event()

    def capture(frame: np.ndarray, _pts_ms: float, _rms_db: float) -> None:
        try:
            pending.put_nowait(frame)
        except Full:
            overflow.set()

    def play(pcm16: np.ndarray) -> None:
        audio.enqueue_tts_pcm24k(pcm16, turn_id="haru", generation_id="haru", generation_tag=0, char_start=0, char_end=0, output_device=output_device)

    with ExitStack() as cleanup:
        cleanup.callback(audio.close)
        dialogue = HaruDialogue(library, weights, play, cleanup)
        if not audio.ensure_output_stream(output_device=output_device):
            raise RuntimeError("无法打开系统默认音频输出设备。")
        dialogue.start()
        if not audio.start_capture(capture, input_device=device):
            raise RuntimeError(f"无法打开麦克风「{name}」，请检查连接和麦克风权限。")
        print(f"Haru 正在使用麦克风「{name}」。", file=sys.stderr, flush=True)
        while not overflow.is_set():
            try:
                frame = pending.get(timeout=3)
            except Empty:
                raise RuntimeError(f"麦克风「{name}」未返回音频，请检查连接。") from None
            if not dialogue.push(frame):
                return
        raise RuntimeError("Haru 推理跟不上实时录音，积压已超过 1 秒。")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list-inputs", action="store_true")
    parser.add_argument("--list-devices", action="store_true")
    parser.add_argument("--output")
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
            run(args.library, args.weights, args.input_name, args.output)
    except (OSError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
