"""
Local WASAPI / PortAudio audio daemon for CLI Pi `/voice` host-managed audio mode.
Handles 16 kHz mono capture, 24 kHz mono playback queue, Duck/Pause/Resume/Cancel,
sample-accurate hardware PlaybackCursor tracking, and lightweight playback-reference AEC.
Falls back cleanly to a deterministic headless software queue when audio hardware is absent.
"""

from __future__ import annotations

import logging
import math
import re
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from importlib.util import find_spec
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import numpy as np
from scipy.signal import firwin, upfirdn

if TYPE_CHECKING:
    from inference.interruption_recording import InterruptionRecording

logger = logging.getLogger(__name__)
_EPOCH_OFFSET = time.time() - time.perf_counter()


def trace_ms() -> float:
    """Monotonic session clock in epoch milliseconds, including device estimates."""
    return (time.perf_counter() + _EPOCH_OFFSET) * 1000


@dataclass(slots=True)
class HardwarePlaybackCursor:
    turn_id: str
    generation_id: str
    played_samples: int
    played_duration_ms: float
    played_char_index: int
    mode: str  # "idle" | "playing" | "ducked" | "paused"


@dataclass(slots=True)
class _PlaybackSegment:
    pcm_f32: np.ndarray
    turn_id: str
    generation_id: str
    generation_tag: int
    char_start: int
    char_end: int
    sentence_index: int | None = None
    consumed_samples: int = 0
    trace_id: str | None = None


@dataclass(frozen=True, slots=True)
class SoftwarePlaybackSpan:
    start: int
    stop: int
    generation_id: str
    sentence_index: int | None


def list_audio_devices() -> dict[str, Any]:
    """Lists host input/output audio devices safely even on headless machines."""
    try:
        import sounddevice as sd  # type: ignore[import-untyped]

        raw_devs = sd.query_devices()
        default_in, default_out = sd.default.device
        inputs: list[dict[str, Any]] = []
        outputs: list[dict[str, Any]] = []
        for idx, dev in enumerate(raw_devs):
            name = str(dev.get("name", f"Device {idx}"))
            if int(dev.get("max_input_channels", 0)) > 0:
                inputs.append(
                    {
                        "index": idx,
                        "name": name,
                        "default": idx == default_in,
                        "sample_rate": int(dev.get("default_samplerate", 16000)),
                    }
                )
            if int(dev.get("max_output_channels", 0)) > 0:
                outputs.append(
                    {
                        "index": idx,
                        "name": name,
                        "default": idx == default_out,
                        "sample_rate": int(dev.get("default_samplerate", 24000)),
                    }
                )
        return {"available": True, "inputs": inputs, "outputs": outputs}
    except Exception as exc:
        return {"available": False, "error": str(exc), "inputs": [], "outputs": []}


def compute_rms_db(pcm_f32: np.ndarray) -> float:
    if pcm_f32.size == 0:
        return -90.0
    rms = float(np.sqrt(np.mean(pcm_f32 * pcm_f32) + 1e-12))
    return round(max(-90.0, 20.0 * math.log10(rms)), 2)


class _CaptureResampler:
    """Causal polyphase FIR; keep input history at the same decimation phase across callbacks."""

    def __init__(self, source_rate: int, target_rate: int) -> None:
        common = math.gcd(source_rate, target_rate)
        self.up, self.down = target_rate // common, source_rate // common
        factor = max(self.up, self.down)
        self.taps = (self.up * firwin(24 * factor + 1, 1.0 / factor, window=("kaiser", 7.5))).astype(np.float32)
        self.history = np.empty(0, dtype=np.float32)
        self.keep = math.ceil((self.taps.size - 1) / self.up)

    def process(self, audio: np.ndarray) -> np.ndarray:
        def output_count(samples: int) -> int:
            return (samples * self.up + self.down - 1) // self.down

        combined = np.concatenate((self.history, audio))
        result = upfirdn(self.taps, combined, up=self.up, down=self.down)
        output = result[output_count(self.history.size):output_count(combined.size)]
        # Discard whole decimation periods only; the next block starts at the same phase.
        discard = max(0, (combined.size - self.keep) // self.down) * self.down
        self.history = combined[discard:]
        return output


class _WebRtcFrontend:
    def __init__(self, rate: int, *, noise_suppression: bool, auto_gain_control: bool) -> None:
        from pywebrtc_audio import AudioProcessor

        settings = dict(sample_rate=rate, noise_suppression=noise_suppression,
                        auto_gain_control=auto_gain_control)
        self._processor = AudioProcessor(**settings, echo_cancellation=True, agc_max_gain_db=6.0)
        # Allow quiet headset speech more gain without amplifying loudspeaker echo.
        self._headphones_processor = AudioProcessor(**settings, agc_max_gain_db=24.0)
        self._rate = rate
        self._lock = threading.Lock()
        self._render_rate = rate
        self._resampler: _CaptureResampler | None = None
        self._pending = np.empty(0, dtype=np.float32)
        self._playout_delay = 0.0

    def render(self, pcm: np.ndarray, rate: int, delay: float = 0.0) -> None:
        with self._lock:
            if rate != self._render_rate:
                self._render_rate = rate
                self._resampler = _CaptureResampler(rate, self._rate) if rate != self._rate else None
                self._pending = np.empty(0, dtype=np.float32)
            reference = self._resampler.process(pcm) if self._resampler else pcm
            # shortcut: bound callback skew with a FIFO; use sample timestamps if device tests show drift.
            self._pending = np.concatenate((self._pending, reference))[-self._rate // 10:]
            self._playout_delay = delay

    def capture(self, pcm: np.ndarray, delay: float, *, aec_active: bool) -> np.ndarray:
        with self._lock:
            if not aec_active:
                self._pending = np.empty(0, dtype=np.float32)
                return self._headphones_processor.process(pcm)
            count = min(pcm.size, self._pending.size)
            reference = np.zeros_like(pcm)
            reference[:count] = self._pending[:count]
            self._pending = self._pending[count:]
            device_delay = self._playout_delay + delay
            self._processor.stream_delay_ms = max(0, min(500, round(device_delay * 1000)))
            return self._processor.process(pcm, reference)


class LocalAudioDaemon:
    """Thread-safe local audio capture & playback controller with sample-accurate cursor."""

    def __init__(
        self,
        *,
        input_sample_rate: int = 16000,
        output_sample_rate: int = 24000,
        frame_ms: int = 20,
        aec_enabled: bool = True,
        headless: bool = False,
    ) -> None:
        self.input_sample_rate = input_sample_rate
        self.output_sample_rate = output_sample_rate
        self.frame_samples = int(input_sample_rate * frame_ms / 1000)
        self.aec_enabled = aec_enabled
        self.headphones = False
        self.headless = headless
        self._webrtc_frontend: _WebRtcFrontend | None = None
        self.interruption_recording: InterruptionRecording | None = None
        self.noise_suppression = True
        self.auto_gain_control = True

        self._lock = threading.Lock()
        self._queue: deque[_PlaybackSegment] = deque()
        self._mode: str = "idle"
        self._gain: float = 1.0
        self._turn_id: str = ""
        self._generation_id: str = ""
        self._played_samples: int = 0
        self._played_char_index: int = 0
        self._last_spk_rms: float = 0.0
        self._last_spk_rms_db: float = -90.0
        self._last_mic_rms_db: float = -90.0
        self._capture_t0: float = time.perf_counter()
        self._capture_epoch_ms = trace_ms()
        self._trace_onsets: deque[tuple[str, int, float]] = deque(maxlen=256)
        self._last_trace_onset: tuple[str, int] | None = None

        self._in_stream: Any = None
        self._out_stream: Any = None
        self._output_device: int | str | None = None
        self._out_sample_rate: int = output_sample_rate
        self._output_run_id = uuid4().hex
        self._output_callbacks = 0
        self._active_output_callbacks = 0
        self._output_underflows = 0
        self._on_frame: Callable[[np.ndarray, float, float], None] | None = None
        self._capture_active = False

    @property
    def is_capturing(self) -> bool:
        return self._capture_active

    @property
    def aec_active(self) -> bool:
        return self.aec_enabled and not self.headphones

    def set_playback_profile(self, profile: str | None, output_device: int | str | None) -> None:
        self.headphones = profile == "headphones"
        if profile is not None or self.headless:
            return
        try:
            import sounddevice as sd  # type: ignore[import-untyped]

            name = str(sd.query_devices(output_device, "output")["name"]).strip()
        except Exception:
            return
        self.headphones = bool(re.match(r"^(?:headphones?\b|headsets?\b|earphones?\b|耳机|耳麦)", name, re.I))

    def set_audio_frontend(
        self, frontend: str | None = None, *, noise_suppression: bool | None = None,
        auto_gain_control: bool | None = None,
    ) -> None:
        if frontend is None:
            frontend = "webrtc" if self._webrtc_frontend is not None else "legacy"
        ns = self.noise_suppression if noise_suppression is None else noise_suppression
        agc = self.auto_gain_control if auto_gain_control is None else auto_gain_control
        if frontend == "legacy":
            self._webrtc_frontend = None
        elif frontend == "webrtc" and find_spec("pywebrtc_audio") is not None:
            if self._webrtc_frontend is None or (ns, agc) != (self.noise_suppression, self.auto_gain_control):
                self._webrtc_frontend = _WebRtcFrontend(self.input_sample_rate, noise_suppression=ns, auto_gain_control=agc)
        else:
            raise ValueError(f"音频预处理方案不可用：{frontend}")
        self.noise_suppression, self.auto_gain_control = ns, agc

    def audio_frontend_info(self) -> dict[str, str | list[str]]:
        return {
            "engine": "webrtc" if self._webrtc_frontend is not None else "legacy",
            "available_engines": ["legacy", "webrtc"] if find_spec("pywebrtc_audio") else ["legacy"],
        }

    def recording_devices(self) -> dict[str, Any]:
        return {
            role: {"device": getattr(stream, "device", None), "sample_rate": getattr(stream, "samplerate", None)}
            for role, stream in (("input", self._in_stream), ("output", self._out_stream))
        } | {"headphones": self.headphones, "headless": self.headless}

    @property
    def last_levels(self) -> tuple[float, float]:
        with self._lock:
            return self._last_mic_rms_db, self._last_spk_rms_db

    @property
    def output_health(self) -> dict[str, int | bool | str]:
        with self._lock:
            return {
                "run_id": self._output_run_id,
                "headless": self.headless,
                "callbacks": self._output_callbacks,
                "active_callbacks": self._active_output_callbacks,
                "underflows": self._output_underflows,
            }

    def start_capture(
        self,
        on_frame: Callable[[np.ndarray, float, float], None],
        *,
        input_device: int | str | None = None,
    ) -> bool:
        self.stop_capture()
        self._on_frame = on_frame
        self._capture_t0 = time.perf_counter()
        self._capture_epoch_ms = trace_ms()
        self._capture_active = True

        if self.headless:
            return True

        try:
            import sounddevice as sd  # type: ignore[import-untyped]

            def _make_cb(capture_sr: int) -> Callable[..., None]:
                resampler = _CaptureResampler(capture_sr, self.input_sample_rate) if capture_sr != self.input_sample_rate else None
                pending = np.empty(0, dtype=np.float32)

                def _in_cb(indata: np.ndarray, _frames: int, _time_info: Any, _status: Any) -> None:
                    nonlocal pending
                    on_frame = self._on_frame
                    if not self._capture_active or on_frame is None or not indata.size:
                        return
                    mono = np.asarray(indata[:, 0], dtype=np.float32)
                    recording = self.interruption_recording
                    if recording:
                        adc_delay = max(0.0, _time_info.currentTime - _time_info.inputBufferAdcTime) if _time_info else 0.0
                        mono_at = time.perf_counter() - adc_delay
                        recording.audio("mic", mono, capture_sr, mono_at, str(_status or ""))
                    if resampler is not None:
                        mono = resampler.process(mono)
                    leading_samples = pending.size
                    if pending.size:
                        mono = np.concatenate((pending, mono))
                    end = mono.size - mono.size % self.frame_samples
                    pending = mono[end:].copy()
                    pts_ms = (time.perf_counter() - self._capture_t0) * 1000.0
                    capture_delay = (
                        max(0.0, _time_info.currentTime - _time_info.inputBufferAdcTime)
                        if self._webrtc_frontend is not None else 0.0
                    )
                    for offset in range(0, end, self.frame_samples):
                        processed = self._apply_aec_attenuation(mono[offset : offset + self.frame_samples], capture_delay)
                        rms_db = compute_rms_db(processed)
                        with self._lock:
                            self._last_mic_rms_db = rms_db
                        pcm16 = np.clip(processed * 32767.0, -32768, 32767).astype("<i2")
                        if recording:
                            first_sample = mono_at + (offset - leading_samples) / self.input_sample_rate
                            recording.audio("processed", pcm16, self.input_sample_rate, first_sample)
                        frame_pts_ms = pts_ms - (mono.size - offset - self.frame_samples) * 1000 / self.input_sample_rate
                        on_frame(pcm16, frame_pts_ms, rms_db)

                return _in_cb

            try:
                self._in_stream = sd.InputStream(
                    samplerate=self.input_sample_rate,
                    blocksize=self.frame_samples,
                    channels=1,
                    dtype="float32",
                    device=input_device,
                    callback=_make_cb(self.input_sample_rate),
                )
                self._in_stream.start()
            except Exception:
                self.stop_capture()
                dev_info = sd.query_devices(input_device, "input")
                self._on_frame = on_frame
                self._capture_active = True
                native_sr = int(dev_info.get("default_samplerate", 48000))
                native_block = max(128, int(round(native_sr * self.frame_samples / self.input_sample_rate)))
                self._in_stream = sd.InputStream(
                    samplerate=native_sr,
                    blocksize=native_block,
                    channels=1,
                    dtype="float32",
                    device=input_device,
                    callback=_make_cb(native_sr),
                )
                self._in_stream.start()
            logger.info(
                "Opened microphone at %.1f Hz (processing at %d Hz)",
                self._in_stream.samplerate, self.input_sample_rate,
            )
            return True
        except Exception as exc:
            self.stop_capture()
            logger.warning("Failed to open audio input stream: %s", exc)
            return False

    def stop_capture(self) -> None:
        self._capture_active = False
        self._on_frame = None
        stream = self._in_stream
        self._in_stream = None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass

    def ensure_output_stream(self, *, output_device: int | str | None = None) -> bool:
        if self.headless:
            return True
        if self._out_stream is not None:
            if output_device == self._output_device and self._out_stream.active:
                return True
            if not self._out_stream.closed:
                self._out_stream.close()
            self._out_stream = None
        try:
            import sounddevice as sd  # type: ignore[import-untyped]

            try:
                dev_info = sd.query_devices(output_device, "output")
                native_sr = int(dev_info.get("default_samplerate", self.output_sample_rate))
                max_ch = int(dev_info.get("max_output_channels", 1))
            except Exception:
                native_sr = self.output_sample_rate
                max_ch = 1

            candidates: list[tuple[int, int]] = []
            if max_ch >= 2:
                candidates.append((native_sr, 2))
            candidates.append((native_sr, 1))
            if native_sr != self.output_sample_rate:
                if max_ch >= 2:
                    candidates.append((self.output_sample_rate, 2))
                candidates.append((self.output_sample_rate, 1))

            last_err: Exception | None = None
            for sr, ch in candidates:
                try:
                    def _make_out_cb(channels: int, rate: int) -> Callable[..., None]:
                        def _out_cb(outdata: np.ndarray, frames: int, _time_info: Any, status: Any) -> None:
                            dac_delay = (
                                max(0.0, _time_info.outputBufferDacTime - _time_info.currentTime)
                                if _time_info is not None else 0.0
                            )
                            recording = self.interruption_recording
                            spans = [] if recording else None
                            buf = self._pull_output_samples(
                                frames,
                                spans,
                                output_underflow=bool(status.output_underflow),
                                output_start_ms=trace_ms() + dac_delay * 1000,
                            )
                            if recording:
                                submitted_at = time.perf_counter() + dac_delay
                                recording.audio("output", buf, rate, submitted_at, str(status))
                                for span in spans or ():
                                    recording.push("event", dict(type="playback.submitted", component="audio",
                                                                generation_id=span.generation_id,
                                                                frames=span.stop - span.start, rate=rate),
                                                   submitted_at + span.start / rate)
                            outdata[:, 0] = buf
                            if channels > 1:
                                outdata[:, 1] = buf
                            frontend = self._webrtc_frontend
                            if frontend is not None and self.aec_active:
                                frontend.render(buf, rate, dac_delay)
                        return _out_cb

                    stream = sd.OutputStream(
                        samplerate=sr,
                        blocksize=max(128, int(sr * 0.02)),
                        channels=ch,
                        dtype="float32",
                        device=output_device,
                        callback=_make_out_cb(ch, sr),
                    )
                    stream.start()
                    self._out_stream = stream
                    self._output_device = output_device
                    self._out_sample_rate = sr
                    return True
                except Exception as exc:
                    last_err = exc
            logger.warning("Failed to open audio output stream: %s", last_err)
            self._out_stream = None
            return False
        except Exception as exc:
            logger.warning("Audio output unavailable: %s", exc)
            self._out_stream = None
            return False

    def enqueue_tts_pcm24k(
        self,
        pcm16: np.ndarray,
        *,
        turn_id: str,
        generation_id: str,
        generation_tag: int,
        char_start: int,
        char_end: int,
        sample_rate: int | None = None,
        output_device: int | str | None = None,
        sentence_index: int | None = None,
        trace_id: str | None = None,
    ) -> HardwarePlaybackCursor:
        if not self.ensure_output_stream(output_device=output_device):
            raise RuntimeError("无法打开扬声器，请检查系统默认音频输出设备。")
        arr = np.asarray(pcm16, dtype=np.int16).reshape(-1).astype(np.float32) / 32768.0
        if arr.size == 0:
            return self.current_cursor()
        src_sr = sample_rate or self.output_sample_rate
        dst_sr = self._out_sample_rate
        if src_sr != dst_sr and src_sr > 0 and dst_sr > 0:
            target_len = max(1, int(round(arr.size * dst_sr / src_sr)))
            xp = np.linspace(0.0, 1.0, arr.size, dtype=np.float32)
            x_new = np.linspace(0.0, 1.0, target_len, dtype=np.float32)
            arr = np.interp(x_new, xp, arr).astype(np.float32)
        with self._lock:
            if generation_id != self._generation_id:
                self._turn_id = turn_id
                self._generation_id = generation_id
                self._played_samples = 0
                self._played_char_index = char_start
            self._queue.append(
                _PlaybackSegment(
                    pcm_f32=arr,
                    turn_id=turn_id,
                    generation_id=generation_id,
                    generation_tag=generation_tag,
                    char_start=char_start,
                    char_end=max(char_start, char_end),
                    sentence_index=sentence_index,
                    trace_id=trace_id,
                )
            )
            if self._mode == "idle":
                self._mode = "playing"
                self._gain = 1.0
            return self._cursor_locked()

    def duck(self, gain: float = 0.15) -> HardwarePlaybackCursor:
        with self._lock:
            if self._mode in ("playing", "ducked"):
                self._mode = "ducked"
                self._gain = float(np.clip(gain, 0.0, 1.0))
            return self._cursor_locked()

    def pause(self) -> HardwarePlaybackCursor:
        with self._lock:
            if self._mode in ("playing", "ducked"):
                self._mode = "paused"
            return self._cursor_locked()

    def resume(self) -> HardwarePlaybackCursor:
        with self._lock:
            if self._queue:
                self._mode = "playing"
                self._gain = 1.0
            else:
                self._mode = "idle"
            return self._cursor_locked()

    def cancel(self, generation_tag: int | None = None) -> HardwarePlaybackCursor:
        with self._lock:
            if generation_tag is None or generation_tag <= 0:
                self._queue.clear()
            else:
                self._queue = deque(
                    seg for seg in self._queue if seg.generation_tag != generation_tag
                )
            cursor = self._cursor_locked()
            if not self._queue:
                self._mode = "idle"
                self._gain = 1.0
                self._last_spk_rms = 0.0
                self._last_spk_rms_db = -90.0
                cursor.mode = "idle"
            return cursor

    def current_cursor(self) -> HardwarePlaybackCursor:
        with self._lock:
            return self._cursor_locked()

    def capture_timestamp_ms(self, pts_ms: float) -> float:
        return self._capture_epoch_ms + pts_ms

    def take_trace_onsets(self) -> list[tuple[str, int, float]]:
        with self._lock:
            onsets = list(self._trace_onsets)
            self._trace_onsets.clear()
            return onsets

    def drain_software_output(self, num_samples: int, *, spans: list[SoftwarePlaybackSpan] | None = None) -> np.ndarray:
        """Advances playback queue deterministically in headless tests without hardware."""
        pcm = self._pull_output_samples(num_samples, spans)
        frontend = self._webrtc_frontend
        if frontend is not None and self.aec_active:
            frontend.render(pcm, self._out_sample_rate)
        return pcm

    def close(self) -> None:
        self.stop_capture()
        self.cancel()
        out = self._out_stream
        self._out_stream = None
        if out is not None:
            try:
                out.stop()
                out.close()
            except Exception:
                pass

    def _apply_aec_attenuation(self, mic_f32: np.ndarray, capture_delay: float = 0.0) -> np.ndarray:
        if not self.aec_enabled:
            return mic_f32
        frontend = self._webrtc_frontend
        if frontend is not None:
            return frontend.capture(mic_f32, capture_delay, aec_active=self.aec_active)
        if not self.aec_active:
            return mic_f32
        with self._lock:
            spk_rms = self._last_spk_rms
            active = self._mode in ("playing", "ducked")
        if not active or spk_rms < 1e-4:
            return mic_f32
        mic_rms = float(np.sqrt(np.mean(mic_f32 * mic_f32) + 1e-12))
        if mic_rms < spk_rms * 0.75:
            return mic_f32 * 0.08
        return mic_f32

    def _pull_output_samples(
        self,
        frames: int,
        spans: list[SoftwarePlaybackSpan] | None = None,
        *,
        output_underflow: bool | None = None,
        output_start_ms: float | None = None,
    ) -> np.ndarray:
        out = np.zeros(frames, dtype=np.float32)
        with self._lock:
            playing = self._mode in ("playing", "ducked") and bool(self._queue)
            if output_underflow is not None:
                self._output_callbacks += 1
                self._active_output_callbacks += int(playing)
                self._output_underflows += int(output_underflow)
            if not playing:
                self._last_spk_rms = 0.0
                self._last_spk_rms_db = -90.0
                if not self._queue and self._mode != "paused":
                    self._mode = "idle"
                return out

            written = 0
            while written < frames and self._queue:
                seg = self._queue[0]
                remaining = seg.pcm_f32.size - seg.consumed_samples
                take = min(frames - written, remaining)
                chunk = seg.pcm_f32[seg.consumed_samples : seg.consumed_samples + take]
                out[written : written + take] = chunk * self._gain
                if output_start_ms is not None and seg.trace_id is not None and seg.sentence_index is not None:
                    key = (seg.trace_id, seg.sentence_index)
                    if key != self._last_trace_onset:
                        audible = np.flatnonzero(np.abs(out[written : written + take]) > 0.005)
                        if audible.size:
                            onset_ms = output_start_ms + (written + int(audible[0])) * 1000 / self._out_sample_rate
                            self._trace_onsets.append((*key, onset_ms))
                            self._last_trace_onset = key
                if spans is not None:
                    spans.append(SoftwarePlaybackSpan(written, written + take, seg.generation_id, seg.sentence_index))
                seg.consumed_samples += take
                written += take
                self._played_samples += take

                ratio = seg.consumed_samples / max(1, seg.pcm_f32.size)
                seg_char = seg.char_start + int(ratio * (seg.char_end - seg.char_start))
                self._played_char_index = max(self._played_char_index, seg_char)

                if seg.consumed_samples >= seg.pcm_f32.size:
                    self._played_char_index = max(self._played_char_index, seg.char_end)
                    self._queue.popleft()

            if not self._queue and self._mode in ("playing", "ducked"):
                self._mode = "idle"
                self._gain = 1.0

            self._last_spk_rms = float(np.sqrt(np.mean(out * out) + 1e-12))
            self._last_spk_rms_db = compute_rms_db(out)
            return out

    def _cursor_locked(self) -> HardwarePlaybackCursor:
        dur_ms = (self._played_samples / max(1, self._out_sample_rate)) * 1000.0
        return HardwarePlaybackCursor(
            turn_id=self._turn_id,
            generation_id=self._generation_id,
            played_samples=self._played_samples,
            played_duration_ms=round(dur_ms, 2),
            played_char_index=self._played_char_index,
            mode=self._mode,
        )
