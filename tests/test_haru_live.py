import ctypes as ct
import json
import os
from queue import Empty
from threading import Event
from unittest.mock import Mock

import numpy as np
import pytest

from inference import haru_live


@pytest.fixture
def setup_haru(monkeypatch, tmp_path):
    calls = []
    device = Mock(spec=haru_live.LocalAudioDaemon)
    device.headphones = False
    device.auto_gain_control = True
    device.audio_frontend_info.return_value = {"available_engines": ["legacy", "webrtc"]}
    device.close.side_effect = lambda: calls.append("closed")
    dialogue = Mock(spec=haru_live.HaruDialogue)
    dialogue.check_realtime.side_effect = lambda: calls.append("probe")
    dialogue.start.side_effect = lambda: calls.append("started")
    dialogue.push.return_value = False
    vad = Mock()
    vad.score_frame.return_value = 1.0
    monkeypatch.setattr(haru_live, "_wasapi", lambda: {"default_input_device": 2, "default_output_device": 3})
    monkeypatch.setattr(haru_live, "input_devices", lambda direction: {"Headset": 7, "Speakers": 9})
    monkeypatch.setattr(haru_live, "LocalAudioDaemon", Mock(return_value=device))
    monkeypatch.setattr(haru_live, "HaruDialogue", Mock(return_value=dialogue))
    monkeypatch.setattr(haru_live, "StreamingVAD", lambda: vad)

    def run(name=None, output=None, *, restart=None):
        haru_live.run(tmp_path / "speech.dll", tmp_path / "haru.gguf", name, output, restart=restart)

    return run, device, dialogue, vad, calls


@pytest.mark.parametrize(("name", "output", "mic", "speaker"), [(None, None, 2, 3), ("Headset", "Speakers", 7, 9)])
def test_ready_only_after_capture(setup_haru, capsys, name, output, mic, speaker):
    run, device, dialogue, _, calls = setup_haru
    mic_frame = np.arange(960, dtype=np.int16)

    def capture(callback, *, input_device):
        calls.append(input_device)
        assert capsys.readouterr().out == ""
        callback(mic_frame, 0, -30)
        return True

    device.start_capture.side_effect = capture
    run(name, output)
    assert calls == ["probe", "started", mic, "closed"]
    assert json.loads(capsys.readouterr().out) == {
        "kind": "ready", "input": name or "系统默认", "output": output or "系统默认",
    }
    device.ensure_output_stream.assert_called_once_with(output_device=speaker)
    device.set_playback_profile.assert_called_once_with(None, speaker)
    device.set_audio_frontend.assert_called_once_with("legacy", noise_suppression=False, auto_gain_control=False)
    assert dialogue.push.call_args.args[0] is mic_frame


def test_missing_device_does_not_load_model(setup_haru):
    run, _, _, _, calls = setup_haru
    with pytest.raises(RuntimeError, match="找不到麦克风"):
        run("Disconnected")
    with pytest.raises(RuntimeError, match="找不到输出设备"):
        run(output="Disconnected")
    assert not calls


def test_manual_restart_reuses_weights_and_discards_pending_audio(setup_haru, capsys):
    run, device, dialogue, _, _ = setup_haru
    restart = Event()
    frames = []

    def capture(cb, **_):
        cb(np.full(960, dialogue.start.call_count, dtype=np.int16), 0, -30)
        cb(np.full(960, 99, dtype=np.int16), 20, -30)
        return True

    def push(frame):
        frames.append(int(frame[0]))
        haru_live.HaruDialogue.call_args.args[2](np.full(3200, 5000, dtype=np.int16))
        if len(frames) == 1:
            restart.set()
            return True
        return False

    device.start_capture.side_effect = capture
    dialogue.push.side_effect = push
    run("Headset", "Speakers", restart=restart)
    assert frames == [1, 2]
    assert not restart.is_set()
    haru_live.HaruDialogue.assert_called_once()
    dialogue.check_realtime.assert_called_once()
    device.stop_capture.assert_called_once()
    device.cancel.assert_called_once()
    assert [c.kwargs["generation_id"] for c in device.enqueue_tts_pcm24k.call_args_list] == ["haru-1", "haru-2"]
    assert [json.loads(line) for line in capsys.readouterr().out.splitlines()] == [
        {"kind": "ready", "input": "Headset", "output": "Speakers"}
    ] * 2


@pytest.mark.parametrize("data", [b"", b"x", b"R"])
def test_control_pipe_only_restarts_on_explicit_request(data):
    read_fd, write_fd = os.pipe()
    with os.fdopen(read_fd, "rb") as source:
        with os.fdopen(write_fd, "wb") as sink:
            sink.write(data)
        restart = Event()
        haru_live._read_controls(source.fileno(), restart)
        assert restart.is_set() == (data == b"R")


@pytest.mark.parametrize(("free_mib", "reject"), [(3072, True), (3073, False), (6000, False)])
def test_gpu_budget_skips_cpu_and_defers_marginal_pressure_to_timing(free_mib, reject):
    dll, weights = Mock(), Mock()
    weights.stat.return_value.st_size = 5120 << 20
    dll.speech_device_count.return_value = 2

    def kind(index, result):
        ct.cast(result, ct.POINTER(ct.c_int))[0] = index
        return 0

    def memory(index, total, free):
        assert index == 1
        ct.cast(total, ct.POINTER(ct.c_uint64))[0] = 8192 << 20
        ct.cast(free, ct.POINTER(ct.c_uint64))[0] = free_mib << 20
        return 0

    dll.speech_device_get_kind.side_effect = kind
    dll.speech_device_memory.side_effect = memory
    if reject:
        with pytest.raises(RuntimeError, match="当前可用显存"):
            haru_live._check_gpu_memory(dll, weights)
    else:
        haru_live._check_gpu_memory(dll, weights)
    dll.speech_device_memory.assert_called_once()


def test_headset_without_webrtc_keeps_input_level(setup_haru):
    run, device, dialogue, _, _ = setup_haru
    device.headphones = True
    device.audio_frontend_info.return_value = {"available_engines": ["legacy"]}
    device.set_audio_frontend.side_effect = lambda _, **kw: setattr(device, "auto_gain_control", kw["auto_gain_control"])
    signal = np.full(960, 652, dtype=np.int16)
    device.start_capture.side_effect = lambda callback, **kw: callback(signal, 0, -34) or True
    run()
    assert dialogue.push.call_args.args[0] is signal


def test_probe_failure_never_opens_audio_or_signals_ready(setup_haru, capsys):
    run, device, dialogue, _, calls = setup_haru
    dialogue.check_realtime.side_effect = RuntimeError("too slow")
    with pytest.raises(RuntimeError, match="too slow"):
        run()
    assert calls == ["closed"]
    device.start_capture.assert_not_called()
    device.ensure_output_stream.assert_not_called()
    assert capsys.readouterr().out == ""


def test_no_frames_and_overflow_do_not_signal_ready(setup_haru, capsys, monkeypatch):
    run, device, _, _, _ = setup_haru
    monkeypatch.setattr(haru_live.Queue, "get", Mock(side_effect=Empty))
    with pytest.raises(RuntimeError, match="未返回音频"):
        run()

    def burst(capture, **kwargs):
        for i in range(51):
            capture(np.zeros(960, dtype=np.int16), i * 20, -90)
        return True

    device.start_capture.side_effect = burst
    with pytest.raises(RuntimeError, match="积压"):
        run()
    assert capsys.readouterr().out == ""


def test_first_speech_preserves_onset_then_passes_silence(setup_haru, monkeypatch, capsys):
    run, device, dialogue, vad, _ = setup_haru
    # Three seconds of digital silence, quiet onset, then silence within a live conversation.
    frames = [np.zeros(960, dtype=np.int16)] * 150 + [np.full(960, 200, dtype=np.int16)] * 2
    frames.extend([frames[0]] * 23)
    vad.score_frame.side_effect = [0.0] * 151 + [1.0] + [0.0] * 23
    device.headphones = True
    device.audio_frontend_info.return_value["engine"] = "webrtc"
    monkeypatch.setattr(haru_live.Queue, "get", Mock(side_effect=frames))
    dialogue.push.side_effect = [True] * 42 + [False]
    run()
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(events) == 8 and events[0]["kind"] == "ready"
    assert events[-2] == {
        "kind": "level", "dbfs": -90, "silent": True, "detected": False, "outputDbfs": -90, "played": False,
        "waiting": False,
    }
    assert not events[-1]["silent"] and events[-1]["dbfs"] > -60 and events[-1]["detected"]
    assert [int(call.args[0][0]) for call in dialogue.push.call_args_list] == [0] * 18 + [100, 100] + [0] * 23
    assert vad.score_frame.call_count == len(frames)
    device.set_audio_frontend.assert_called_once_with("webrtc", noise_suppression=True, auto_gain_control=True)


def test_default_names_and_playback_advance_are_reported_separately(setup_haru, monkeypatch, capsys):
    run, device, dialogue, _, _ = setup_haru
    monkeypatch.setattr(haru_live, "_wasapi", lambda: {"default_input_device": 7, "default_output_device": 9})
    monkeypatch.setattr(haru_live.Queue, "get", lambda *a, **kw: np.full(960, 200, dtype=np.int16))
    count = 0

    def push(_):
        nonlocal count
        count += 1
        play = haru_live.HaruDialogue.call_args.args[2]
        if count == 10:
            play(np.full(3200, 4, dtype=np.int16))
        if count == 30:
            play(np.full(3200, 4000, dtype=np.int16))
        device.current_cursor.return_value.played_duration_ms = 133.33 if count < 60 else 266.67
        return count < 75

    dialogue.push.side_effect = push
    run()
    ready, noise, pending, played = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert ready == {"kind": "ready", "input": "Headset", "output": "Speakers"}
    assert noise["detected"] and noise["outputDbfs"] < -70 and not noise["played"]
    assert pending["outputDbfs"] > -20 and not pending["played"]
    assert played["played"] and played["outputDbfs"] == -90


def test_stalled_output_fails_instead_of_waiting_in_silence(setup_haru, monkeypatch):
    run, device, dialogue, _, calls = setup_haru
    monkeypatch.setattr(haru_live.Queue, "get", lambda *a, **kw: np.full(960, 200, dtype=np.int16))
    device.current_cursor.return_value.played_duration_ms = 0

    def push(_):
        if dialogue.push.call_count == 1:
            haru_live.HaruDialogue.call_args.args[2](np.full(3200, 3000, dtype=np.int16))
        return dialogue.push.call_count < 100

    dialogue.push.side_effect = push
    with pytest.raises(RuntimeError, match="Speakers.*停止播放"):
        run(output="Speakers")
    assert calls[-1] == "closed"


def test_later_silent_turn_is_reported_until_model_speaks_again(setup_haru, monkeypatch, capsys):
    run, device, dialogue, vad, _ = setup_haru
    speech = np.full(960, 3000, dtype=np.int16)
    silence = np.zeros_like(speech)
    frames = [speech] * 20 + [silence] * 80 + [speech] * 20 + [silence] * 230
    monkeypatch.setattr(haru_live.Queue, "get", Mock(side_effect=frames))
    vad.score_frame.side_effect = [float(frame.any()) for frame in frames]

    def push(_):
        count = dialogue.push.call_count
        play = haru_live.HaruDialogue.call_args.args[2]
        if count in (30, 330):
            play(np.full(3200, 4000, dtype=np.int16))
        if count == 300:
            play(np.full(3200, 50, dtype=np.int16))  # Low-level noise is not a reply.
        device.current_cursor.return_value.played_duration_ms = count * 20
        return count < len(frames)

    dialogue.push.side_effect = push
    run()
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()][1:]
    assert not any(e["waiting"] for e in events[:-2])
    assert events[-2]["waiting"] and events[-2]["played"]
    assert not events[-1]["waiting"]
    assert dialogue.push.call_count == len(frames)


@pytest.mark.parametrize("closed", [False, True])
def test_same_device_reopens_an_inactive_output_stream(monkeypatch, closed):
    import sounddevice as sd

    stopped = Mock(active=False, closed=closed)
    active = Mock(active=True, closed=False)
    create = Mock(side_effect=[stopped, active])
    monkeypatch.setattr(sd, "OutputStream", create)
    monkeypatch.setattr(sd, "query_devices", lambda *_: {"default_samplerate": 48000, "max_output_channels": 2})
    audio = haru_live.LocalAudioDaemon()
    try:
        for _ in range(3):
            assert audio.ensure_output_stream(output_device=9)
        assert create.call_count == 2
        assert stopped.close.call_count == int(not closed)
        active.start.assert_called_once()
    finally:
        audio.close()


@pytest.mark.parametrize("peak", [-32768, -9, 9])
def test_playback_recovers_from_silent_backlog_without_clipping_speech(setup_haru, peak):
    run, device, dialogue, _, _ = setup_haru
    quiet = np.full(3200, -8, dtype=np.int16)
    speech = quiet.copy()
    speech[-1] = peak
    device.start_capture.side_effect = lambda callback, **kw: callback(quiet[:960], 0, -72) or True

    def burst(_):
        play = haru_live.HaruDialogue.call_args.args[2]
        device.current_cursor.return_value.played_duration_ms = 0
        for _ in range(4):
            play(quiet)
        # The output device has consumed 40 ms, even if its native rate is 48 kHz.
        device.current_cursor.return_value.played_duration_ms = 40
        play(quiet)
        play(speech)
        play(quiet)
        play(speech)
        return False

    dialogue.push.side_effect = burst
    run()
    sent = [call.args[0] for call in device.enqueue_tts_pcm24k.call_args_list]
    assert [x.size for x in sent] == [3200, 3200, 3200, 960, 3200, 3200, 3200]
    np.testing.assert_array_equal(np.concatenate(sent[-3:]), np.concatenate([speech, quiet, speech]))


def test_playback_keeps_silence_at_normal_cadence(setup_haru):
    run, device, dialogue, _, _ = setup_haru
    quiet = np.zeros(3200, dtype=np.int16)
    device.start_capture.side_effect = lambda callback, **kw: callback(quiet[:960], 0, -90) or True

    def stream(_):
        play = haru_live.HaruDialogue.call_args.args[2]
        for i in range(8):
            device.current_cursor.return_value.played_duration_ms = i * 1000 / 7.5
            play(quiet)
        return False

    dialogue.push.side_effect = stream
    run()
    assert [c.args[0].size for c in device.enqueue_tts_pcm24k.call_args_list] == [3200] * 8


@pytest.mark.parametrize(("mode", "sizes"), [("playing", [3200] * 3), ("idle", [3200] * 4)])
def test_playback_retains_recovery_buffer_after_speech_runs_dry(setup_haru, mode, sizes):
    run, device, dialogue, _, _ = setup_haru
    speech = np.full(3200, 100, dtype=np.int16)
    device.start_capture.side_effect = lambda callback, **kw: callback(speech[:960], 0, -50) or True

    def recover(_):
        play = haru_live.HaruDialogue.call_args.args[2]
        play(speech)
        device.current_cursor.return_value.mode = mode
        play(speech)
        device.current_cursor.return_value.played_duration_ms = 2000 / 7.5
        for _ in range(4):
            play(np.zeros_like(speech))
        return False

    dialogue.push.side_effect = recover
    run()
    assert [c.args[0].size for c in device.enqueue_tts_pcm24k.call_args_list[2:]] == sizes


@pytest.mark.parametrize(("times", "fails", "steps"), [([0, 0.4], False, 7), ([0, 1, 1, 1.7], False, 13),
                                                        ([0, 1, 1, 2], True, 13)])
def test_probe_retries_only_slow_batches_and_frees_dialogue(monkeypatch, times, fails, steps):
    dialogue = object.__new__(haru_live.HaruDialogue)
    dialogue.request = object()
    dialogue.dll = Mock()
    dialogue.dll.speech_dialogue_start.return_value = 0
    dialogue.dll.speech_dialogue_push.return_value = 0
    monkeypatch.setattr(haru_live.time, "perf_counter", Mock(side_effect=times))
    if fails:
        with pytest.raises(RuntimeError, match="跟不上录音"):
            dialogue.check_realtime()
    else:
        dialogue.check_realtime()
    dialogue.dll.speech_dialogue_free.assert_called_once()
    assert dialogue.dll.speech_dialogue_start.call_args.args[1] == 24000
    assert dialogue.dll.speech_dialogue_push.call_count == steps
    assert dialogue.dll.speech_dialogue_push.call_args.args[-1] == 3200
