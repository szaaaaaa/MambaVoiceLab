"""Device-free tests of the Pi speech experiment controller."""

import threading
import time

import numpy as np
import pytest

from evaluation.end_to_end.compare_speech_inputs import summarize
from inference.audio_io import LocalAudioDaemon
from inference.experiments.live import Conversation, load_model


class Model:
    sample_rate = 24000

    def reply(self, samples):
        self.input = samples
        yield "text", "北京"
        yield "text", "。"
        yield "audio", np.full(24000, .1, dtype=np.float32)


class TTS:
    sample_rate = 24000

    def generate_pcm16(self, text):
        self.text = text
        return np.full(2400, 8192, dtype=np.int16)


def test_paired_replay_counts_silent_turns_and_rejects_missing_cases():
    cases = [{"id": "one", "reference": "讲讲 encoder"}]
    row = dict(id="one", warmup=False, turns=[dict(user="讲讲因果", interrupted=False)], ms=None,
               events=[], asr_ms=100, asr_audio_s=1, torch_peak_mib=100, input_positions=42, prefill_ms=22)
    report = summarize(cases, [dict(row, warmup=True, ms=10), row])
    assert report["audible"] == 0 and report["sound_ms"] is None
    assert report["asr"]["mean_rtf"] == .1 and report["mixed"]["technical_recall"] == 0
    with pytest.raises(ValueError, match="Missing"):
        summarize(cases, [])
    with pytest.raises(ValueError, match="PCM"):
        summarize(cases, [dict(row, sha256="unrelated")])


def wait(chat, check):
    end = time.monotonic() + 2
    while not check():
        assert time.monotonic() < end
        time.sleep(.005)
        chat.poll()


@pytest.fixture
def chat():
    messages = []
    session = Conversation(Model(), None, lambda _: "仅供显示", LocalAudioDaemon(headless=True), None, messages.append)
    session.messages = messages
    session.vad.score_frame = lambda frame: float(frame[0] > 0)
    yield session
    session.close()


def test_direct_audio_caption_and_barge_in(chat):
    silence = np.zeros(320, dtype=np.int16)
    voice = np.full(320, 16384, dtype=np.int16)
    for frame in [silence] * 20 + [voice] * 5 + [silence] * 15:
        chat.frame(frame)
    assert not chat.turn
    for frame in [voice] * 10 + [silence] * 29:
        chat.frame(frame)
    assert not chat.turn
    chat.frame(silence)
    wait(chat, lambda: not chat.generating and chat.turn["user"] == "仅供显示")
    assert chat.turn["assistant"] == "北京。"
    assert chat.model.input.dtype == np.float32 and chat.model.input.max() == .5
    assert chat.model.input.size == (15 + 4 + 5) * 320
    assert chat.audio.drain_software_output(480).max() == pytest.approx(.1, abs=.001)
    for _ in range(6):
        chat.frame(voice)
    assert chat.audio.current_cursor().mode == "paused"
    assert not chat.audio.drain_software_output(480).any()
    for _ in range(10):
        chat.frame(silence)
    assert chat.turn["interrupted"]
    assert not chat.audio.drain_software_output(480).any()


def test_short_acknowledgment_resumes_same_audio(chat):
    chat.caption = lambda _: "对，对。"
    chat.submit(np.zeros(16000, np.int16))
    wait(chat, lambda: not chat.generating)
    ident = chat.turn["id"]
    for value in [1] * 8 + [0] * 40:
        chat.frame(np.full(320, value, np.int16))
    assert chat.turn["id"] == ident and not chat.turn["interrupted"]
    assert chat.audio.drain_software_output(480).max() > .05


def test_rush_uses_only_local_synthesis(chat):
    chat.tts = TTS()
    chat.submit(np.zeros(16000, np.int16))
    wait(chat, lambda: not chat.generating)
    assert chat.tts.text == "北京。"
    assert chat.audio.drain_software_output(480).max() == .25


def test_text_control_reuses_exactly_one_caption(chat):
    calls = []
    chat.caption = lambda pcm: calls.append(pcm) or "中国的首都在哪？"
    chat.model.text_input = True
    chat.tts = TTS()
    chat.submit(np.zeros(16000, np.int16))
    wait(chat, lambda: not chat.generating)
    assert len(calls) == 1
    assert chat.model.input == chat.turn["user"] == "中国的首都在哪？"
    assert chat.tts.text == "北京。"


def test_empty_text_can_retry_and_asr_failure_is_visible(chat):
    chat.model.text_input = True
    chat.caption = lambda _: ""
    chat.submit(np.zeros(16000, np.int16))
    wait(chat, lambda: not chat.generating)
    assert not hasattr(chat.model, "input")
    assert any("未识别" in e.get("status", "") for e in chat.messages)

    def fail(_):
        raise RuntimeError("offline")

    chat.caption = fail
    chat.submit(np.zeros(16000, np.int16))
    with pytest.raises(RuntimeError, match="SenseVoice 转写失败"):
        wait(chat, lambda: False)
    assert not hasattr(chat.model, "input")


def test_cancel_during_asr_never_sends_stale_transcript(chat):
    entered, release = threading.Event(), threading.Event()

    def blocked(_):
        entered.set()
        assert release.wait(2)
        return "旧问题"

    chat.model.text_input = True
    chat.caption = blocked
    chat.submit(np.zeros(16000, np.int16))
    assert entered.wait(2)
    chat.interrupt()
    release.set()
    chat.pool.submit(lambda: None).result(timeout=2)
    chat.poll()
    assert not hasattr(chat.model, "input")
    assert chat.turn["interrupted"] and chat.turn["user"] != "旧问题"


def test_cancel_in_flight_drops_old_audio_and_text(chat):
    entered, release = threading.Event(), threading.Event()

    def delayed(samples):
        entered.set()
        assert release.wait(2)
        yield "text", "不该显示"
        yield "audio", np.ones(24000, np.float32)

    chat.model.reply = delayed
    chat.submit(np.zeros(8000, np.int16))
    assert entered.wait(2)
    chat.interrupt()
    release.set()
    chat.model = Model()
    chat.submit(np.zeros(8000, np.int16))
    wait(chat, lambda: not chat.generating)
    assert chat.turn["assistant"] == "北京。"
    assert chat.audio.drain_software_output(480).max() < .11


def test_failure_is_visible_without_fallback(chat):
    with pytest.raises(ValueError, match="未知"):
        load_model("other")

    def failure(_):
        raise RuntimeError("推理失败")

    chat.model.reply = failure
    chat.submit(np.zeros(16000, np.int16))
    with pytest.raises(RuntimeError, match="推理失败"):
        wait(chat, lambda: False)


def test_no_audio_reply_allows_retry(chat):
    chat.model.reply = lambda _: iter([])
    chat.submit(np.zeros(16000, np.int16))
    wait(chat, lambda: not chat.generating)
    assert any("没有生成声音" in e.get("status", "") for e in chat.messages)
    chat.model = Model()
    chat.submit(np.zeros(16000, np.int16))
    wait(chat, lambda: not chat.generating)
    assert chat.audible
