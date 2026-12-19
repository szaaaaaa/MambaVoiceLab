from types import SimpleNamespace

import numpy as np
import pytest

from inference.audio_io import LocalAudioDaemon
from inference.turn_adapter.listener import CUE_TAG, Listener, choose_cue


@pytest.mark.parametrize(("text", "action"), [
    ("每天100元，按30天算一个月30000元，所以我就按这个数继续", "check"),
    ("每天一百块钱，按三十天算，一个月三千块，那我就按这个数继续", None),
    ("十五乘以六等于八十，所以我就按这个数继续", "check"),
    ("7×11=77，所以我就按这个数", None),
    ("7×11=78，所以我就按这个数", "check"),
    ("7.5×11=78，所以我就按这个数", None),
    ("-7×11=78，所以我就按这个数", None),
    ("7×11=78，所以我就按这个数，不对", None),
    ("7×11=78，所以我就按这个数吗？", None),
    ("我以为这次终于解决了", None),
    ("别打断我，试了半天终于跑通了", None),
    ("测试终于跑通了！", "celebrate"),
    ("这两个模型都不错，准备用它来测试", "clarify"),
    ("昨天我把所有录音都重新听了一次，然后", "ack"),
    ("每天100块，按30天算，一个月3万，那我就按这个数算全年。", "check"),
    ("每天100块，按30天算，一个月3千，那我就按这个数算全年。", None),
    ("然后", None),
])
def test_listener_actions(text, action):
    assert choose_cue(text) == action


def test_listener_resumes_revises_and_resets():
    listener = Listener()
    text = "这两天我把所有代码重写了一遍，然后"
    assert listener.observe(text, 3000, 0, True) is None
    assert listener.observe(text, 3160, 160, True) is None
    assert listener.observe(text, 3180, 180, True) == ("suggest", "ack")
    assert listener.observe(text, 3200, 200, True) is None
    assert listener.observe(text, 3220, 0, True) == ("withdraw", "ack")
    assert listener.observe(text, 3500, 280, True) is None
    listener.begin()
    assert listener.observe(text, 4000, 0, True) is None
    assert listener.observe(text, 4180, 180, False) is None
    assert listener.observe(text, 4240, 240, True) is None
    assert listener.observe(text, 4340, 340, True) == ("suggest", "ack")
    assert listener.observe(text + "再说", 4360, 360, True) == ("withdraw", "ack")
    listener.begin()
    assert listener.observe(text, 5000, 0, True) is None
    assert listener.observe(text, 5400, 400, True) is None


@pytest.mark.asyncio
async def test_listener_audio_is_optional_and_separate(monkeypatch):
    async def synthesize(phrase):
        if phrase == "哇！":
            raise RuntimeError("unavailable")
        count = 2400 if phrase == "嗯嗯。" else 24000
        yield SimpleNamespace(sample_rate=24000, pcm16=np.full(count, 800, dtype=np.int16))

    listener = Listener()
    await listener.prepare(SimpleNamespace(synthesize_stream=synthesize))
    assert set(listener.clips) == {"ack"}
    daemon = LocalAudioDaemon(headless=True)
    assert not listener.play("ack", daemon, None, "a")
    daemon.headphones = True
    assert not listener.play("clarify", daemon, None, "a")
    assert listener.play("ack", daemon, None, "a")
    assert daemon.drain_software_output(480).any()
    daemon.cancel(CUE_TAG)
    assert not daemon.drain_software_output(480).any()
    daemon.enqueue_tts_pcm24k(np.full(960, 1200, dtype=np.int16), turn_id="turn", generation_id="reply",
                              generation_tag=3, char_start=0, char_end=1)
    assert not listener.play("ack", daemon, None, "a")
    daemon.cancel(CUE_TAG)
    assert daemon.current_cursor().generation_id == "reply"
    assert daemon.drain_software_output(960).any()
    monkeypatch.setattr(daemon, "ensure_output_stream", lambda **kwargs: False)
    assert not listener.play("ack", daemon, None, "a")


def test_repeated_decode_waits_for_coverage_without_restarting_stability():
    listener = Listener()
    text = "我都把这几个方案分别看了一遍，接下来。"
    assert listener.observe(text, 3000, 0, True) is None
    assert listener.observe(text, 3200, 200, True, covered=False) is None
    assert listener.observe(text, 3260, 260, True, covered=True) == ("suggest", "ack")
    assert listener.observe(text, 3280, 280, True, covered=False) == ("withdraw", "ack")
