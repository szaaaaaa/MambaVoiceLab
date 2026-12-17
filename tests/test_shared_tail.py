from types import SimpleNamespace

import numpy as np
import pytest

from inference.turn_adapter.shared_tail import SharedTail


def feed(tail, count, voiced=False, level=None, **kwargs):
    if level is None:
        level = float(voiced)
    step = SimpleNamespace(
        feature_source="acoustic_logmel", encoder_taps=np.full((1, 1, 128), level, np.float32),
        partial_text="今天星期几？", covers_voice=True, decoded=False,
    )
    vars(step).update(kwargs)
    for _ in range(count):
        tail.observe(step, voiced, 20)


def test_ready_only_after_voiced_quiet_and_covered_windows():
    tail = SharedTail()
    feed(tail, 20, True)
    feed(tail, 5, covers_voice=False)
    feed(tail, 5)
    assert not tail.ready()
    feed(tail, 1)
    assert tail.ready()
    feed(tail, 1, True)
    assert not tail.ready()
    feed(tail, 9)
    assert not tail.ready()
    feed(tail, 1)
    assert tail.ready()


@pytest.mark.parametrize("change", [
    {"level": 0.15}, {"level": float("nan")}, {"encoder_taps": None},
    {"encoder_taps": np.zeros((1, 1, 80))}, {"feature_source": "asr_encoder"},
    {"partial_text": "几点？"}, {"partial_text": "我想了解一下"}, {"covers_voice": False},
])
def test_uncertain_tail_keeps_original_timeout(change):
    tail = SharedTail()
    feed(tail, 20, True)
    feed(tail, 9)
    feed(tail, 1, **change)
    assert not tail.ready()


def test_statement_requires_another_decode_and_revision_resets_stability():
    tail = SharedTail()
    text = "我今天在家。"
    feed(tail, 20, True, partial_text=text)
    feed(tail, 12, partial_text=text)
    assert not tail.ready()
    feed(tail, 1, partial_text=text, decoded=True)
    assert tail.ready()
    feed(tail, 12, partial_text="我今天在家里。")
    assert not tail.ready()


def test_short_voice_does_not_qualify():
    tail = SharedTail()
    feed(tail, 19, True)
    feed(tail, 24)
    assert not tail.ready()


@pytest.mark.parametrize(("text", "hold"), [
    ("主要分布在哪些？", True), ("我想了解这家公司的。", True), ("这个属于什么？", True),
    ("是的。", False), ("今天星期几？", False), ("主要分布在哪些国家？", False),
])
def test_auto_punctuation_can_hide_an_unfinished_phrase(text, hold):
    tail = SharedTail()
    feed(tail, 20, True, partial_text=text)
    assert tail.may_continue() is hold
