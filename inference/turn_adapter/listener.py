"""Opt-in listener cues. A cue never owns a dialogue turn or a Pi generation."""

from __future__ import annotations

import logging
import re
from contextlib import aclosing
from typing import Any

import numpy as np

from inference.audio_io import LocalAudioDaemon

# A clarification needs a complete question. Keep it in shadow until timing is validated.
CUES = {"ack": "嗯嗯。", "celebrate": "哇！", "check": "等等。"}
# Local-only tag outside the wire protocol's uint32 generation space.
CUE_TAG = 1 << 32
_DIGITS = "零一二三四五六七八九"
_NUM = r"(?:[0-9]{1,6}[百千万]?|[一二三四五六七八九]?十[一二三四五六七八九]?|[一二三四五六七八九][百千万]?)"
_PRODUCT = re.compile(rf"({_NUM})(?:乘以|乘|×|\*)({_NUM})(?:等于|=)({_NUM})")
_BUDGET = re.compile(rf"每天({_NUM})(?:元|块钱?)?按?({_NUM})天算一个月({_NUM})(?:元|块钱?)?")
_HOLD = re.compile(r"别插|不要插|别打断|不要打断|先听|让我说完|先别|说完再|不用回|不要回|先不|"
                   r"他说|她说|别人说|转述|假设|如果|比如|不对|等一下|我算|呃|[？?「“\"]")


def _integer(token: str) -> int:
    if token[-1] in "百千万":
        return _integer(token[:-1]) * {"百": 100, "千": 1000, "万": 10000}[token[-1]]
    if token.isascii():
        return int(token)
    if "十" in token:
        tens, units = token.split("十")
        return _DIGITS.index(tens or "一") * 10 + _DIGITS.index(units or "零")
    return _DIGITS.index(token)


def choose_cue(text: str) -> str | None:
    """Only question a verified mismatch when the speaker starts using that result."""
    text = re.sub(r"\s+", "", text).rstrip("。.!！,，")
    if _HOLD.search(text):
        return None
    # Keep decimal points, signs and units intact. Unsupported expressions abstain.
    claim, sep, _ = re.sub(r"，|(?<![0-9]),|,(?![0-9])", "", text).partition("按这个数")
    if sep:
        claim = re.sub(r"(?:所以|那)?(?:我就|我准备|就)?$", "", claim)
        match = _PRODUCT.fullmatch(claim) or _BUDGET.fullmatch(claim)
        if match:
            a, b, stated = map(_integer, match.groups())
            if a * b != stated:
                return "check"
        return None
    if text.endswith(("终于解决了", "终于跑通了", "总算成功了")) and not re.search(r"没|不|以为|还以为", text):
        return "celebrate"
    if "两个模型" in text and text.endswith(("用它来对比", "用它来测试")):
        return "clarify"
    if len(text) >= 12 and text.endswith(("然后", "接下来", "再后来")):
        return "ack"
    return None


class Listener:
    def __init__(self) -> None:
        self.clips: dict[str, tuple[np.ndarray, int]] = {}
        self.engine: Any = None
        self.begin()

    def begin(self) -> None:
        self.text = ""
        self.changed_ms = 0.0
        self.suggested = False
        self.pending: str | None = None
        self.fresh = False
        self.stable_prefix = ""

    async def prepare(self, engine: Any) -> None:
        if self.engine is engine:
            return
        self.engine = engine
        self.clips.clear()
        for action, phrase in CUES.items():
            try:
                async with aclosing(engine.synthesize_stream(phrase)) as stream:
                    chunks = [chunk async for chunk in stream]
                if not chunks:
                    continue
                rate = chunks[0].sample_rate
                pcm = np.concatenate([chunk.pcm16 for chunk in chunks])
                audible = np.flatnonzero(np.abs(pcm.astype(np.int32)) > 160)
                if audible.size and rate > 0:
                    clip = pcm[max(0, audible[0] - rate // 100):audible[-1] + rate // 100 + 1]
                    if 0.08 * rate <= clip.size <= 0.32 * rate:
                        self.clips[action] = clip.copy(), rate
            except Exception:
                logging.getLogger(__name__).warning("Listener cue unavailable: %s", action, exc_info=True)

    def observe(self, text: str, pts_ms: float, silence_ms: float, eligible: bool, *,
                covered: bool = True) -> tuple[str, str] | None:
        revised = text != self.text
        if revised:
            # An extended explanation need not invalidate an unchanged calculation.
            claim, marker, _ = text.partition("按这个数")
            prefix = claim.replace("，", "") + marker if marker else text
            if prefix != self.stable_prefix:
                self.changed_ms = pts_ms
                self.stable_prefix = prefix
            self.text = text
        if not eligible:
            self.changed_ms = pts_ms
        if self.pending and (revised or not eligible or not covered or not silence_ms):
            action, self.pending = self.pending, None
            return "withdraw", action
        if self.suggested or not eligible or not covered or not 180 <= silence_ms <= 380 or pts_ms - self.changed_ms < 160:
            return None
        action = choose_cue(text)
        if action:
            self.suggested = True
            self.pending = action
            return "suggest", action
        return None

    def play(self, action: str, daemon: LocalAudioDaemon, output: int | str | None, trace_id: str) -> bool:
        if action not in self.clips or not daemon.headphones or daemon.current_cursor().mode != "idle":
            return False
        pcm, rate = self.clips[action]
        try:
            daemon.enqueue_tts_pcm24k(
                pcm, turn_id="", generation_id=f"listener:{trace_id}", generation_tag=CUE_TAG,
                char_start=0, char_end=0, sample_rate=rate, output_device=output,
            )
            return True
        except Exception:
            logging.getLogger(__name__).warning("Listener playback failed", exc_info=True)
            return False
