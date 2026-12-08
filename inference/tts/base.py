"""Abstract streaming TTS backend interface."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(slots=True)
class TTSChunk:
    chunk_index: int
    pcm16: np.ndarray
    sample_rate: int
    char_start: int
    char_end: int
    duration_ms: float
    ttfa_ms: float


async def chunk_pcm16(
    pcm16: np.ndarray, sample_rate: int, chunk_samples: int, char_count: int,
    base_char_start: int, started: float, cancel_event: asyncio.Event | None,
) -> AsyncIterator[TTSChunk]:
    for index, offset in enumerate(range(0, pcm16.size, chunk_samples)):
        if cancel_event is not None and cancel_event.is_set():
            return
        end = min(offset + chunk_samples, pcm16.size)
        yield TTSChunk(
            chunk_index=index,
            pcm16=pcm16[offset:end],
            sample_rate=sample_rate,
            char_start=base_char_start + int((offset / pcm16.size) * char_count),
            char_end=base_char_start + int((end / pcm16.size) * char_count),
            duration_ms=(end - offset) * 1000.0 / sample_rate,
            ttfa_ms=(time.perf_counter() - started) * 1000.0 if index == 0 else 0.0,
        )
        await asyncio.sleep(0)


class StreamingTTSBackend(Protocol):
    model_id: str
    sample_rate: int

    def synthesize_stream(
        self,
        text: str,
        *,
        base_char_start: int,
        speaker_profile: str = "default",
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[TTSChunk]: ...

    def load_checkpoint(self, checkpoint_path: str | None) -> None: ...
