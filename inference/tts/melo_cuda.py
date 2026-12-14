"""Isolate the CUDA ORT DLL from the CPU VAD/ASR runtime on Windows."""
from __future__ import annotations

import multiprocessing
import os
from multiprocessing.connection import Connection
from pathlib import Path
from threading import Lock

import numpy as np


def _serve(pipe: Connection, model_dir: Path, library: Path, cuda_bin: Path) -> None:
    import ctypes
    import torch

    with (pipe, os.add_dll_directory(str(library)), os.add_dll_directory(str(cuda_bin)),
          os.add_dll_directory(str(Path(torch.__file__).parent / "lib"))):
        native = ctypes.WinDLL(str(library / "onnxruntime.dll"))
        from inference.tts.sherpa_onnx_tts import SherpaOnnxTTS

        if ctypes.WinDLL("onnxruntime.dll")._handle != native._handle:
            raise RuntimeError("Incompatible ONNX Runtime already loaded")
        engine = SherpaOnnxTTS(model_dir, provider="cuda", num_threads=2)
        while True:
            try:
                text, speaker = pipe.recv()
            except EOFError:
                return
            pcm = engine.generate_pcm16(text, speaker_id=speaker)
            if not ctypes.windll.kernel32.GetModuleHandleW("onnxruntime_providers_cuda.dll"):
                raise RuntimeError("CUDA provider failed to load")
            pipe.send((engine.sample_rate, pcm))


class MeloCudaWorker:
    def __init__(self, model_dir: Path, sample_rate: int):
        library = Path(__file__).resolve().parents[2] / "models" / "local-voice" / "ort"
        toolkit = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "NVIDIA GPU Computing Toolkit" / "CUDA"
        cufft = next(toolkit.glob("v13.*/bin/x64/cufft64_12.dll"), None)
        if not cufft or not (library / "onnxruntime_providers_cuda.dll").is_file():
            raise FileNotFoundError("Melo CUDA dependencies unavailable")
        self.rate = sample_rate
        self.lock = Lock()
        ctx = multiprocessing.get_context("spawn")
        self.pipe, child = ctx.Pipe()
        self.process = ctx.Process(target=_serve, args=(child, model_dir, library, cufft.parent), daemon=True)
        self.process.start()
        child.close()
        try:
            self.generate("你好", 0, timeout=45)
        except Exception:
            self.close()
            raise

    def generate(self, text: str, speaker: int, timeout: float = 8) -> np.ndarray:
        with self.lock:
            self.pipe.send((text, speaker))
            if not self.pipe.poll(timeout):
                raise TimeoutError("CUDA synthesis timed out")
            rate, samples = self.pipe.recv()
            if rate != self.rate or not samples.size:
                raise ValueError("Invalid CUDA audio")
            return samples

    def close(self) -> None:
        self.pipe.close()
        if self.process.is_alive():
            self.process.terminate()
        self.process.join(timeout=2)
