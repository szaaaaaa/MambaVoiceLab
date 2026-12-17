"""Native TensorRT 11 Qwen3-TTS 0.6B streaming & offline engine runner."""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections.abc import AsyncIterator, Generator, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np
import tensorrt as trt
import torch

from inference.tts.base import TTSChunk

DEFAULT_MODEL_DIR = (
    r"d:\voice-agent\models\hf_cache\hub\models--Qwen--Qwen3-TTS-12Hz-0.6B-CustomVoice"
    r"\snapshots\85e237c12c027371202489a0ec509ded67b5e4b5"
)


class _CpuTextEmbedding(torch.nn.Module):
    """Keep the vocabulary on CPU and transfer only the rows used by a prompt."""

    def __init__(self, table: torch.nn.Embedding) -> None:
        super().__init__()
        self.table = table

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.table(ids.cpu()).to(ids.device)


class _TrtRunner:
    """Thin zero-copy GPU wrapper around a deserialized TensorRT ICudaEngine."""

    def __init__(self, engine_path: Path, runtime: trt.Runtime) -> None:
        self.engine_path = engine_path
        self.engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine: {engine_path}")
        self.context = self.engine.create_execution_context()
        self.graph: torch.cuda.CUDAGraph | None = None

    def capture(self, stream: torch.cuda.Stream) -> None:
        # All TensorRT bindings are persistent and shapes never change after warmup.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
            self.execute(stream.cuda_stream)
        self.graph = graph

    def bind_static(self, tensors: dict[str, torch.Tensor]) -> None:
        for name, t in tensors.items():
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.context.set_input_shape(name, tuple(t.shape))
            self.context.set_tensor_address(name, int(t.data_ptr()))

    def execute(self, stream_ptr: int) -> None:
        if self.graph is not None:
            self.graph.replay()
            return
        if not self.context.execute_async_v3(stream_ptr):
            raise RuntimeError(f"TensorRT async execution failed: {self.engine_path.name}")


class Qwen3TensorRTTTS:
    """
    Runs Qwen3-TTS-12Hz-0.6B via 3 compiled TensorRT engines:
      1. `code_predictor.engine` (unrolled 15-step RVQ transformer)
      2. `talker_decode.engine`  (28-layer single-token decode transformer)
      3. `vocoder_code2wav.engine` (12Hz RVQ codes -> 24kHz waveform)
    The all-Qwen profile shares the Talker engine between prefill and decode.
    """

    def __init__(
        self,
        trt_dir: str | Path = "models/tts/qwen3_trt",
        *,
        model_dir: str | None = None,
        chunk_frames: int = 12,
        left_context_frames: int = 25,
    ) -> None:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

        self.trt_dir = Path(trt_dir)
        manifest_path = self.trt_dir / "trt_manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"TensorRT manifest not found at {manifest_path}. "
                "Run `scripts/export_qwen3_tts_trt.py` first."
            )
        self.manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.model_dir = model_dir or str(self.manifest.get("model_dir", DEFAULT_MODEL_DIR))
        self.max_seq_len = int(self.manifest["max_seq_len"])
        self.vocoder_static_frames = int(self.manifest["vocoder_static_frames"])
        self.upsample_rate = int(self.manifest["upsample_rate"])
        self.sample_rate = int(self.manifest["sample_rate"])
        self.chunk_frames = chunk_frames
        self.left_context_frames = left_context_frames
        self._streaming_lock = asyncio.Lock()

        # Dedicated non-default CUDA stream so TensorRT enqueueV3 runs with zero implicit sync!
        self._stream = torch.cuda.Stream()

        # Load TensorRT engines
        self._trt_logger = trt.Logger(trt.Logger.WARNING)
        self._trt_runtime = trt.Runtime(self._trt_logger)
        eng_dir = self.trt_dir / "engines"
        self.cp_trt = _TrtRunner(eng_dir / "code_predictor.engine", self._trt_runtime)
        self.talker_trt = _TrtRunner(eng_dir / "talker_decode.engine", self._trt_runtime)
        self.vocoder_trt = _TrtRunner(eng_dir / "vocoder_code2wav.engine", self._trt_runtime)

        # Load the prompt frontend on the host before placing only the required weights on CUDA.
        from faster_qwen3_tts.model import FasterQwen3TTS
        from qwen_tts import Qwen3TTSModel

        shared_gpu = os.getenv("VOICE_AGENT_LOCAL_QWEN_TTS") == "1"
        self.shared_talker = shared_gpu and os.getenv("VOICE_AGENT_SHARED_TALKER") == "1"
        self.trim_followup = self.shared_talker and os.getenv("VOICE_AGENT_TRIM_FOLLOWUP") == "1"
        self.fast_start = self.shared_talker and os.getenv("VOICE_AGENT_QWEN4_FAST_START") == "1"
        self._prompt: torch.Tensor | None = None
        self._qwen = Qwen3TTSModel.from_pretrained(
            self.model_dir,
            dtype=torch.bfloat16,
            device_map="cpu" if shared_gpu else "cuda",
            attn_implementation="sdpa",
        )
        # Free PyTorch speech_tokenizer from VRAM — vocoder runs 100% in TensorRT!
        self._qwen.model.speech_tokenizer = None
        if shared_gpu:
            self._qwen.model.talker.code_predictor = None
            frontend = self._qwen.model.talker.model
            if self.shared_talker:
                # Prompt construction still needs both embeddings and the text projection.
                frontend.layers = torch.nn.ModuleList()
                self._qwen.model.talker.codec_head = None
            table = frontend.text_embedding
            frontend.text_embedding = None
            self._qwen.model.to("cuda")
            frontend.text_embedding = _CpuTextEmbedding(table)
            self._qwen.device = torch.device("cuda")
            self.chunk_frames = 8
        self.shared_gpu = shared_gpu
        torch.cuda.empty_cache()

        self._input_builder = FasterQwen3TTS._build_talker_inputs_local
        self.talker = self._qwen.model.talker.eval()
        cfg = self.talker.config

        L = int(cfg.num_hidden_layers)
        H = int(cfg.hidden_size)
        Hkv = int(cfg.num_key_value_heads)
        D = int(getattr(cfg, "head_dim", H // cfg.num_attention_heads))
        V = int(cfg.vocab_size)
        self.eos_id = int(cfg.codec_eos_token_id)
        self.vocab_size = V

        # Suppress mask for Talker top-level sampling
        self.suppress_mask = torch.zeros(V, dtype=torch.bool, device="cuda")
        for i in range(max(0, V - 1024), V):
            if i != self.eos_id:
                self.suppress_mask[i] = True

        # Pre-allocate & bind static GPU buffers for CodePredictor TRT engine (BF16)
        self.cp_pred_in = torch.empty((1, 2, H), dtype=torch.bfloat16, device="cuda")
        self.cp_gumbel = torch.zeros((1, 15, 50), dtype=torch.float32, device="cuda")
        self.cp_tokens = torch.empty((15,), dtype=torch.int64, device="cuda")
        self.cp_embed_sum = torch.empty((1, 1, H), dtype=torch.bfloat16, device="cuda")
        self.cp_trt.bind_static(
            {
                "pred_input": self.cp_pred_in,
                "gumbel_noise": self.cp_gumbel,
                "codebook_tokens": self.cp_tokens,
                "residual_embed_sum": self.cp_embed_sum,
            }
        )

        # Pre-allocate & bind static GPU buffers for Talker Decode TRT engine (BF16)
        self.tk_in_emb = torch.empty((1, 1, H), dtype=torch.bfloat16, device="cuda")
        self.tk_pos_id = torch.zeros((1, 1), dtype=torch.int64, device="cuda")
        self.tk_attn_mask = torch.empty((1, 1, 1, self.max_seq_len + 1), dtype=torch.bfloat16, device="cuda")
        self.tk_past_k = torch.zeros((L, 1, Hkv, self.max_seq_len, D), dtype=torch.bfloat16, device="cuda")
        self.tk_past_v = torch.zeros((L, 1, Hkv, self.max_seq_len, D), dtype=torch.bfloat16, device="cuda")
        self.tk_logits = torch.empty((1, V), dtype=torch.bfloat16, device="cuda")
        self.tk_hidden_out = torch.empty((1, 1, H), dtype=torch.bfloat16, device="cuda")
        self.tk_new_k = torch.empty((L, 1, Hkv, 1, D), dtype=torch.bfloat16, device="cuda")
        self.tk_new_v = torch.empty((L, 1, Hkv, 1, D), dtype=torch.bfloat16, device="cuda")
        self.talker_trt.bind_static(
            {
                "inputs_embeds": self.tk_in_emb,
                "position_id": self.tk_pos_id,
                "attn_mask": self.tk_attn_mask,
                "past_keys": self.tk_past_k,
                "past_values": self.tk_past_v,
                "logits": self.tk_logits,
                "hidden_out": self.tk_hidden_out,
                "new_keys": self.tk_new_k,
                "new_values": self.tk_new_v,
            }
        )

        # Pre-allocate & bind static GPU buffers for Vocoder TRT engine (strictly causal!)
        self.voc_codes_buf = torch.zeros(
            (1, 16, self.vocoder_static_frames), dtype=torch.int64, device="cuda"
        )
        self.voc_wav_buf = torch.empty(
            (1, 1, self.vocoder_static_frames * self.upsample_rate),
            dtype=torch.float32,
            device="cuda",
        )
        self.vocoder_trt.bind_static({"codes": self.voc_codes_buf, "wav": self.voc_wav_buf})
        if shared_gpu:
            # Run the first decode during startup, without opening an audio device.
            with closing(self.generate_custom_voice_streaming("你好。")) as warmup:
                next(warmup)
            if self.shared_talker:
                self.talker_trt.capture(self._stream)
                self.cp_trt.capture(self._stream)

    def _prepare_prompt(self, text: str, language: str, speaker: str):
        input_texts = [self._qwen._build_assistant_text(text)]
        input_ids = self._qwen._tokenize_texts(input_texts)
        m = self._qwen.model
        tie, tam, tth, tpe = self._input_builder(
            None,
            m=m,
            input_ids=input_ids,
            ref_ids=[None],
            voice_clone_prompt=None,
            languages=[language],
            speakers=[speaker],
            non_streaming_mode=True,
            instruct_ids=[None],
        )
        self.talker.rope_deltas = None
        return tie, tam, tth, tpe

    def _vocode_trt(self, codes_16_t: torch.Tensor, stream_ptr: int) -> torch.Tensor:
        # Strictly causal vocoder: right-pad to vocoder_static_frames, slice exact valid prefix!
        total_t = int(codes_16_t.shape[-1])
        if total_t <= self.vocoder_static_frames:
            self.voc_codes_buf.zero_()
            self.voc_codes_buf[:, :, :total_t].copy_(codes_16_t)
            self.vocoder_trt.execute(stream_ptr)
            return self.voc_wav_buf[0, 0, : total_t * self.upsample_rate].clone()

        pieces: list[torch.Tensor] = []
        chunk_sz = self.vocoder_static_frames - self.left_context_frames
        start = 0
        while start < total_t:
            end = min(start + chunk_sz, total_t)
            ctx = self.left_context_frames if start >= self.left_context_frames else start
            sub = codes_16_t[:, :, start - ctx : end]
            w = self._vocode_trt(sub, stream_ptr)
            pieces.append(w[ctx * self.upsample_rate :])
            start = end
        return torch.cat(pieces, dim=-1)

    def _talker_step(self, embedding: torch.Tensor, pos: int, offset: int, stream_ptr: int) -> None:
        self.tk_in_emb.copy_(embedding)
        self.tk_pos_id.fill_(pos + offset)
        self.talker_trt.execute(stream_ptr)
        self.tk_past_k[:, :, :, pos : pos + 1, :].copy_(self.tk_new_k)
        self.tk_past_v[:, :, :, pos : pos + 1, :].copy_(self.tk_new_v)
        self.tk_attn_mask[0, 0, 0, pos] = 0.0

    def _prefill_trt(self, prompt: torch.Tensor, stream_ptr: int) -> tuple[torch.Tensor, torch.Tensor]:
        # _prepare_prompt always constructs one unpadded sequence. Its positions start at zero.
        length = prompt.shape[1]
        if not 0 < length < self.max_seq_len:
            raise ValueError("Qwen3-TTS 提示过长，请缩短分句")
        start = 0
        if self._prompt is not None:
            # Only identical, causal prefix positions retain valid KV. Always recompute final logits.
            n = min(length - 1, self._prompt.shape[1])
            if n:
                same = (prompt[:, :n] == self._prompt[:, :n]).all(dim=-1)
                start = int(same.int().cumprod(dim=1).sum().item())
        self._prompt = None
        self.tk_attn_mask.fill_(-1e9)
        self.tk_attn_mask[..., :start] = 0
        self.tk_attn_mask[..., self.max_seq_len] = 0
        for pos in range(start, length):
            self._talker_step(prompt[:, pos:pos + 1], pos, 0, stream_ptr)
        self._prompt = prompt
        return self.tk_logits, self.tk_hidden_out.clone()

    def _prefill_torch(self, tie, tam, tth, tpe):
        out = self.talker.forward(
            inputs_embeds=tie,
            attention_mask=tam,
            use_cache=True,
            output_hidden_states=True,
            return_dict=True,
            trailing_text_hidden=tth,
            tts_pad_embed=tpe,
            generation_step=None,
            past_hidden=None,
            past_key_values=None,
        )
        past_kv = out.past_key_values
        past_hidden = out.past_hidden  # [1, 1, H]
        gen_step = int(out.generation_step)

        prefill_len = int(past_kv.layers[0].keys.shape[2])
        self.tk_past_k.zero_()
        self.tk_past_v.zero_()
        for li in range(len(past_kv.layers)):
            self.tk_past_k[li, :, :, :prefill_len, :].copy_(past_kv.layers[li].keys)
            self.tk_past_v[li, :, :, :prefill_len, :].copy_(past_kv.layers[li].values)

        self.tk_attn_mask.fill_(-1e9)
        self.tk_attn_mask[:, :, :, :prefill_len] = 0.0
        if tam is not None:
            pad_mask = (tam[0, :prefill_len] == 0)
            if pad_mask.any():
                self.tk_attn_mask[0, 0, 0, :prefill_len][pad_mask] = -1e9
        # Slot max_seq_len is ALWAYS the current token's K/V
        self.tk_attn_mask[:, :, :, self.max_seq_len] = 0.0

        rope_delta = 0
        if getattr(self.talker, "rope_deltas", None) is not None:
            rope_delta = int(self.talker.rope_deltas.view(-1)[0].item())

        return out.logits[:, -1, :], past_hidden, gen_step, rope_delta

    @torch.inference_mode()
    def _iter_codec_frames(
        self,
        text: str,
        *,
        language: str = "Chinese",
        speaker: str = "Vivian",
        do_sample: bool = True,
        temperature: float = 0.9,
        top_k: int = 50,
        repetition_penalty: float = 1.05,
        max_new_tokens: int = 400,
        min_new_tokens: int = 2,
    ) -> Iterator[torch.Tensor]:
        from faster_qwen3_tts.sampling import apply_repetition_penalty, sample_logits

        tie, tam, tth, tpe = self._prepare_prompt(text, language, speaker)
        stream_ptr = torch.cuda.current_stream().cuda_stream

        prefill_len = tie.shape[1]
        if self.shared_talker:
            logits, past_hidden = self._prefill_trt(tie, stream_ptr)
            gen_step = rope_delta = 0
        else:
            logits, past_hidden, gen_step, rope_delta = self._prefill_torch(tie, tam, tth, tpe)
        token = sample_logits(
            logits.float(),
            temperature=temperature,
            top_k=top_k,
            top_p=1.0,
            do_sample=do_sample,
            suppress_mask=self.suppress_mask,
            suppress_tokens=[self.eos_id] if min_new_tokens > 0 else None,
        )

        talker_codec_embed = self.talker.get_input_embeddings()
        first_tokens: list[torch.Tensor] = []

        for step_idx in range(max_new_tokens):
            if int(token.item()) == self.eos_id:
                break
            cur_pos = prefill_len + step_idx
            if cur_pos >= self.max_seq_len:
                break

            # --- TensorRT Engine 1: 15-step CodePredictor ---
            last_id_hidden = talker_codec_embed(token.unsqueeze(1))  # [1, 1, H]
            self.cp_pred_in[:, 0:1, :].copy_(past_hidden)
            self.cp_pred_in[:, 1:2, :].copy_(last_id_hidden)
            if do_sample:
                u = torch.empty_like(self.cp_gumbel).uniform_(1e-6, 1.0 - 1e-6)
                self.cp_gumbel.copy_(-torch.log(-torch.log(u)))
            else:
                self.cp_gumbel.zero_()

            self.cp_trt.execute(stream_ptr)

            frame_codes = torch.cat([token.view(1), self.cp_tokens], dim=0)  # [16]
            first_tokens.append(token.detach())
            yield frame_codes

            # --- Build next Talker input embedding on GPU ---
            next_emb = last_id_hidden + self.cp_embed_sum
            if gen_step < tth.shape[1]:
                next_emb = next_emb + tth[:, gen_step : gen_step + 1, :]
            else:
                next_emb = next_emb + tpe

            # --- TensorRT Engine 2: 28-layer Talker single-token decode ---
            self._talker_step(next_emb, cur_pos, rope_delta, stream_ptr)
            past_hidden = self.tk_hidden_out.clone()
            gen_step += 1

            logits_f32 = self.tk_logits.float().unsqueeze(0)
            if repetition_penalty != 1.0 and first_tokens:
                logits_f32 = apply_repetition_penalty(
                    logits_f32, torch.stack(first_tokens), repetition_penalty
                )
            token = sample_logits(
                logits_f32.squeeze(0),
                temperature=temperature,
                top_k=top_k,
                top_p=1.0,
                do_sample=do_sample,
                suppress_mask=self.suppress_mask,
                suppress_tokens=[self.eos_id] if len(first_tokens) < min_new_tokens else None,
            )

    @torch.inference_mode()
    def generate_custom_voice(
        self,
        text: str,
        *,
        language: str = "Chinese",
        speaker: str = "Vivian",
        do_sample: bool = True,
    ) -> tuple[np.ndarray, int]:
        self._stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self._stream):
            frames = [
                f.clone()
                for f in self._iter_codec_frames(
                    text, language=language, speaker=speaker, do_sample=do_sample
                )
            ]
            if not frames:
                return np.zeros(0, dtype=np.float32), self.sample_rate
            codes = torch.stack(frames, dim=1).unsqueeze(0).contiguous()  # [1, 16, T]
            wav = self._vocode_trt(codes, self._stream.cuda_stream)
        torch.cuda.current_stream().wait_stream(self._stream)
        return wav.cpu().numpy(), self.sample_rate

    @torch.inference_mode()
    def generate_custom_voice_streaming(
        self,
        text: str,
        *,
        language: str = "Chinese",
        speaker: str = "Vivian",
        do_sample: bool = True,
        fast_start: bool = False,
    ) -> Generator[tuple[np.ndarray, int], None, None]:
        self._stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self._stream):
            stream_ptr = self._stream.cuda_stream
            all_frames: list[torch.Tensor] = []
            emitted_frames = 0

            for frame in self._iter_codec_frames(
                text, language=language, speaker=speaker, do_sample=do_sample
            ):
                all_frames.append(frame.clone())
                pending = len(all_frames) - emitted_frames
                # During precomputation allow for Vivian's variable leading silence.
                # Keep normal-sized packets once the first one has been emitted.
                target = self.chunk_frames
                if self.shared_talker and not emitted_frames:
                    target = 10 if fast_start else 11
                if pending >= target:
                    ctx = min(self.left_context_frames, emitted_frames)
                    window = (
                        torch.stack(all_frames[emitted_frames - ctx :], dim=1)
                        .unsqueeze(0)
                        .contiguous()
                    )
                    wav = self._vocode_trt(window, stream_ptr)
                    new_wav = wav[ctx * self.upsample_rate :]
                    emitted_frames = len(all_frames)
                    self._stream.synchronize()
                    yield new_wav.cpu().numpy(), self.sample_rate

            if len(all_frames) > emitted_frames:
                ctx = min(self.left_context_frames, emitted_frames)
                window = (
                    torch.stack(all_frames[emitted_frames - ctx :], dim=1)
                    .unsqueeze(0)
                    .contiguous()
                )
                wav = self._vocode_trt(window, stream_ptr)
                new_wav = wav[ctx * self.upsample_rate :]
                self._stream.synchronize()
                yield new_wav.cpu().numpy(), self.sample_rate

    async def synthesize_stream(
        self,
        text: str,
        *,
        base_char_start: int = 0,
        speaker_profile: str = "default",
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[TTSChunk]:
        cleaned = text.strip()
        if not cleaned or (cancel_event is not None and cancel_event.is_set()):
            return
        speaker = "Vivian" if speaker_profile == "default" else speaker_profile
        t0 = time.perf_counter()
        chunk_idx = 0
        loop = asyncio.get_running_loop()
        async with self._streaming_lock:
            # Keep the CUDA stream context on one worker and leave the voice WebSocket responsive.
            with ThreadPoolExecutor(max_workers=1) as worker:
                frames = self.generate_custom_voice_streaming(
                    cleaned, speaker=speaker, language=os.getenv("VOICE_AGENT_TTS_LANGUAGE", "Chinese"),
                    fast_start=self.fast_start and base_char_start == 0,
                )
                try:
                    while cancel_event is None or not cancel_event.is_set():
                        audio = await loop.run_in_executor(worker, next, frames, None)
                        if audio is None or (cancel_event is not None and cancel_event.is_set()):
                            break
                        wav_f32, sr = audio
                        if self.shared_gpu and chunk_idx == 0 and (base_char_start == 0 or self.trim_followup):
                            # Ignore isolated codec spikes. Keep the quiet lead-in and enough
                            # queued audio for the next decode even if the first packet is silent.
                            onset = np.flatnonzero(np.abs(wav_f32) >= 0.003)
                            if self.shared_talker:
                                sustained = np.flatnonzero(onset[3:] - onset[:-3] <= sr // 200)
                                onset = onset[sustained] if sustained.size else np.array([wav_f32.size])
                            if onset.size:
                                lead = 0.06 if base_char_start == 0 else 0.10
                                trim = min(onset[0] - int(sr * lead), wav_f32.size - int(sr * 0.33))
                                wav_f32 = wav_f32[max(0, trim):]
                        pcm16 = np.clip(wav_f32 * 32767.0, -32768, 32767).astype("<i2")
                        yield TTSChunk(
                            chunk_index=chunk_idx,
                            pcm16=pcm16,
                            sample_rate=sr,
                            char_start=base_char_start,
                            char_end=base_char_start + len(cleaned),
                            duration_ms=(pcm16.size / sr) * 1000.0,
                            ttfa_ms=(time.perf_counter() - t0) * 1000.0 if chunk_idx == 0 else 0.0,
                        )
                        chunk_idx += 1
                finally:
                    await loop.run_in_executor(worker, frames.close)
