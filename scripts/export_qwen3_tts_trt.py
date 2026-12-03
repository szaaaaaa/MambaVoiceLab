"""Export Qwen3-TTS-12Hz-0.6B into 3 ONNX subgraphs and compile TensorRT 11 engines."""

from __future__ import annotations

import argparse
import inspect
import json
import os
import time
from pathlib import Path

import tensorrt as trt
import torch
import torch.nn.functional as F
from torch import nn

DEFAULT_MODEL_DIR = (
    r"d:\voice-agent\models\hf_cache\hub\models--Qwen--Qwen3-TTS-12Hz-0.6B-CustomVoice"
    r"\snapshots\85e237c12c027371202489a0ec509ded67b5e4b5"
)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope_1d(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    # q: (B, Hq, S, D), k: (B, Hkv, S, D), cos/sin: (B, S, D)
    cos_u = cos.unsqueeze(1)
    sin_u = sin.unsqueeze(1)
    q_out = (q * cos_u) + (_rotate_half(q) * sin_u)
    k_out = (k * cos_u) + (_rotate_half(k) * sin_u)
    return q_out, k_out


def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    b, h_kv, s, d = x.shape
    return x[:, :, None, :, :].expand(b, h_kv, n_rep, s, d).reshape(b, h_kv * n_rep, s, d)


# ---------------------------------------------------------------------------
# Subgraph 1: Unrolled 15-step CodePredictor (5-layer Transformer x 15 RVQ steps)
# ---------------------------------------------------------------------------
class CodePredictorExportWrapper(nn.Module):
    """
    Stateless, 100%-static-shape unrolled 15-step RVQ CodePredictor.
    Inputs:
      pred_input:   float16 [1, 2, talker_hidden_dim]
      gumbel_noise: float32 [1, 15, top_k] (zeros => deterministic greedy; Gumbel(0,1) => exact top-k sampling)
    Outputs:
      codebook_tokens:    int64   [15]
      residual_embed_sum: float16 [1, 1, talker_hidden_dim]
    """

    def __init__(
        self,
        code_predictor: nn.Module,
        *,
        temperature: float = 0.9,
        top_k: int = 50,
    ) -> None:
        super().__init__()
        self.small_to_mtp = code_predictor.small_to_mtp_projection
        self.layers = code_predictor.model.layers
        self.norm = code_predictor.model.norm
        self.lm_heads = code_predictor.lm_head
        self.codec_embeds = code_predictor.model.codec_embedding

        cfg = code_predictor.config
        self.num_layers = int(cfg.num_hidden_layers)
        self.num_codebooks = int(cfg.num_code_groups - 1)  # 15
        self.head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads))
        self.num_q_heads = int(cfg.num_attention_heads)
        self.num_kv_heads = int(cfg.num_key_value_heads)
        self.kv_groups = self.num_q_heads // self.num_kv_heads
        self.scaling = float(self.head_dim**-0.5)
        self.temperature = float(temperature)
        self.top_k = int(top_k)

        # Precompute fixed RoPE cos/sin table for positions 0..16
        with torch.no_grad():
            device = next(code_predictor.parameters()).device
            dtype = next(code_predictor.parameters()).dtype
            dummy = torch.zeros(1, 17, cfg.hidden_size, device=device, dtype=dtype)
            pos = torch.arange(17, device=device, dtype=torch.long).unsqueeze(0)
            cos, sin = code_predictor.model.rotary_emb(dummy, pos)
            causal_2x2 = torch.tensor(
                [[[[0.0, -1e9], [0.0, 0.0]]]], device=device, dtype=dtype
            )
        self.register_buffer("cos_table", cos.contiguous(), persistent=False)
        self.register_buffer("sin_table", sin.contiguous(), persistent=False)
        self.register_buffer("causal_2x2", causal_2x2, persistent=False)

    def _run_transformer(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        k_caches: list[torch.Tensor],
        v_caches: list[torch.Tensor],
        attn_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        b, s, _ = hidden_states.shape
        next_k: list[torch.Tensor] = []
        next_v: list[torch.Tensor] = []
        for idx, layer in enumerate(self.layers):
            residual = hidden_states
            normed = layer.input_layernorm(hidden_states)
            attn = layer.self_attn

            q = attn.q_norm(attn.q_proj(normed).view(b, s, self.num_q_heads, self.head_dim)).transpose(1, 2)
            k = attn.k_norm(attn.k_proj(normed).view(b, s, self.num_kv_heads, self.head_dim)).transpose(1, 2)
            v = attn.v_proj(normed).view(b, s, self.num_kv_heads, self.head_dim).transpose(1, 2)

            q, k = _apply_rope_1d(q, k, cos, sin)
            if len(k_caches) > idx:
                k = torch.cat([k_caches[idx], k], dim=2)
                v = torch.cat([v_caches[idx], v], dim=2)
            next_k.append(k)
            next_v.append(v)

            k_rep = _repeat_kv(k, self.kv_groups)
            v_rep = _repeat_kv(v, self.kv_groups)
            scores = torch.matmul(q, k_rep.transpose(2, 3)) * self.scaling
            if attn_mask is not None:
                scores = scores + attn_mask
            probs = F.softmax(scores.float(), dim=-1).to(q.dtype)
            attn_out = torch.matmul(probs, v_rep).transpose(1, 2).reshape(b, s, -1)
            hidden_states = residual + attn.o_proj(attn_out)

            residual = hidden_states
            hidden_states = residual + layer.mlp(layer.post_attention_layernorm(hidden_states))

        return self.norm(hidden_states), next_k, next_v

    def _sample_step(
        self, logits: torch.Tensor, gumbel_slice: torch.Tensor
    ) -> torch.Tensor:
        # logits: [1, 1, vocab] -> top-k + Gumbel-Max -> [1, 1] int64
        scaled = logits[:, 0, :].float() / self.temperature
        topk_vals, topk_idx = torch.topk(scaled, self.top_k, dim=-1)
        chosen = torch.argmax(topk_vals + gumbel_slice, dim=-1, keepdim=True)
        return torch.gather(topk_idx, -1, chosen)

    def forward(
        self, pred_input: torch.Tensor, gumbel_noise: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.small_to_mtp(pred_input)
        h, k_caches, v_caches = self._run_transformer(
            h,
            self.cos_table[:, 0:2, :],
            self.sin_table[:, 0:2, :],
            [],
            [],
            self.causal_2x2,
        )

        tok = self._sample_step(self.lm_heads[0](h[:, 1:2, :]), gumbel_noise[:, 0, :])
        tokens: list[torch.Tensor] = [tok.view(1)]
        prev_raw_emb = self.codec_embeds[0](tok)  # [1, 1, talker_hidden]
        embed_sum = prev_raw_emb

        for cb_idx in range(1, self.num_codebooks):
            step_in = self.small_to_mtp(prev_raw_emb)
            pos = 1 + cb_idx
            h, k_caches, v_caches = self._run_transformer(
                step_in,
                self.cos_table[:, pos : pos + 1, :],
                self.sin_table[:, pos : pos + 1, :],
                k_caches,
                v_caches,
                None,
            )
            tok = self._sample_step(
                self.lm_heads[cb_idx](h), gumbel_noise[:, cb_idx, :]
            )
            tokens.append(tok.view(1))
            prev_raw_emb = self.codec_embeds[cb_idx](tok)
            embed_sum = embed_sum + prev_raw_emb

        return torch.cat(tokens, dim=0), embed_sum


# ---------------------------------------------------------------------------
# Subgraph 2: 28-layer Talker single-token decode step (zero ScatterND!)
# ---------------------------------------------------------------------------
class TalkerDecodeExportWrapper(nn.Module):
    """
    Single-token decode step for 28-layer Qwen3-TTS Talker.
    Appends new K/V at static slot `max_seq_len` via Concat (permutation-equivariant attention!),
    avoiding any ScatterND / in-place cache mutation inside ONNX/TensorRT.
    """

    def __init__(
        self,
        talker: nn.Module,
        *,
        max_seq_len: int = 512,
        max_rope_pos: int = 1024,
    ) -> None:
        super().__init__()
        self.layers = talker.model.layers
        self.norm = talker.model.norm
        self.codec_head = talker.codec_head

        cfg = talker.config
        self.max_seq_len = int(max_seq_len)
        self.num_layers = int(cfg.num_hidden_layers)
        self.head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads))
        self.num_q_heads = int(cfg.num_attention_heads)
        self.num_kv_heads = int(cfg.num_key_value_heads)
        self.kv_groups = self.num_q_heads // self.num_kv_heads
        self.scaling = float(self.head_dim**-0.5)

        with torch.no_grad():
            device = next(talker.parameters()).device
            dtype = next(talker.parameters()).dtype
            dummy = torch.zeros(1, max_rope_pos, cfg.hidden_size, device=device, dtype=dtype)
            pos_3d = (
                torch.arange(max_rope_pos, device=device, dtype=torch.long)
                .view(1, 1, max_rope_pos)
                .expand(3, 1, max_rope_pos)
            )
            cos_3d, sin_3d = talker.model.rotary_emb(dummy, pos_3d)
            # When all 3 M-RoPE rows share the same scalar position id, row 0 equals the exact interleaved RoPE.
            cos_1d = cos_3d[0, 0].contiguous()  # [max_rope_pos, head_dim]
            sin_1d = sin_3d[0, 0].contiguous()
        self.register_buffer("cos_table", cos_1d, persistent=False)
        self.register_buffer("sin_table", sin_1d, persistent=False)

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        position_id: torch.Tensor,
        attn_mask: torch.Tensor,
        past_keys: torch.Tensor,
        past_values: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # inputs_embeds: [1, 1, H], position_id: [1, 1] int64
        # attn_mask:     [1, 1, 1, max_seq_len + 1]
        # past_keys/values: [L, 1, Hkv, max_seq_len, D]
        cos = self.cos_table[position_id]  # [1, 1, D]
        sin = self.sin_table[position_id]  # [1, 1, D]

        hidden_states = inputs_embeds
        new_k_list: list[torch.Tensor] = []
        new_v_list: list[torch.Tensor] = []

        for idx, layer in enumerate(self.layers):
            residual = hidden_states
            normed = layer.input_layernorm(hidden_states)
            attn = layer.self_attn

            q = attn.q_norm(attn.q_proj(normed).view(1, 1, self.num_q_heads, self.head_dim)).transpose(1, 2)
            k = attn.k_norm(attn.k_proj(normed).view(1, 1, self.num_kv_heads, self.head_dim)).transpose(1, 2)
            v = attn.v_proj(normed).view(1, 1, self.num_kv_heads, self.head_dim).transpose(1, 2)

            q, k = _apply_rope_1d(q, k, cos, sin)
            new_k_list.append(k)
            new_v_list.append(v)

            k_full = torch.cat([past_keys[idx], k], dim=2)
            v_full = torch.cat([past_values[idx], v], dim=2)

            k_rep = _repeat_kv(k_full, self.kv_groups)
            v_rep = _repeat_kv(v_full, self.kv_groups)
            scores = torch.matmul(q, k_rep.transpose(2, 3)) * self.scaling + attn_mask
            probs = F.softmax(scores.float(), dim=-1).to(q.dtype)
            attn_out = torch.matmul(probs, v_rep).transpose(1, 2).reshape(1, 1, -1)
            hidden_states = residual + attn.o_proj(attn_out)

            residual = hidden_states
            hidden_states = residual + layer.mlp(layer.post_attention_layernorm(hidden_states))

        hidden_out = self.norm(hidden_states)
        logits = self.codec_head(hidden_out[:, 0, :])
        return (
            logits,
            hidden_out,
            torch.stack(new_k_list, dim=0),
            torch.stack(new_v_list, dim=0),
        )


# ---------------------------------------------------------------------------
# Subgraph 3: Vocoder Code2Wav (12Hz RVQ codes -> 24kHz waveform)
# ---------------------------------------------------------------------------
def _patch_vocoder_for_onnx(decoder: nn.Module) -> None:
    """Replace Python math.ceil & list-iter over tensor dim with clean static-rank tensor ops."""
    from qwen_tts.core.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2 import (
        Qwen3TTSTokenizerV2CausalConvNet,
        Qwen3TTSTokenizerV2CausalTransConvNet,
        ResidualVectorQuantization,
    )

    for mod in decoder.modules():
        if isinstance(mod, Qwen3TTSTokenizerV2CausalConvNet) and mod.stride == 1:
            pad_left = int(mod.padding)
            in_ch = int(mod.conv.in_channels)
            if pad_left == 0:

                def _conv_nopad(x: torch.Tensor, _m: nn.Module = mod) -> torch.Tensor:
                    return _m.conv(x)

                mod.forward = _conv_nopad  # type: ignore[method-assign]
            else:
                # Register static left-pad zeros buffer so ONNX emits clean Constant+Concat+Conv
                # instead of F.pad's step=-1 Slice (which forces TensorRT into Myelin ForeignNode).
                mod.register_buffer(
                    "_onnx_left_pad",
                    torch.zeros(1, in_ch, pad_left, dtype=mod.conv.weight.dtype, device=mod.conv.weight.device),
                    persistent=False,
                )

                def _conv_catpad(x: torch.Tensor, _m: nn.Module = mod) -> torch.Tensor:
                    return _m.conv(torch.cat([_m._onnx_left_pad, x], dim=2))

                mod.forward = _conv_catpad  # type: ignore[method-assign]
        elif isinstance(mod, Qwen3TTSTokenizerV2CausalTransConvNet):
            rpad = int(mod.right_pad)

            def _tconv_fwd(x: torch.Tensor, _m: nn.Module = mod, _rp: int = rpad) -> torch.Tensor:
                out = _m.conv(x)
                return out[..., :-_rp].contiguous() if _rp > 0 else out.contiguous()

            mod.forward = _tconv_fwd  # type: ignore[method-assign]
        elif isinstance(mod, ResidualVectorQuantization):

            def _rvq_decode(codes: torch.Tensor, _m: nn.Module = mod) -> torch.Tensor:
                acc = _m.layers[0].decode(codes[0])
                for i in range(1, len(_m.layers)):
                    acc = acc + _m.layers[i].decode(codes[i])
                return acc

            mod.decode = _rvq_decode  # type: ignore[method-assign]


class VocoderCode2WavExportWrapper(nn.Module):
    """
    Exports Qwen3TTSTokenizerV2Decoder with explicit tensor causal/sliding masks
    so TorchScript ONNX export avoids transformers' vmap mask helpers.
    Input:  codes  int64   [1, 16, T_codes]
    Output: wav    float32 [1, 1, T_samples]
    """

    def __init__(self, decoder: nn.Module) -> None:
        super().__init__()
        decoder.pre_transformer.config._attn_implementation = "eager"
        for layer in decoder.pre_transformer.layers:
            layer.self_attn.config._attn_implementation = "eager"
        _patch_vocoder_for_onnx(decoder)
        self.decoder = decoder
        self.window_size = int(decoder.pre_transformer.window_size or 72)
        self.has_sliding = bool(decoder.pre_transformer.has_sliding_layers)

    def forward(self, codes: torch.Tensor) -> torch.Tensor:
        hidden = self.decoder.quantizer.decode(codes)
        hidden = self.decoder.pre_conv(hidden).transpose(1, 2)

        seq_len = hidden.shape[1]
        pos = torch.arange(seq_len, device=codes.device, dtype=torch.long)
        diff = pos.unsqueeze(1) - pos.unsqueeze(0)  # [T, T]
        zero = torch.zeros((), dtype=hidden.dtype, device=hidden.device)
        neg = torch.full((), -1e4, dtype=hidden.dtype, device=hidden.device)

        causal_mask = torch.where(diff >= 0, zero, neg).unsqueeze(0).unsqueeze(0)
        mask_dict = {"full_attention": causal_mask}
        if self.has_sliding:
            sliding_cond = (diff >= 0) & (diff < self.window_size)
            mask_dict["sliding_attention"] = (
                torch.where(sliding_cond, zero, neg).unsqueeze(0).unsqueeze(0)
            )

        hidden = self.decoder.pre_transformer(
            inputs_embeds=hidden,
            attention_mask=mask_dict,
            position_ids=pos.unsqueeze(0),
            use_cache=False,
        ).last_hidden_state
        hidden = hidden.permute(0, 2, 1)
        for blocks in self.decoder.upsample:
            for block in blocks:
                hidden = block(hidden)
        wav = hidden
        for block in self.decoder.decoder:
            wav = block(wav)
        return wav.clamp(min=-1.0, max=1.0)


# ---------------------------------------------------------------------------
# TensorRT Engine Builder & GPU Parity Verifier
# ---------------------------------------------------------------------------
def build_trt_engine(
    onnx_path: Path,
    engine_path: Path,
    *,
    dynamic_shapes: dict[str, tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]] | None = None,
    workspace_gb: float = 3.0,
) -> float:
    t0 = time.perf_counter()
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)

    if not parser.parse_from_file(str(onnx_path)):
        msgs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError(f"TensorRT ONNX parse failed for {onnx_path}:\n" + "\n".join(msgs))

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1024**3)))

    if dynamic_shapes:
        profile = builder.create_optimization_profile()
        for inp_name, (min_s, opt_s, max_s) in dynamic_shapes.items():
            profile.set_shape(inp_name, min_s, opt_s, max_s)
        config.add_optimization_profile(profile)

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"TensorRT failed to build engine for {onnx_path}")

    engine_path.parent.mkdir(parents=True, exist_ok=True)
    with open(engine_path, "wb") as f:
        f.write(serialized)
    return time.perf_counter() - t0


def run_trt_once(engine_path: Path, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
    ctx = engine.create_execution_context()

    dtype_map = {
        trt.DataType.FLOAT: torch.float32,
        trt.DataType.HALF: torch.float16,
        trt.DataType.BF16: torch.bfloat16,
        trt.DataType.INT64: torch.int64,
        trt.DataType.INT32: torch.int32,
        trt.DataType.BOOL: torch.bool,
    }

    for name, tensor in inputs.items():
        ctx.set_input_shape(name, tuple(tensor.shape))
        ctx.set_tensor_address(name, int(tensor.data_ptr()))

    outputs: dict[str, torch.Tensor] = {}
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
            shape = tuple(ctx.get_tensor_shape(name))
            out_t = torch.empty(
                shape, dtype=dtype_map[engine.get_tensor_dtype(name)], device="cuda"
            )
            outputs[name] = out_t
            ctx.set_tensor_address(name, int(out_t.data_ptr()))

    stream = torch.cuda.current_stream()
    if not ctx.execute_async_v3(stream.cuda_stream):
        raise RuntimeError(f"TensorRT execution failed for {engine_path.name}")
    torch.cuda.synchronize()
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Qwen3-TTS to ONNX and build TensorRT engines.")
    parser.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--out-dir", type=Path, default=Path("models/tts/qwen3_trt"))
    parser.add_argument("--max-seq-len", type=int, default=512)
    args = parser.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    from qwen_tts import Qwen3TTSModel
    from transformers import StaticCache
    from transformers.cache_utils import StaticLayer

    _orig_lazy = StaticLayer.lazy_initialization
    if len(inspect.signature(_orig_lazy).parameters) == 2:
        StaticLayer.lazy_initialization = lambda self, k, v=None: _orig_lazy(self, k)  # type: ignore[method-assign]

    onnx_dir = args.out_dir / "onnx"
    eng_dir = args.out_dir / "engines"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    eng_dir.mkdir(parents=True, exist_ok=True)

    free_b, total_b = torch.cuda.mem_get_info()
    print(f"GPU VRAM before export: {free_b / 1024**3:.2f} GB free / {total_b / 1024**3:.2f} GB total")

    print("[1/4] Loading Qwen3-TTS BF16 model on CPU (keeps GPU VRAM clean for TensorRT) ...")
    qwen_bf16 = Qwen3TTSModel.from_pretrained(
        args.model_dir, dtype=torch.bfloat16, device_map="cpu", attn_implementation="eager"
    )
    talker = qwen_bf16.model.talker.eval()
    cp = talker.code_predictor.eval()

    # ------------------------------------------------------------------
    # Phase A: Export all 3 ONNX subgraphs & record PyTorch reference outputs
    # ------------------------------------------------------------------
    print("[2/4] Exporting Subgraph 1 (code_predictor.onnx) & Subgraph 2 (talker_decode.onnx) in BF16 ...")
    cp.to("cuda")
    cp_wrapper = CodePredictorExportWrapper(cp, temperature=0.9, top_k=50).eval()
    with torch.inference_mode():
        test_pred_in = torch.randn(1, 2, talker.config.hidden_size, device="cuda", dtype=torch.bfloat16)
        zero_gumbel = torch.zeros(1, 15, 50, device="cuda", dtype=torch.float32)
        wrap_toks, wrap_sum = cp_wrapper(test_pred_in, zero_gumbel)

        from faster_qwen3_tts.predictor_graph import PredictorGraph

        ref_pg = PredictorGraph(
            cp, cp.config, talker.config.hidden_size, device="cuda", dtype=torch.bfloat16, do_sample=False
        )
        ref_pg._init_cache_layers()
        ref_pg._build_attention_masks()
        ref_pg.input_buf.copy_(test_pred_in)
        ref_pg.static_cache.reset()
        ref_toks = ref_pg._full_loop().clone()
        cp_exact_match = int((wrap_toks == ref_toks).sum().item())
        print(f"  [code_predictor] PyTorch wrapper vs upstream greedy tokens match: {cp_exact_match}/15")

        cp_onnx = onnx_dir / "code_predictor.onnx"
        if not cp_onnx.exists():
            torch.onnx.export(
                cp_wrapper,
                (test_pred_in, zero_gumbel),
                str(cp_onnx),
                input_names=["pred_input", "gumbel_noise"],
                output_names=["codebook_tokens", "residual_embed_sum"],
                opset_version=17,
                do_constant_folding=True,
                dynamo=False,
            )
        test_pred_in_cpu = test_pred_in.cpu()
        zero_gumbel_cpu = zero_gumbel.cpu()
        wrap_toks_cpu = wrap_toks.cpu()
        wrap_sum_cpu = wrap_sum.cpu()

    del ref_pg, cp_wrapper
    cp.to("cpu")
    torch.cuda.empty_cache()

    max_seq = args.max_seq_len
    talker.to("cuda")
    talker_wrapper = TalkerDecodeExportWrapper(talker, max_seq_len=max_seq).eval()
    with torch.inference_mode():
        L = talker.config.num_hidden_layers
        Hkv = talker.config.num_key_value_heads
        D = getattr(talker.config, "head_dim", talker.config.hidden_size // talker.config.num_attention_heads)
        test_emb = torch.randn(1, 1, talker.config.hidden_size, device="cuda", dtype=torch.bfloat16)
        test_pos = torch.tensor([[8]], device="cuda", dtype=torch.long)
        test_k = torch.zeros(L, 1, Hkv, max_seq, D, device="cuda", dtype=torch.bfloat16)
        test_v = torch.zeros(L, 1, Hkv, max_seq, D, device="cuda", dtype=torch.bfloat16)
        test_k[:, :, :, :8, :] = torch.randn(L, 1, Hkv, 8, D, device="cuda", dtype=torch.bfloat16) * 0.2
        test_v[:, :, :, :8, :] = torch.randn(L, 1, Hkv, 8, D, device="cuda", dtype=torch.bfloat16) * 0.2
        test_mask = torch.full((1, 1, 1, max_seq + 1), -1e9, device="cuda", dtype=torch.bfloat16)
        test_mask[:, :, :, :8] = 0.0
        test_mask[:, :, :, max_seq] = 0.0

        w_logits, w_hid, w_nk, w_nv = talker_wrapper(test_emb, test_pos, test_mask, test_k, test_v)

        sc = StaticCache(config=talker.config, max_cache_len=max_seq)
        dummy_kv = torch.zeros(1, Hkv, 1, D, device="cuda", dtype=torch.bfloat16)
        for lyr in sc.layers:
            lyr.lazy_initialization(dummy_kv, dummy_kv)
        pos_init = torch.arange(8, device="cuda")
        for li in range(L):
            sc.update(
                test_k[li, :, :, :8, :],
                test_v[li, :, :, :8, :],
                li,
                {"cache_position": pos_init},
            )
        ref_mask = torch.full((1, 1, 1, max_seq), -1e9, device="cuda", dtype=torch.bfloat16)
        ref_mask[:, :, :, :9] = 0.0
        ref_out = talker.model(
            inputs_embeds=test_emb,
            attention_mask=ref_mask,
            past_key_values=sc,
            cache_position=torch.tensor([8], device="cuda"),
            position_ids=torch.full((3, 1, 1), 8.0, device="cuda"),
            use_cache=True,
        )
        ref_logits = talker.codec_head(ref_out.last_hidden_state[:, 0, :])
        pt_talker_diff = float((w_logits - ref_logits).abs().max().item())
        print(f"  [talker_decode] PyTorch wrapper vs upstream talker logits max_diff={pt_talker_diff:.4e}")

        talker_onnx = onnx_dir / "talker_decode.onnx"
        if not talker_onnx.exists():
            torch.onnx.export(
                talker_wrapper,
                (test_emb, test_pos, test_mask, test_k, test_v),
                str(talker_onnx),
                input_names=["inputs_embeds", "position_id", "attn_mask", "past_keys", "past_values"],
                output_names=["logits", "hidden_out", "new_keys", "new_values"],
                opset_version=17,
                do_constant_folding=True,
                dynamo=False,
            )
        test_emb_cpu = test_emb.cpu()
        test_pos_cpu = test_pos.cpu()
        test_mask_cpu = test_mask.cpu()
        test_k_cpu = test_k.cpu()
        test_v_cpu = test_v.cpu()
        w_logits_cpu = w_logits.cpu()

    del sc, talker_wrapper, talker, cp, qwen_bf16
    import gc
    gc.collect()
    torch.cuda.empty_cache()

    print("[3/4] Exporting Subgraph 3 (vocoder_code2wav.onnx) ...")
    from qwen_tts.inference.qwen3_tts_tokenizer import Qwen3TTSTokenizer

    tok_model = Qwen3TTSTokenizer.from_pretrained(
        str(Path(args.model_dir) / "speech_tokenizer"),
        dtype=torch.float32,
        device_map="cuda",
    )
    upsample_rate = int(tok_model.get_decode_upsample_rate())
    sample_rate = int(tok_model.get_output_sample_rate())
    dec = tok_model.model.decoder.eval()
    with torch.inference_mode():
        test_codes = torch.randint(0, 1024, (1, 16, 37), device="cuda", dtype=torch.long)
        ref_wav = dec(test_codes).clone()

        voc_wrapper = VocoderCode2WavExportWrapper(dec).eval()
        wrap_wav = voc_wrapper(test_codes)
        voc_pt_diff = float((wrap_wav - ref_wav).abs().max().item())
        print(f"  [vocoder_code2wav] PyTorch wrapper vs upstream vocoder wav max_diff={voc_pt_diff:.4e}")

        voc_onnx = onnx_dir / "vocoder_code2wav.onnx"
        torch.onnx.export(
            voc_wrapper,
            (test_codes,),
            str(voc_onnx),
            input_names=["codes"],
            output_names=["wav"],
            dynamic_axes={"codes": {2: "num_frames"}, "wav": {2: "num_samples"}},
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
        test_codes_cpu = test_codes.cpu()
        wrap_wav_cpu = wrap_wav.cpu()

    # Completely clear ALL PyTorch models from GPU VRAM before TensorRT engine builds!
    del voc_wrapper, dec, tok_model, ref_wav, wrap_wav, test_codes
    gc.collect()
    torch.cuda.empty_cache()
    free_b, total_b = torch.cuda.mem_get_info()
    print(f"[4/4] Building TensorRT 11 engines ({free_b / 1024**3:.2f} GB free VRAM) ...")

    cp_eng = eng_dir / "code_predictor.engine"
    t_cp = 0.0 if cp_eng.exists() else build_trt_engine(cp_onnx, cp_eng, workspace_gb=1.0)
    trt_cp_out = run_trt_once(
        cp_eng,
        {"pred_input": test_pred_in_cpu.cuda(), "gumbel_noise": zero_gumbel_cpu.cuda()},
    )
    trt_cp_match = int((trt_cp_out["codebook_tokens"].cpu() == wrap_toks_cpu).sum().item())
    trt_cp_sum_diff = float((trt_cp_out["residual_embed_sum"].cpu() - wrap_sum_cpu).abs().max().item())
    del trt_cp_out
    torch.cuda.empty_cache()
    print(
        f"  TRT code_predictor ready (build={t_cp:.1f}s) | greedy token match: {trt_cp_match}/15 | "
        f"embed_sum max_diff={trt_cp_sum_diff:.4e}"
    )

    talker_eng = eng_dir / "talker_decode.engine"
    t_tk = 0.0 if talker_eng.exists() else build_trt_engine(talker_onnx, talker_eng, workspace_gb=1.0)
    trt_tk_out = run_trt_once(
        talker_eng,
        {
            "inputs_embeds": test_emb_cpu.cuda(),
            "position_id": test_pos_cpu.cuda(),
            "attn_mask": test_mask_cpu.cuda(),
            "past_keys": test_k_cpu.cuda(),
            "past_values": test_v_cpu.cuda(),
        },
    )
    trt_tk_diff = float((trt_tk_out["logits"].cpu() - w_logits_cpu).abs().max().item())
    del trt_tk_out
    torch.cuda.empty_cache()
    print(f"  TRT talker_decode built in {t_tk:.1f}s | TRT vs PyTorch logits max_diff={trt_tk_diff:.4e}")

    voc_eng = eng_dir / "vocoder_code2wav.engine"
    voc_static_frames = 64
    t_voc = (
        0.0
        if voc_eng.exists()
        else build_trt_engine(
            voc_onnx,
            voc_eng,
            dynamic_shapes={
                "codes": (
                    (1, 16, voc_static_frames),
                    (1, 16, voc_static_frames),
                    (1, 16, voc_static_frames),
                )
            },
            workspace_gb=1.0,
        )
    )
    padded_codes = torch.zeros((1, 16, voc_static_frames), dtype=torch.long, device="cuda")
    padded_codes[:, :, :37] = test_codes_cpu.cuda()
    trt_voc_out = run_trt_once(voc_eng, {"codes": padded_codes})
    valid_samples = 37 * upsample_rate
    trt_voc_diff = float(
        (trt_voc_out["wav"][:, :, :valid_samples].cpu() - wrap_wav_cpu).abs().max().item()
    )
    del trt_voc_out
    torch.cuda.empty_cache()
    print(
        f"  TRT vocoder_code2wav built in {t_voc:.1f}s (static causal window={voc_static_frames}) | "
        f"TRT vs PyTorch causal prefix wav max_diff={trt_voc_diff:.4e}"
    )

    meta = {
        "model_dir": args.model_dir,
        "max_seq_len": max_seq,
        "vocoder_static_frames": voc_static_frames,
        "upsample_rate": upsample_rate,
        "sample_rate": sample_rate,
        "tensorrt_version": trt.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "parity": {
            "cp_greedy_match_15": trt_cp_match,
            "cp_embed_sum_max_diff": trt_cp_sum_diff,
            "talker_logits_max_diff": trt_tk_diff,
            "vocoder_wav_max_diff": trt_voc_diff,
        },
        "build_seconds": {
            "code_predictor": round(t_cp, 2),
            "talker_decode": round(t_tk, 2),
            "vocoder_code2wav": round(t_voc, 2),
        },
    }
    (args.out_dir / "trt_manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"All 3 ONNX graphs & TensorRT engines built successfully -> {args.out_dir}")


if __name__ == "__main__":
    main()
