"""Export CausalTurnGRU (.pt) to ONNX, verify multi-step parity, and benchmark PyTorch vs ORT."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from inference.turn_adapter.model import CausalTurnGRU  # noqa: E402


# Step 2: ExportWrapper — fix input/output signature, remove optional hidden_state=None
# and dynamic ndim branches, and optionally fuse sigmoid into the graph.
class CausalTurnGRUExportWrapper(nn.Module):
    def __init__(self, model: CausalTurnGRU, include_sigmoid: bool = True) -> None:
        super().__init__()
        self.model = model
        self.include_sigmoid = include_sigmoid

    def forward(
        self,
        encoder_features: torch.Tensor,
        assistant_playback: torch.Tensor,
        hidden_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits, hidden_out = self.model(encoder_features, assistant_playback, hidden_in)
        output = torch.sigmoid(logits) if self.include_sigmoid else logits
        return output, hidden_out


def export_checkpoint(
    checkpoint_path: Path,
    onnx_path: Path,
    *,
    include_sigmoid: bool = True,
    opset_version: int = 17,
    benchmark_steps: int = 500,
) -> dict[str, float | str | int]:
    # Step 1 & 3: Load checkpoint on CPU and switch to eval() (disables Dropout).
    model, meta = CausalTurnGRU.from_checkpoint(checkpoint_path, device="cpu")
    wrapper = CausalTurnGRUExportWrapper(model, include_sigmoid=include_sigmoid).eval()
    cfg = model.config

    if cfg.num_encoder_taps != 1:
        raise ValueError(
            f"This 3D export wrapper expects num_encoder_taps=1, got {cfg.num_encoder_taps}"
        )

    output_name = "probs" if include_sigmoid else "logits"

    # Use seq_len=2 (not 1) so the tracer doesn't fold a length-1 time axis into a constant.
    dummy_features = torch.randn(1, 2, cfg.encoder_feature_dim, dtype=torch.float32)
    dummy_playback = torch.zeros(1, 2, 1, dtype=torch.float32)
    dummy_hidden = torch.zeros(cfg.num_layers, 1, cfg.hidden_dim, dtype=torch.float32)

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        (dummy_features, dummy_playback, dummy_hidden),
        str(onnx_path),
        input_names=["encoder_features", "assistant_playback", "hidden_in"],
        output_names=[output_name, "hidden_out"],
        dynamic_axes={
            "encoder_features": {0: "batch", 1: "seq_len"},
            "assistant_playback": {0: "batch", 1: "seq_len"},
            "hidden_in": {1: "batch"},
            output_name: {0: "batch", 1: "seq_len"},
            "hidden_out": {1: "batch"},
        },
        opset_version=opset_version,
        do_constant_folding=True,
        dynamo=False,
    )

    # Step 4a: Structural check
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    # Step 4b: Multi-step streaming parity check across varying seq_len (tests dynamic axes + state)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(42)
    h_pt = torch.zeros(cfg.num_layers, 1, cfg.hidden_dim, dtype=torch.float32)
    h_ort = np.zeros((cfg.num_layers, 1, cfg.hidden_dim), dtype=np.float32)

    max_out_diff = 0.0
    max_hidden_diff = 0.0
    for step_idx, seq_len in enumerate([1, 3, 1, 2, 4, 1, 1, 2, 1, 5]):
        feats_np = rng.standard_normal((1, seq_len, cfg.encoder_feature_dim)).astype(np.float32)
        playback_np = np.full((1, seq_len, 1), float(step_idx % 2), dtype=np.float32)

        with torch.inference_mode():
            out_pt, h_pt = wrapper(
                torch.from_numpy(feats_np),
                torch.from_numpy(playback_np),
                h_pt,
            )

        out_ort, h_ort = session.run(
            [output_name, "hidden_out"],
            {
                "encoder_features": feats_np,
                "assistant_playback": playback_np,
                "hidden_in": h_ort,
            },
        )

        max_out_diff = max(max_out_diff, float(np.max(np.abs(out_pt.numpy() - out_ort))))
        max_hidden_diff = max(max_hidden_diff, float(np.max(np.abs(h_pt.numpy() - h_ort))))

    if max_out_diff >= 1e-4 or max_hidden_diff >= 1e-4:
        raise RuntimeError(
            f"Parity check failed: max_out_diff={max_out_diff:.3e}, "
            f"max_hidden_diff={max_hidden_diff:.3e}"
        )

    # Benchmark: single-step (B=1, T=1) CPU latency, PyTorch vs ONNX Runtime
    bench_feats_np = rng.standard_normal((1, 1, cfg.encoder_feature_dim)).astype(np.float32)
    bench_playback_np = np.zeros((1, 1, 1), dtype=np.float32)
    bench_feats_pt = torch.from_numpy(bench_feats_np)
    bench_playback_pt = torch.from_numpy(bench_playback_np)

    # Warmup
    h_pt_w = torch.zeros(cfg.num_layers, 1, cfg.hidden_dim, dtype=torch.float32)
    h_ort_w = np.zeros((cfg.num_layers, 1, cfg.hidden_dim), dtype=np.float32)
    for _ in range(30):
        with torch.inference_mode():
            _, h_pt_w = wrapper(bench_feats_pt, bench_playback_pt, h_pt_w)
        _, h_ort_w = session.run(
            [output_name, "hidden_out"],
            {
                "encoder_features": bench_feats_np,
                "assistant_playback": bench_playback_np,
                "hidden_in": h_ort_w,
            },
        )

    t0 = time.perf_counter()
    with torch.inference_mode():
        for _ in range(benchmark_steps):
            _, h_pt_w = wrapper(bench_feats_pt, bench_playback_pt, h_pt_w)
    pt_avg_ms = (time.perf_counter() - t0) * 1000.0 / benchmark_steps

    t0 = time.perf_counter()
    for _ in range(benchmark_steps):
        _, h_ort_w = session.run(
            [output_name, "hidden_out"],
            {
                "encoder_features": bench_feats_np,
                "assistant_playback": bench_playback_np,
                "hidden_in": h_ort_w,
            },
        )
    ort_avg_ms = (time.perf_counter() - t0) * 1000.0 / benchmark_steps

    # Step 5: Save companion metadata JSON so pure ORT runtimes need zero PyTorch/.pt access.
    meta_path = onnx_path.with_suffix(".onnx.json")
    companion_meta = {
        "version": str(meta.get("version", checkpoint_path.stem)),
        "source_checkpoint": checkpoint_path.name,
        "feature_source": cfg.feature_source,
        "encoder_feature_dim": cfg.encoder_feature_dim,
        "hidden_dim": cfg.hidden_dim,
        "num_layers": cfg.num_layers,
        "output_name": output_name,
        "include_sigmoid": include_sigmoid,
        "opset_version": opset_version,
        "thresholds": {
            "eot_threshold": cfg.eot_threshold,
            "interruption_threshold": cfg.interruption_threshold,
            "backchannel_threshold": cfg.backchannel_threshold,
        },
        "verification": {
            "max_output_abs_diff": max_out_diff,
            "max_hidden_abs_diff": max_hidden_diff,
        },
    }
    meta_path.write_text(json.dumps(companion_meta, indent=2), encoding="utf-8")

    return {
        "checkpoint": str(checkpoint_path),
        "onnx_path": str(onnx_path),
        "meta_path": str(meta_path),
        "pt_size_kb": round(checkpoint_path.stat().st_size / 1024.0, 1),
        "onnx_size_kb": round(onnx_path.stat().st_size / 1024.0, 1),
        "max_out_diff": max_out_diff,
        "max_hidden_diff": max_hidden_diff,
        "pt_avg_ms": pt_avg_ms,
        "ort_avg_ms": ort_avg_ms,
        "speedup": pt_avg_ms / max(ort_avg_ms, 1e-9),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export CausalTurnGRU checkpoint to ONNX.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("models/turn_adapter/causal_gru_best.pt"),
        help="Path to input .pt checkpoint",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Path to output .onnx file (defaults to <checkpoint>.onnx)",
    )
    parser.add_argument(
        "--raw-logits",
        action="store_true",
        help="Export raw logits instead of sigmoid probabilities",
    )
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version")
    parser.add_argument("--bench-steps", type=int, default=500, help="Benchmark iterations")
    args = parser.parse_args()

    out_path = args.output or args.checkpoint.with_suffix(".onnx")
    report = export_checkpoint(
        args.checkpoint,
        out_path,
        include_sigmoid=not args.raw_logits,
        opset_version=args.opset,
        benchmark_steps=args.bench_steps,
    )

    print(f"Exported: {report['onnx_path']} (meta: {report['meta_path']})")
    print(f"Size:     .pt = {report['pt_size_kb']} KB  |  .onnx = {report['onnx_size_kb']} KB")
    print(
        f"Parity:   max_out_diff = {report['max_out_diff']:.3e}  |  "
        f"max_hidden_diff = {report['max_hidden_diff']:.3e}"
    )
    print(
        f"Latency:  PyTorch CPU = {report['pt_avg_ms']:.4f} ms/step  |  "
        f"ORT CPU = {report['ort_avg_ms']:.4f} ms/step  "
        f"({report['speedup']:.2f}x)"
    )


if __name__ == "__main__":
    main()
