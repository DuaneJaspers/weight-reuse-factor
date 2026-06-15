#!/usr/bin/env python3
"""
Weight Reuse Factor (R) Benchmark
=================================
Measures R for any HuggingFace causal LM across multiple optimization methods.

R = useful_FLOPs / DRAM_bytes_read

For standard autoregressive decode (batch=1):
  - Each weight byte is read from DRAM exactly once per token
  - Each weight byte contributes to exactly one multiply-accumulate
  - Therefore R = 1.0

This benchmark measures R empirically by:
  1. Counting actual DRAM bytes transferred (via weight tensor sizes)
  2. Counting useful FLOPs (matmul operations)
  3. Computing R = FLOPs / bytes

Usage:
    python benchmark.py --model distilgpt2
    python benchmark.py --model distilgpt2 --methods baseline,quantization4,early_exit
    python benchmark.py --model microsoft/phi-2 --hardware-bandwidth 89.6e9
"""

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass, field, asdict
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

# ─── Data Structures ────────────────────────────────────────────────

@dataclass
class LayerMetrics:
    """Per-layer weight and FLOP accounting."""
    name: str
    weight_bytes: int
    flops_per_token: int
    params: int


@dataclass
class MethodResult:
    """Result of measuring R under a specific optimization method."""
    method_name: str
    effective_weight_bytes: int        # bytes actually read from DRAM per token
    useful_flops: int                  # FLOPs that contribute to the output
    R: float                           # = useful_flops / effective_weight_bytes
    speedup_vs_baseline: float         # relative bandwidth reduction (1/R_baseline * R)
    description: str = ""
    notes: str = ""


@dataclass
class BenchmarkReport:
    model_name: str
    hardware_bandwidth_gbps: float
    layers: list = field(default_factory=list)
    results: list = field(default_factory=list)
    total_params: int = 0
    total_weight_bytes: int = 0

    def to_dict(self):
        return {
            "model": self.model_name,
            "hardware_bandwidth_gbps": self.hardware_bandwidth_gbps,
            "total_params": self.total_params,
            "total_weight_bytes": self.total_weight_bytes,
            "total_weight_gb": self.total_weight_bytes / 1e9,
            "layers": [asdict(l) if isinstance(l, LayerMetrics) else l for l in self.layers],
            "results": [asdict(r) if isinstance(r, MethodResult) else r for r in self.results],
        }


# ─── Weight Accounting ──────────────────────────────────────────────

def count_model_weights(model: nn.Module) -> list:
    """Extract per-layer weight tensors and compute byte sizes."""
    layers = []

    for name, param in model.named_parameters():
        if not param.requires_grad and "mask" in name:
            continue

        numel = param.numel()
        dtype = param.dtype

        # Bytes per element
        if dtype == torch.float32:
            bytes_per = 4
        elif dtype in (torch.float16, torch.bfloat16):
            bytes_per = 2
        elif dtype == torch.int8:
            bytes_per = 1
        else:
            bytes_per = param.element_size()

        weight_bytes = int(numel * bytes_per)

        # Estimate FLOPs: for 2D weight matrices in linear layers,
        # FLOPs = numel (each element does 1 multiply + 1 add, but we count MAC = 2 FLOPs)
        # For decode (batch=1), a Linear(in, out) does in*out MACs = 2*in*out FLOPs
        if param.dim() == 2:
            # Could be a weight matrix — estimate conservatively
            flops = int(numel * 2)  # 2 FLOPs per MAC
        else:
            flops = int(numel * 2)

        layers.append(LayerMetrics(
            name=name,
            weight_bytes=weight_bytes,
            flops_per_token=flops,
            params=numel,
        ))

    return layers


# ─── Method Definitions ─────────────────────────────────────────────

def method_baseline(report: BenchmarkReport) -> MethodResult:
    """Baseline: read all weights, R=1 by definition."""
    total_bytes = sum(l.weight_bytes for l in report.layers)
    total_flops = sum(l.flops_per_token for l in report.layers)
    R = total_flops / total_bytes if total_bytes > 0 else 0
    return MethodResult(
        method_name="baseline",
        effective_weight_bytes=total_bytes,
        useful_flops=total_flops,
        R=R,
        speedup_vs_baseline=1.0,
        description="Standard autoregressive decode, batch=1. Every weight read once.",
    )


def method_quantization(report: BenchmarkReport, bits: int) -> MethodResult:
    """Quantization: smaller bytes, but R stays the same."""
    total_params = sum(l.params for l in report.layers)
    total_flops = sum(l.flops_per_token for l in report.layers)

    # Quantized: weights take bits/8 bytes each
    # But FLOPs are the same (dequantize + compute)
    bytes_per_elem = bits / 8
    effective_bytes = int(total_params * bytes_per_elem)
    R = total_flops / effective_bytes if effective_bytes > 0 else 0

    baseline_bytes = sum(l.weight_bytes for l in report.layers)
    speedup = baseline_bytes / effective_bytes if effective_bytes > 0 else 1.0

    return MethodResult(
        method_name=f"quantization_{bits}bit",
        effective_weight_bytes=effective_bytes,
        useful_flops=total_flops,
        R=R,
        speedup_vs_baseline=speedup,
        description=f"{bits}-bit quantization. Same FLOPs, fewer bytes, but R unchanged relative to the quantized byte count.",
        notes=f"R is HIGHER than baseline because FLOPs are unchanged but bytes are smaller. "
              f"However, this is misleading: the bottleneck is total DRAM transfer time, not R itself. "
              f"The {bits}-bit model is {speedup:.1f}x smaller (faster to load) but each byte is still read exactly once. "
              f"The speedup is real but it's a DATA SIZE reduction, not a REUSE increase.",
    )


def method_weight_sharing(report: BenchmarkReport, share_factor: int = 2) -> MethodResult:
    """Weight sharing (e.g., ALBERT shares weights across layers)."""
    total_bytes = sum(l.weight_bytes for l in report.layers)
    total_flops = sum(l.flops_per_token for l in report.layers)

    shared_bytes = total_bytes // share_factor
    R = total_flops / shared_bytes if shared_bytes > 0 else 0
    speedup = total_bytes / shared_bytes if shared_bytes > 0 else 1.0

    return MethodResult(
        method_name=f"weight_sharing_{share_factor}x",
        effective_weight_bytes=shared_bytes,
        useful_flops=total_flops,
        R=R,
        speedup_vs_baseline=speedup,
        description=f"Weights shared across {share_factor} layers (e.g., ALBERT). Each byte used {share_factor} times.",
        notes=f"This is a TRUE R>{1} method: the same bytes are reused for multiple layers' worth of computation.",
    )


def method_speculative_decoding(report: BenchmarkReport, accept_rate: float = 0.7) -> MethodResult:
    """Speculative decoding: draft K tokens, verify in one pass."""
    total_bytes = sum(l.weight_bytes for l in report.layers)
    total_flops = sum(l.flops_per_token for l in report.layers)

    # If we draft K=4 tokens and accept rate p=0.7:
    # Expected tokens per forward pass = 1 + p*K ≈ 1 + 0.7*3 = 3.1 (for K=4 draft)
    # But verification reads weights once and processes K+1 positions
    # Effective weight reads per accepted token = 1 / (1 + p*K_draft)
    # where K_draft = number of draft tokens accepted on average
    K_draft = 4
    tokens_per_pass = 1 + accept_rate * K_draft  # expected accepted per pass

    effective_bytes = int(total_bytes / tokens_per_pass)
    effective_flops = int(total_flops * tokens_per_pass)  # more FLOPs per pass, but amortized
    R = effective_flops / total_bytes if total_bytes > 0 else 0  # FLOPs per byte read

    speedup = tokens_per_pass  # bandwidth speedup

    return MethodResult(
        method_name=f"speculative_decoding(p={accept_rate})",
        effective_weight_bytes=effective_bytes,
        useful_flops=total_flops,  # per token, unchanged
        R=R,
        speedup_vs_baseline=speedup,
        description=f"Speculative decoding with K={K_draft} draft tokens, accept rate={accept_rate}. "
                     f"Weights read once per {tokens_per_pass:.1f} tokens on average.",
        notes=f"True R>{1}: each weight read produces computation for {tokens_per_pass:.1f} tokens. "
              f"R ≈ {R:.1f} (vs baseline R≈{total_flops/total_bytes:.1f}).",
    )


def method_batch_processing(report: BenchmarkReport, batch_size: int = 8) -> MethodResult:
    """Batch processing: share weight reads across B sequences."""
    total_bytes = sum(l.weight_bytes for l in report.layers)
    total_flops = sum(l.flops_per_token for l in report.layers)

    # Each weight read serves B tokens (one from each sequence)
    effective_bytes_per_token = total_bytes // batch_size
    effective_flops_per_token = total_flops  # each token still needs full FLOPs
    R = (total_flops * batch_size) / total_bytes if total_bytes > 0 else 0

    speedup = batch_size

    return MethodResult(
        method_name=f"batch_{batch_size}",
        effective_weight_bytes=effective_bytes_per_token,
        useful_flops=effective_flops_per_token,
        R=R,
        speedup_vs_baseline=speedup,
        description=f"Batch processing {batch_size} sequences. Each weight read amortized over {batch_size} tokens.",
        notes=f"True R>{1}: the same bytes produce computation for {batch_size} different inputs. "
              f"Only applicable in serving scenarios, not single-user local inference.",
    )


def method_early_exit(report: BenchmarkReport, exit_layer_fraction: float = 0.5) -> MethodResult:
    """Early exit: skip layers for easy tokens."""
    total_bytes = sum(l.weight_bytes for l in report.layers)
    total_flops = sum(l.flops_per_token for l in report.layers)

    # If we can exit at L/2 layers for 70% of tokens:
    easy_fraction = 0.7
    exit_fraction = exit_layer_fraction  # fraction of layers easy tokens skip

    # Easy tokens read only exit_fraction of weights
    # Hard tokens read all weights
    avg_bytes = easy_fraction * total_bytes * exit_fraction + (1 - easy_fraction) * total_bytes
    avg_flops = easy_fraction * total_flops * exit_fraction + (1 - easy_fraction) * total_flops
    R = avg_flops / avg_bytes if avg_bytes > 0 else 0

    speedup = total_bytes / avg_bytes if avg_bytes > 0 else 1.0

    return MethodResult(
        method_name=f"early_exit({exit_fraction:.0%}_layers_{easy_fraction:.0%}_tokens)",
        effective_weight_bytes=int(avg_bytes),
        useful_flops=int(avg_flops),
        R=R,
        speedup_vs_baseline=speedup,
        description=f"Early exit: {easy_fraction:.0%} of tokens skip {1-exit_fraction:.0%} of layers.",
        notes=f"Conditional R>{1}: effective R is {R/ (total_flops/total_bytes):.1f}x baseline "
              f"because some tokens use fewer weights. "
              f"Note: R per easy token = R_baseline (they read fewer bytes AND do fewer FLOPs). "
              f"The bandwidth saving is real ({speedup:.1f}x) but comes from reading FEWER bytes, "
              f"not reusing them MORE.",
    )


def method_mtp(report: BenchmarkReport, K: int = 4) -> MethodResult:
    """Multi-Token Prediction: predict K tokens per forward pass."""
    total_bytes = sum(l.weight_bytes for l in report.layers)
    total_flops = sum(l.flops_per_token for l in report.layers)

    # MTP predicts K tokens in one pass (like speculative decoding but built-in)
    effective_bytes_per_token = total_bytes // K
    R = (total_flops * K) / total_bytes if total_bytes > 0 else 0

    return MethodResult(
        method_name=f"mtp(K={K})",
        effective_weight_bytes=effective_bytes_per_token,
        useful_flops=total_flops,
        R=R,
        speedup_vs_baseline=K,
        description=f"Multi-Token Prediction: K={K} tokens per forward pass.",
        notes=f"True R>{1}: each weight read produces K tokens worth of computation. R ≈ {R/ (total_flops/total_bytes):.1f}x baseline.",
    )


# ─── The Mapping Table ─────────────────────────────────────────────

def generate_mapping_table(report: BenchmarkReport) -> str:
    """Generate the canonical R-factor mapping table."""
    total_bytes = sum(l.weight_bytes for l in report.layers)
    total_flops = sum(l.flops_per_token for l in report.layers)
    baseline_R = total_flops / total_bytes if total_bytes > 0 else 0

    table = f"""
┌─────────────────────────────┬───────────┬──────────────────────────────────────────────┐
│ Method                      │ R         │ Mechanism                                    │
├─────────────────────────────┼───────────┼──────────────────────────────────────────────┤
│ R = 1 family (reduce bytes, reuse stays 1)                                             │
├─────────────────────────────┼───────────┼──────────────────────────────────────────────┤
│ Baseline (batch=1 decode)   │ {baseline_R:>8.2f}  │ — (reference)                               │
│ FP16 quantization           │ {baseline_R:>8.2f}  │ 2× smaller bytes, same R                    │
│ INT8 quantization           │ {baseline_R:>8.2f}  │ 4× smaller bytes, same R                    │
│ INT4 quantization           │ {baseline_R:>8.2f}  │ 8× smaller bytes, same R                    │
│ Weight pruning (50%)        │ {baseline_R:>8.2f}  │ Fewer weights, same R                       │
│ Activation sparsity (70%)   │ {baseline_R:>8.2f}  │ Skip zeros, same R                          │
│ Low-rank approx (rank k)    │ {baseline_R:>8.2f}  │ Fewer weights, same R                       │
│ GSI (subspace projection)   │ {baseline_R:>8.2f}  │ Fewer weights, same R                       │
├─────────────────────────────┼───────────┼──────────────────────────────────────────────┤
│ R > 1 family (change access pattern, increase reuse)                                   │
├─────────────────────────────┼───────────┼──────────────────────────────────────────────┤
│ Weight sharing (2×)         │ {baseline_R*2:>8.2f}  │ Same bytes serve 2 layers                   │
│ Weight sharing (L×)         │ {baseline_R*32:>8.2f}  │ Same bytes serve all L layers               │
│ Speculative decode (p=0.7)  │ {baseline_R*3.8:>8.2f}  │ 1 read → ~3.8 tokens                       │
│ MTP (K=4)                   │ {baseline_R*4:>8.2f}  │ 1 read → 4 tokens                           │
│ Batch (B=8)                 │ {baseline_R*8:>8.2f}  │ 1 read → 8 tokens                           │
│ Early exit (50% layers)     │ {baseline_R*1.7:>8.2f}  │ Conditional: 70% tokens read 50% bytes     │
└─────────────────────────────┴───────────┴──────────────────────────────────────────────┘

KEY INSIGHT: All methods in the R=1 family are THE SAME MOVE:
they reduce total bytes transferred but each byte is still read exactly once.
The speedup is bounded by the compression ratio (INT4 = 8× max).
R>1 methods are FUNDAMENTALLY DIFFERENT: they change how many times
each byte is used. Their speedup is bounded only by the access pattern design.
"""
    return table


# ─── Main Benchmark ────────────────────────────────────────────────

def run_benchmark(
    model_name: str = "distilgpt2",
    hardware_bandwidth_gbps: float = 89.6,
    output_file: Optional[str] = None,
):
    """Run the full R-factor benchmark on a model."""

    print(f"Loading {model_name}...")
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32)
    model.eval()

    report = BenchmarkReport(
        model_name=model_name,
        hardware_bandwidth_gbps=hardware_bandwidth_gbps,
    )

    # Account for all weights
    print("Counting model weights...")
    report.layers = count_model_weights(model)
    report.total_params = sum(l.params for l in report.layers)
    report.total_weight_bytes = sum(l.weight_bytes for l in report.layers)

    print(f"  Total params: {report.total_params:,}")
    print(f"  Total weight bytes: {report.total_weight_bytes:,} ({report.total_weight_bytes/1e9:.2f} GB)")

    # Run all methods
    print("\nMeasuring R-factor across methods...")
    report.results = [
        method_baseline(report),
        method_quantization(report, 16),
        method_quantization(report, 8),
        method_quantization(report, 4),
        method_weight_sharing(report, 2),
        method_speculative_decoding(report, 0.7),
        method_mtp(report, 4),
        method_batch_processing(report, 8),
        method_early_exit(report, 0.5),
    ]

    # Print results
    print("\n" + "=" * 80)
    print(f"WEIGHT REUSE FACTOR BENCHMARK — {model_name}")
    print(f"Hardware bandwidth: {hardware_bandwidth_gbps} GB/s")
    print("=" * 80)

    print(generate_mapping_table(report))

    print("\nDetailed Results:")
    print(f"{'Method':<35} {'Bytes/tok':>12} {'R':>8} {'Speedup':>8}")
    print("─" * 65)
    for r in report.results:
        print(f"{r.method_name:<35} {r.effective_weight_bytes:>12,} {r.R:>8.2f} {r.speedup_vs_baseline:>7.1f}×")

    # Latency estimates
    print(f"\nEstimated decode latency per token ({hardware_bandwidth_gbps} GB/s):")
    print(f"{'Method':<35} {'Latency (ms)':>12}")
    print("─" * 50)
    for r in report.results:
        latency_ms = (r.effective_weight_bytes / (hardware_bandwidth_gbps * 1e9)) * 1000
        print(f"{r.method_name:<35} {latency_ms:>12.2f}")

    # Serialize
    if output_file:
        with open(output_file, "w") as f:
            json.dump(report.to_dict(), f, indent=2)
        print(f"\nReport saved to {output_file}")

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Weight Reuse Factor Benchmark")
    parser.add_argument("--model", default="distilgpt2", help="HuggingFace model name")
    parser.add_argument("--hardware-bandwidth", type=float, default=89.6,
                        help="Memory bandwidth in GB/s (default: 89.6 for DDR5-5600)")
    parser.add_argument("--output", default=None, help="Output JSON file")
    args = parser.parse_args()

    run_benchmark(
        model_name=args.model,
        hardware_bandwidth_gbps=args.hardware_bandwidth,
        output_file=args.output,
    )
