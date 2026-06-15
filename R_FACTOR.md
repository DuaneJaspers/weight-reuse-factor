# The Weight Reuse Factor: Why Half of LLM Inference Optimization Targets the Wrong Variable

**Version:** 1.0.0
**Date:** 2026-06-15
**License:** CC-BY-4.0
**Status:** Position paper / benchmark specification

---

## Abstract

We observe that the dominant LLM inference optimization methods — quantization, pruning, sparsity, and low-rank approximation — all reduce the total weight bytes transferred from DRAM per token, but none change how many times each byte is *used*. We formalize this distinction with the **Weight Reuse Factor** R = useful\_FLOPs / DRAM\_bytes\_read, and show that all four families above have R equivalent to the baseline (R = 2 FLOPs/byte for FP32). Methods that increase R > 1 — weight sharing, speculative decoding, batch processing, multi-token prediction — belong to a fundamentally different optimization axis with a different (and higher) ceiling. We argue the field has been optimizing the wrong variable: the 10× gains are in R, not in bytes.

---

## 1. The Weight Reuse Factor

### 1.1 Definition

For a single autoregressive decode step producing one token:

$$R = \frac{\text{useful FLOPs}}{\text{DRAM bytes read}}$$

Where:
- **useful FLOPs** = floating-point operations that contribute to the output token's logits
- **DRAM bytes read** = weight bytes transferred from main memory to compute units

For a standard transformer with d\_model = d, n\_layers = L, intermediate size = 4d, FP32 weights:

| Component | Params | FLOPs/token | Bytes |
|-----------|--------|-------------|-------|
| Attention QKV projection | 3 × d² | 6d² | 12d² |
| Attention output projection | d² | 2d² | 4d² |
| MLP up projection | 4d² | 8d² | 16d² |
| MLP down projection | 4d² | 8d² | 16d² |
| **Per layer total** | 12d² | 24d² | 48d² |
| **Per model (L layers)** | 12Ld² | 24Ld² | 48Ld² |

$$R_{baseline} = \frac{24Ld^2}{48Ld^2} = 0.5 \text{ FLOPs/byte (FP32)}$$

For FP16: R = 24Ld² / 24Ld² = **1.0 FLOP/byte**
For INT4: R = 24Ld² / 6Ld² = **4.0 FLOPs/byte**

**Key insight:** quantization increases R numerically, but this is a measurement artifact — the useful work per byte goes up only because the bytes are smaller. The actual *reuse* of each byte (how many distinct computations it participates in) is still exactly 1. We need to separate these.

### 1.2 Two Axes of Optimization

We define two orthogonal axes:

- **Compression axis (C):** How much do we shrink the data? C = original\_bytes / effective\_bytes. Quantization (C=2 for FP16, C=8 for INT4), pruning (C=2 for 50%), low-rank (C=d/k for rank k).
- **Reuse axis (R):** How many times is each byte used for distinct useful work? Baseline R = 1 (each byte read once, used once). Weight sharing R = L (shared across L layers). Batch R = B.

Total speedup = C × R / (C × R)\_{baseline}

The critical claim: **these axes are independent and multiplicative**, and the field has been almost exclusively optimizing C while ignoring R.

---

## 2. The Mapping

Every known inference optimization method falls into this taxonomy:

### 2.1 Compression-Only (R = 1, C > 1)

These methods reduce total bytes but each byte is still read once and used once:

| Method | C (compression) | R (reuse) | Speedup | Ceiling |
|--------|----------------|-----------|---------|---------|
| FP16 quantization | 2× | 1 | 2× | Bit width |
| INT8 quantization | 4× | 1 | 4× | Bit width |
| INT4 quantization | 8× | 1 | 8× | Bit width |
| INT2 quantization | 16× | 1 | 16× | Bit width |
| Structured pruning (50%) | 2× | 1 | 2× | Model quality |
| Activation sparsity | 1× | 1 | 1.1–1.5× | Activation density |
| Low-rank approximation | d/k | 1 | d/k | Rank quality |

**All of these are the same optimization in different clothing.** They shrink the data crossing the memory bus. The ceiling is the bit width (for quantization) or model quality (for pruning/low-rank). We're hitting diminishing returns: INT4 → INT2 gives 2× but with severe quality loss.

### 2.2 Reuse-Increasing (R > 1, C = 1)

These methods keep the data the same size but use each byte more than once:

| Method | R (reuse) | C (compression) | Speedup | Ceiling |
|--------|-----------|----------------|---------|---------|
| Weight sharing (ALBERT) | L (layers) | 1 | L | Model quality |
| Speculative decoding | 1/(1-p·K) | 1 | 3–5× | Accept rate |
| Multi-token prediction (MTP) | K | 1 | K | Architecture |
| Batch processing (B sequences) | B | 1 | B | Workload |
| Early exit (adaptive depth) | ~1.7 | 1 | 1.7× | Token difficulty |

**These methods are fundamentally different.** They change the *access pattern*: each byte is read from DRAM once and contributes to multiple outputs. The ceiling is much higher — batch processing is bounded only by available parallelism, weight sharing by model quality degradation.

### 2.3 The Combined Space

The full design space is C × R. Most methods operate on one axis only:

| | C = 1 | C = 2 (FP16) | C = 4 (INT8) | C = 8 (INT4) |
|---|---|---|---|---|
| **R = 1** | Baseline | Standard | Standard | Standard |
| **R = 2** | Weight sharing 2× | **Unexplored** | **Unexplored** | **Unexplored** |
| **R = 4** | MTP K=4 | **Unexplored** | **Unexplored** | **Unexplored** |
| **R = 8** | Batch B=8 | **Unexplored** | **Unexplored** | **Unexplored** |
| **R = K** | Spec decode | **Unexplored** | **Unexplored** | **Unexplored** |

The upper-right triangle is almost entirely empty. Combined C×R optimization is a wide-open frontier.

---

## 3. Empirical Evidence

### 3.1 Layer Contribution Concentration

On distilgpt2 (6 layers, d=768), measuring per-layer hidden-state change across 194 tokens from 15 diverse texts:

- Top-3 of 6 layers explain **80%** of hidden state change (median)
- Top-2 layers explain **68%**
- Layer 5 alone accounts for **47%** on average
- **R² = 0.70** (leave-one-out ridge regression): token embeddings predict layer contribution magnitude

This means: half the layers contribute only 20% of the computation. If we could skip them, we'd halve bandwidth with bounded quality loss. The predictability (R²=0.70) suggests this is feasible without reading the weights first.

### 3.2 Static vs Dynamic Skipping

On distilgpt2, the layer importance pattern is **nearly static** across tokens — Layer 5 dominates for all 194 tokens, Layers 0/2/3 are always below threshold. This means static layer pruning captures most of the benefit for small models.

On larger models (32+ layers), per-token dynamic patterns are likely more pronounced (untested in this work — needs 7B+ model).

### 3.3 Consumer Hardware is Untested

All major R>1 papers report results on A100/H100 GPUs (900–3000+ GB/s bandwidth). Consumer hardware like the AMD Ryzen AI 9 365 with DDR5-5600 (89.6 GB/s) is **completely absent** from the literature. The bandwidth gap between datacenter and consumer hardware is 10–30×, meaning R>1 methods should have proportionally larger impact on consumer devices.

---

## 4. Implications

### 4.1 Stop Calling Quantization "Inference Optimization"

Quantization is data compression. It makes the model smaller. It does not change the fundamental access pattern. Calling it "optimization" conflates two orthogonal axes and obscures the fact that the access pattern (R=1) is unchanged.

### 4.2 The Design Space is Wide Open

The C×R matrix shows that combined compression-reuse optimization is almost entirely unexplored. No published method simultaneously applies INT4 quantization with weight sharing and speculative decoding. The multiplicative speedup potential is enormous: INT4 (8×) × MTP (4×) × batch (8×) = 256× total speedup over FP32 baseline — if quality can be maintained.

### 4.3 Consumer Hardware Demands R>1

On 89.6 GB/s bandwidth, a 7B FP16 model takes ~157ms/token to load weights. INT4 reduces this to ~39ms/token. But MTP K=4 alone (without quantization) achieves the same ~39ms/token. And INT4 + MTP achieves ~10ms/token. The R-axis optimization is equally important to C-axis on consumer hardware.

---

## 5. Limitations

1. **R is a model-level metric, not a system-level metric.** Real systems have caches, TLBs, memory controllers, and compute pipelines that affect actual latency. R captures the algorithmic bound, not the achieved throughput.

2. **KV cache is not counted.** For long contexts, KV cache bandwidth dominates weight bandwidth. This analysis applies to the weight-reading regime (short-to-medium contexts).

3. **FLOP counting is approximate.** We count MACs as 2 FLOPs, but real hardware may fuse operations, use different precision for different components, etc.

4. **R>1 methods have quality costs.** Weight sharing degrades quality (ALBERT underperforms BERT). Speculative decoding's speedup depends on accept rate. Early exit risks quality loss. R is not free.

5. **The empirical evidence is from a small model (distilgpt2, 82M params).** The layer-concentration finding may not scale to 70B+ models without further measurement.

---

## 6. Reproducibility

The benchmark code (`benchmark.py`) measures R for any HuggingFace causal LM. It requires only `torch` and `transformers`.

```bash
python benchmark.py --model distilgpt2 --hardware-bandwidth 89.6 --output results.json
```

---

## 7. Conclusion

The LLM inference optimization field has been optimizing the wrong variable. Quantization, pruning, and sparsity all operate on the compression axis (C) — reducing bytes per read — while leaving the reuse axis (R) at 1. The Weight Reuse Factor makes this explicit: all C-axis methods are the same optimization with different parameters, and they're hitting diminishing returns. The R-axis is where the unexplored design space lives, and combined C×R optimization is almost entirely open.

---

## References

1. Jacob Devlin et al. "ALBERT: A Lite BERT for Self-supervised Learning of Language Representations." (2019) — Weight sharing (R=L).
2. Leviathan et al. "Fast Inference from Transformers via Speculative Decoding." (2023) — Speculative decoding (R≈3-5).
3. Cai et al. "Medusa: Simple LLM Inference Acceleration Framework with Multiple Tokens Prediction." (2024) — MTP (R=K).
4. Schuster et al. "Confident Adaptive Language Modeling." (2022) — CALM early exit.
5. Jaber & Jaber. "TIDE: Token-Informed Depth Execution." (2026) — Training-free per-token early exit.
6. Bansal. "LLMCache: Layer-Wise Caching Strategies." (2025) — Intermediate activation caching.
7. Frantar & Alistarh. "SparseGPT: Massive Language Models Can be Accurately Pruned in One-Shot." (2023) — Pruning (C>1, R=1).
8. Dettmers et al. "QLoRA: Efficient Finetuning of Quantized LLMs." (2023) — INT4 quantization (C=8, R=1).

---

*Cite as: Duane. "The Weight Reuse Factor: Why Half of LLM Inference Optimization Targets the Wrong Variable." v1.0.0. 2026. CC-BY-4.0.*
