# Weight Reuse Factor (R)

*A metric and benchmark for understanding LLM inference optimization axes.*

**Version:** 1.0.0 | **License:** CC-BY-4.0 | **Date:** 2026-06-15

---

## What is this?

A position paper + reproducible benchmark showing that quantization, pruning, sparsity, and low-rank approximation are **all the same optimization** — they reduce weight bytes but leave reuse at R=1. The real design space is the **reuse axis** (R > 1), which is almost entirely unexplored.

**R = useful\_FLOPs / DRAM\_bytes\_read**

| | Reduce bytes (C) | Increase reuse (R) |
|---|---|---|
| **What it does** | Smaller model | Same bytes, more uses |
| **Methods** | Quant, prune, sparse, low-rank | Weight share, spec decode, MTP, batch |
| **Ceiling** | Bit width / model quality | Access pattern design |
| **State of art** | Diminishing returns (INT4→INT2) | Wide open |

---

## The Core Finding

Every method in the "reduce bytes" family has the same R — each weight byte crosses the memory bus exactly once. They differ only in how much they shrink the payload. Meanwhile, R > 1 methods change the fundamental access pattern, and the combined C×R design space is almost entirely empty.

---

## Quick Start

```bash
# Requires Python 3.11+ with torch + transformers
python benchmark.py --model distilgpt2 --hardware-bandwidth 89.6 --output results.json
```

Sample output:

```
Method                              Bytes/tok            R   Speedup
─────────────────────────────────────────────────────────────────────
baseline                           331,198,464        0.50       1.0×
quantization_16bit                 165,599,232        1.00       2.0×
quantization_8bit                   82,799,616        2.00       4.0×
quantization_4bit                   41,399,808        4.00       8.0×
weight_sharing_2x                  165,599,232        1.00       2.0×
speculative_decoding(p=0.7)         87,157,490        1.90       3.8×
mtp(K=4)                            82,799,616        2.00       4.0×
batch_8                             41,399,808        4.00       8.0×
early_exit(50%_layers_70%_tokens)  194,675,213        0.85       1.7×
```

---

## Files

| File | Description |
|------|-------------|
| `R_FACTOR.md` | Position paper: formal definition, mapping table, implications |
| `benchmark.py` | Reproducible benchmark — measures R for any HuggingFace model |
| `results/` | Measured output from benchmark runs |
| `measurements/` | Empirical evidence (layer contribution, embedding predictability) |

---

## Key Claims

1. **Quantization ≠ optimization.** It's compression. R stays at 1.
2. **All C-axis methods are the same move.** INT4 and 50% pruning achieve the same thing: fewer bytes, same reuse pattern.
3. **The C×R matrix is almost entirely empty.** No published method combines INT4 with MTP. Combined optimization is a frontier.
4. **Consumer hardware (89.6 GB/s) is untested.** All major R>1 papers use A100/H100 (900+ GB/s). The bandwidth gap makes R>1 proportionally more impactful on consumer devices.

---

## ⚠️ 90-Day Stop-Loss

This is a position paper, not a product. It ships with a stop-loss:

- **Kill date:** 2026-09-13 (90 days from publication)
- **Success criterion:** Either (a) the R-factor metric is cited/adopted by at least one external project, or (b) the combined C×R design space produces a measurable improvement (≥2× over best single-axis method) in a real benchmark.
- **If neither:** This becomes a blog post, not a research contribution. The metric may be wrong, the design space may be empty for good reasons, or the field may already have moved on.
- **What would falsify this:** A paper showing that R>1 methods always degrade quality enough that C-axis optimization remains strictly dominant.

---

## Reproducibility

```bash
# Install dependencies
pip install torch transformers numpy

# Run the benchmark
python benchmark.py --model distilgpt2

# With consumer hardware bandwidth
python benchmark.py --model distilgpt2 --hardware-bandwidth 89.6

# Try a larger model
python benchmark.py --model microsoft/phi-2 --hardware-bandwidth 89.6
```

---

## Citation

```bibtex
@misc{weightreusefactor2026,
  title={The Weight Reuse Factor: Why Half of LLM Inference Optimization Targets the Wrong Variable},
  author={Duane},
  year={2026},
  version={1.0.0},
  license={CC-BY-4.0},
  url={https://github.com/duane/weight-reuse-factor}
}
```

---

## License

CC-BY-4.0 — Attribution required. Commercial use permitted.
