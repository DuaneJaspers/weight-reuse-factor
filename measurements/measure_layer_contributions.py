#!/usr/bin/env python3
"""
Layer Contribution Measurement
==============================
Measures per-layer hidden-state change across diverse input tokens.

Validates the claim: "Top-3 of 6 layers explain 80% of hidden state change"
and "token embeddings predict layer contribution (R² = 0.70)".

Usage:
    python3.12 measure_layer_contributions.py
"""

import numpy as np
import torch
import warnings
warnings.filterwarnings("ignore")

def main():
    print("Loading distilgpt2...")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model = AutoModelForCausalLM.from_pretrained("distilgpt2", torch_dtype=torch.float32)
    tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
    model.eval()

    n_layers = model.config.n_layer
    d_model = model.config.n_embd
    print(f"Model: {n_layers} layers, d_model={d_model}")

    texts = [
        "The quick brown fox jumps over the lazy dog and runs through",
        "In machine learning, a neural network consists of layers of neurons",
        "def fibonacci(n): return n if n < 2 else fibonacci(n-1) + fibonacci",
        "The capital of France is Paris and the capital of Japan is Tokyo",
        "Once upon a time in a galaxy far far away there lived a",
        "The weather today is sunny with a chance of rain in the",
        "She opened the door and saw a beautiful garden filled with",
        "To be or not to be that is the question whether tis nobler",
        "The square root of 144 is 12 and the square root of 169 is",
        "Artificial intelligence will transform the future of work and society",
        "Quantum mechanics describes the behavior of particles at the atomic",
        "The stock market crashed in 1929 leading to the Great Depression",
        "Photosynthesis converts sunlight into chemical energy through a",
        "The Roman Empire fell in 476 AD after centuries of decline",
        "In distributed systems, the CAP theorem states that you can only",
    ]

    all_embeddings = []
    all_layer_contributions = []

    print(f"Running forward passes on {len(texts)} texts...")
    with torch.no_grad():
        for text in texts:
            inputs = tokenizer(text, return_tensors="pt")
            input_ids = inputs["input_ids"]
            embeddings = model.transformer.wte(input_ids).squeeze(0)
            outputs = model(input_ids, output_hidden_states=True)
            hidden_states = outputs.hidden_states

            seq_len = input_ids.shape[1]
            for t in range(seq_len):
                emb = embeddings[t].numpy()
                all_embeddings.append(emb)
                contributions = []
                for l in range(n_layers):
                    delta = (hidden_states[l+1][0, t] - hidden_states[l][0, t]).norm().item()
                    contributions.append(delta)
                all_layer_contributions.append(contributions)

    all_embeddings = np.array(all_embeddings)
    all_layer_contrib = np.array(all_layer_contributions)
    N = len(all_embeddings)

    print(f"\nCollected {N} token samples")

    # ANALYSIS 1: Concentration
    print("\n" + "=" * 60)
    print("ANALYSIS 1: Layer contribution concentration")
    print("=" * 60)

    top2_fracs, top3_fracs = [], []
    for i in range(N):
        s = np.sort(all_layer_contrib[i])[::-1]
        total = s.sum()
        top2_fracs.append(s[:2].sum() / total)
        top3_fracs.append(s[:3].sum() / total)

    print(f"  Top-2 layer concentration: mean={np.mean(top2_fracs):.0%}, median={np.median(top2_fracs):.0%}")
    print(f"  Top-3 layer concentration: mean={np.mean(top3_fracs):.0%}, median={np.median(top3_fracs):.0%}")
    print(f"  Tokens where top-2 > 60%: {sum(1 for f in top2_fracs if f > 0.6)}/{N}")
    print(f"  Tokens where top-3 > 70%: {sum(1 for f in top3_fracs if f > 0.7)}/{N}")

    # ANALYSIS 2: Embedding predictability (LOO Ridge R²)
    print("\n" + "=" * 60)
    print("ANALYSIS 2: Embedding → layer contribution (LOO Ridge R²)")
    print("=" * 60)

    for l in range(n_layers):
        X = all_embeddings
        y = all_layer_contrib[:, l]
        loo_errors = []
        for i in range(N):
            mask = np.ones(N, dtype=bool)
            mask[i] = False
            X_train, y_train = X[mask], y[mask]
            X_test, y_test = X[i:i+1], y[i:i+1]
            lam = 1.0
            A = X_train.T @ X_train + lam * np.eye(d_model)
            b = X_train.T @ y_train
            w = np.linalg.solve(A, b)
            pred = X_test @ w
            loo_errors.append((pred[0] - y_test[0])**2)
        mse = np.mean(loo_errors)
        r2 = 1 - mse / np.var(y)
        print(f"  Layer {l}: R² = {r2:.3f}")

    # ANALYSIS 3: Dominant layer distribution
    print("\n" + "=" * 60)
    print("ANALYSIS 3: Dominant layer distribution")
    print("=" * 60)
    dominant = np.argmax(all_layer_contrib, axis=1)
    unique, counts = np.unique(dominant, return_counts=True)
    print(f"  {dict(zip(unique.tolist(), counts.tolist()))}")
    print(f"  → {'STATIC (always same dominant layer)' if len(unique)==1 else 'DYNAMIC (varies per token)'}")


if __name__ == "__main__":
    main()
