"""Experiment 04b: SAE feature-level analysis of carry propagation"""
import sys
sys.path.insert(0, "/root/tbanktt")

import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.model_utils import load_model_and_tokenizer, get_layer_types, is_attention_layer
from src.data_utils import (
    generate_no_carry_pair, generate_carry_pair, make_example,
)
from src.sae import (
    SparseAutoencoder, train_sae, collect_sae_activations,
    get_top_sae_features, compare_sae_features, save_sae,
)
from src.viz import RESULTS_DIR

import random

print("=" * 60)
print("EXPERIMENT 04b: SAE Feature Analysis")
print("=" * 60)

model, tokenizer = load_model_and_tokenizer()
layer_types = get_layer_types(model)
hidden_size = model.config.hidden_size
print(f"Hidden size: {hidden_size}, Layers: {layer_types}")

# --- Generate prompts ---
rng = random.Random(789)
n_samples = 80

carry_prompts = []
no_carry_prompts = []
for _ in range(n_samples):
    a, b = generate_carry_pair(3, 1, rng)
    carry_prompts.append(make_example(a, b).prompt)
    a, b = generate_no_carry_pair(3, rng)
    no_carry_prompts.append(make_example(a, b).prompt)

all_prompts = carry_prompts + no_carry_prompts
print(f"Carry prompts: {len(carry_prompts)}, No-carry prompts: {len(no_carry_prompts)}")

# --- Determine which layers to analyze ---
# Focus on: one early conv, one late conv, and all attention layers
attn_layers = [i for i, t in enumerate(layer_types) if is_attention_layer(t)]
target_layers = [0, max(0, attn_layers[0] - 1)] + attn_layers[:3]
target_layers = sorted(set(target_layers))
print(f"Target layers for SAE: {target_layers}")

for layer_idx in target_layers:
    lt = layer_types[layer_idx]
    print(f"\n{'='*50}")
    print(f"LAYER {layer_idx} ({lt})")
    print(f"{'='*50}")

    # --- Collect activations ---
    print("  Collecting carry activations...")
    carry_acts = collect_sae_activations(model, tokenizer, carry_prompts, layer_idx, device=model.device)
    print(f"  Carry activations shape: {carry_acts.shape}")

    print("  Collecting no-carry activations...")
    no_carry_acts = collect_sae_activations(model, tokenizer, no_carry_prompts, layer_idx, device=model.device)
    print(f"  No-carry activations shape: {no_carry_acts.shape}")

    all_acts = torch.cat([carry_acts, no_carry_acts], dim=0)

    # --- Train SAE ---
    sae_dim = min(hidden_size * 4, 4096)
    topk_val = max(1, sae_dim // 20)  # ~5% sparsity
    print(f"  Training SAE (input={hidden_size}, hidden={sae_dim}, topk={topk_val})...")
    sae = SparseAutoencoder(hidden_size, sae_dim, activation="topk", topk=topk_val)
    history = train_sae(sae, all_acts, n_epochs=300, batch_size=512, lr=3e-4, device=model.device)

    final = history[-1]
    print(f"  Final: mse={final['mse']:.6f}, sparsity={final['sparsity']:.3f}")

    save_sae(sae, RESULTS_DIR / f"sae_layer_{layer_idx}.pt")

    # --- Compare features between carry and no-carry ---
    print("  Comparing carry vs no-carry features...")
    comparison = compare_sae_features(sae, carry_acts, no_carry_acts, device=model.device)

    mean_diff = comparison["mean_diff"]
    freq_diff = comparison["freq_diff"]

    # Top differentiating features by mean activation
    top_k = 20
    _, top_carry_feats = mean_diff.topk(top_k)
    _, top_nocarry_feats = (-mean_diff).topk(top_k)

    print(f"\n  Top {top_k} features more active for CARRY:")
    for idx in top_carry_feats[:10]:
        print(f"    Feature {idx.item():4d}: carry_mean={comparison['mean_carry'][idx]:.4f}, "
              f"no_carry_mean={comparison['mean_no_carry'][idx]:.4f}, "
              f"diff={mean_diff[idx]:+.4f}")

    print(f"\n  Top {top_k} features more active for NO-CARRY:")
    for idx in top_nocarry_feats[:10]:
        print(f"    Feature {idx.item():4d}: carry_mean={comparison['mean_carry'][idx]:.4f}, "
              f"no_carry_mean={comparison['mean_no_carry'][idx]:.4f}, "
              f"diff={mean_diff[idx]:+.4f}")

    # --- Plot: Feature activation difference ---
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # 1. Histogram of mean_diff
    ax = axes[0, 0]
    diffs = mean_diff.numpy()
    ax.hist(diffs, bins=80, color="#3498db", alpha=0.7, edgecolor="white")
    ax.axvline(x=0, color="black", linewidth=1)
    ax.set_xlabel("Mean Activation Difference (carry - no_carry)")
    ax.set_ylabel("Count")
    ax.set_title(f"Layer {layer_idx} ({lt}): Feature Activation Differences")

    # 2. Top differentiating features bar chart
    ax = axes[0, 1]
    top_n = 15
    top_indices = torch.argsort(mean_diff.abs(), descending=True)[:top_n]
    top_vals = mean_diff[top_indices].numpy()
    top_names = [f"F{idx.item()}" for idx in top_indices]
    colors = ["#e74c3c" if v > 0 else "#3498db" for v in top_vals]
    ax.barh(range(len(top_names)), top_vals, color=colors)
    ax.set_yticks(range(len(top_names)))
    ax.set_yticklabels(top_names)
    ax.set_xlabel("Mean Diff (carry - no_carry)")
    ax.set_title(f"Top {top_n} Differentiating Features")
    ax.invert_yaxis()
    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(facecolor="#e74c3c", label="More active for carry"),
        Patch(facecolor="#3498db", label="More active for no-carry"),
    ])

    # 3. Frequency difference
    ax = axes[1, 0]
    fdiffs = freq_diff.numpy()
    ax.hist(fdiffs, bins=80, color="#2ecc71", alpha=0.7, edgecolor="white")
    ax.axvline(x=0, color="black", linewidth=1)
    ax.set_xlabel("Frequency Difference (carry - no_carry)")
    ax.set_ylabel("Count")
    ax.set_title("Feature Firing Frequency Differences")

    # 4. Scatter: mean activation vs frequency
    ax = axes[1, 1]
    ax.scatter(
        comparison["mean_carry"].numpy(),
        comparison["mean_no_carry"].numpy(),
        alpha=0.3, s=5, c="#9b59b6",
    )
    max_val = max(comparison["mean_carry"].max(), comparison["mean_no_carry"].max()).item()
    ax.plot([0, max_val], [0, max_val], "k--", alpha=0.5)
    ax.set_xlabel("Mean Activation (carry)")
    ax.set_ylabel("Mean Activation (no-carry)")
    ax.set_title("Feature Activation: Carry vs No-Carry")

    fig.suptitle(f"SAE Analysis — Layer {layer_idx} ({lt})", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = RESULTS_DIR / f"sae_analysis_L{layer_idx}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")

    # --- Training loss curve ---
    fig, ax = plt.subplots(figsize=(8, 4))
    epochs = range(len(history))
    ax.plot(epochs, [h["mse"] for h in history], label="MSE", color="#e74c3c")
    ax.plot(epochs, [h["total"] for h in history], label="Total", color="#3498db")
    ax2 = ax.twinx()
    ax2.plot(epochs, [h["sparsity"] for h in history], label="Sparsity", color="#2ecc71", linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax2.set_ylabel("Sparsity (fraction active)")
    ax.set_title(f"SAE Training — Layer {layer_idx}")
    ax.legend(loc="upper left")
    ax2.legend(loc="upper right")
    path = RESULTS_DIR / f"sae_training_L{layer_idx}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")

    # --- Save feature data ---
    feature_data = {
        "layer_idx": layer_idx,
        "layer_type": lt,
        "sae_dim": sae_dim,
        "final_mse": final["mse"],
        "final_sparsity": final["sparsity"],
        "top_carry_features": top_carry_feats.tolist(),
        "top_nocarry_features": top_nocarry_feats.tolist(),
        "top_carry_diffs": mean_diff[top_carry_feats].tolist(),
        "top_nocarry_diffs": mean_diff[top_nocarry_feats].tolist(),
    }
    with open(RESULTS_DIR / f"sae_features_L{layer_idx}.json", "w") as f:
        json.dump(feature_data, f, indent=2)

# --- Cross-layer comparison ---
print("\n" + "=" * 60)
print("CROSS-LAYER SAE COMPARISON")
print("=" * 60)

fig, axes = plt.subplots(1, len(target_layers), figsize=(5 * len(target_layers), 5), sharey=True)
if len(target_layers) == 1:
    axes = [axes]

for ax_idx, layer_idx in enumerate(target_layers):
    fpath = RESULTS_DIR / f"sae_features_L{layer_idx}.json"
    if not fpath.exists():
        continue
    with open(fpath) as f:
        fdata = json.load(f)

    diffs = fdata["top_carry_diffs"][:10]
    labels = [f"F{i}" for i in fdata["top_carry_features"][:10]]
    lt = fdata["layer_type"]

    axes[ax_idx].barh(range(len(labels)), diffs, color="#e74c3c" if lt == "attention" else "#3498db")
    axes[ax_idx].set_yticks(range(len(labels)))
    axes[ax_idx].set_yticklabels(labels)
    axes[ax_idx].set_title(f"L{layer_idx} ({lt[:3]})")
    axes[ax_idx].invert_yaxis()

axes[0].set_ylabel("SAE Feature")
fig.suptitle("Top Carry-Specific SAE Features Across Layers", fontsize=13, fontweight="bold")
plt.tight_layout()
path = RESULTS_DIR / "sae_cross_layer_comparison.png"
fig.savefig(path, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {path}")

print("\n[DONE] Experiment 04b complete.")
