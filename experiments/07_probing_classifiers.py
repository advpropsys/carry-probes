"""Experiment 07: Linear probing classifiers for carry detection.

Train a simple linear probe at each layer's residual stream to predict
whether the addition example involves carry propagation. This reveals
WHERE in the model carry information is linearly represented.
"""
import sys
sys.path.insert(0, "/root/tbanktt")

import json
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from sklearn.metrics import accuracy_score, roc_auc_score

from src.model_utils import (
    load_model_and_tokenizer, get_layer_types, is_attention_layer,
    tokenize_prompt, get_model_layers,
)
from src.data_utils import (
    generate_no_carry_pair, generate_carry_pair, make_example, compute_carries,
)
from src.viz import RESULTS_DIR

print("=" * 60)
print("EXPERIMENT 07: Linear Probing Classifiers")
print("=" * 60)

model, tokenizer = load_model_and_tokenizer()
layer_types = get_layer_types(model)
n_layers = len(layer_types)
hidden_size = model.config.hidden_size
print(f"Layers: {n_layers}, hidden_size: {hidden_size}")

# --- Generate dataset ---
rng = random.Random(2024)
n_train, n_test = 200, 60

def make_dataset(n: int, rng: random.Random):
    examples = []
    labels = []  # 0=no carry, 1=has carry
    for _ in range(n // 2):
        a, b = generate_no_carry_pair(3, rng)
        examples.append(make_example(a, b))
        labels.append(0)
    for _ in range(n // 2):
        a, b = generate_carry_pair(3, 1, rng)
        examples.append(make_example(a, b))
        labels.append(1)
    # also label number of carries as regression target
    n_carries = [ex.num_carries for ex in examples]
    return examples, labels, n_carries

train_examples, train_labels, train_ncarries = make_dataset(n_train, rng)
test_examples, test_labels, test_ncarries = make_dataset(n_test, random.Random(999))
print(f"Train: {len(train_examples)} ({sum(train_labels)} carry, {len(train_labels)-sum(train_labels)} no-carry)")
print(f"Test:  {len(test_examples)} ({sum(test_labels)} carry, {len(test_labels)-sum(test_labels)} no-carry)")

# --- Collect activations at every layer ---
print("\nCollecting activations...")

def collect_all_layer_acts(model, examples, device):
    """Return dict[layer_idx] -> tensor of shape (n_examples, hidden_size).
    Uses the activation at the LAST token position (where prediction happens)."""
    layers = get_model_layers(model)
    n = len(examples)
    acts = {i: [] for i in range(n_layers)}
    hooks = []

    def make_hook(li):
        def hook_fn(module, inp, output):
            out = output[0] if isinstance(output, tuple) else output
            # last token position
            acts[li].append(out[0, -1].detach().cpu().float())
        return hook_fn

    for i in range(n_layers):
        h = layers[i].register_forward_hook(make_hook(i))
        hooks.append(h)

    for ex in tqdm(examples, desc="Collecting", leave=False):
        input_ids = tokenize_prompt(tokenizer, ex.prompt, device=device)
        with torch.no_grad():
            model(input_ids)

    for h in hooks:
        h.remove()

    return {i: torch.stack(acts[i]) for i in range(n_layers)}

train_acts = collect_all_layer_acts(model, train_examples, model.device)
test_acts = collect_all_layer_acts(model, test_examples, model.device)

train_y = torch.tensor(train_labels, dtype=torch.float32)
test_y = torch.tensor(test_labels, dtype=torch.float32)
train_nc = torch.tensor(train_ncarries, dtype=torch.float32)
test_nc = torch.tensor(test_ncarries, dtype=torch.float32)

# --- Also collect at embedding level (before any layers) ---
print("Collecting embedding activations...")
embed_acts_train = []
embed_acts_test = []

def embed_hook(module, inp, output):
    embed_acts_train.append(output[0, -1].detach().cpu().float())

layers = get_model_layers(model)
# hook on first layer input
def make_input_hook(storage):
    def hook_fn(module, inp, output):
        inp_tensor = inp[0] if isinstance(inp, tuple) else inp
        storage.append(inp_tensor[0, -1].detach().cpu().float())
    return hook_fn

h = layers[0].register_forward_hook(make_input_hook(embed_acts_train))
for ex in train_examples:
    input_ids = tokenize_prompt(tokenizer, ex.prompt, device=model.device)
    with torch.no_grad():
        model(input_ids)
h.remove()

h = layers[0].register_forward_hook(make_input_hook(embed_acts_test))
for ex in test_examples:
    input_ids = tokenize_prompt(tokenizer, ex.prompt, device=model.device)
    with torch.no_grad():
        model(input_ids)
h.remove()

embed_train = torch.stack(embed_acts_train)
embed_test = torch.stack(embed_acts_test)


# --- Train linear probes ---
print("\nTraining probes...")

class LinearProbe(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, x):
        return self.linear(x).squeeze(-1)

def train_probe(X_train, y_train, X_test, y_test, n_epochs=500, lr=1e-2, weight_decay=1e-3):
    probe = LinearProbe(X_train.shape[1])
    optimizer = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=weight_decay)

    for epoch in range(n_epochs):
        logits = probe(X_train)
        loss = F.binary_cross_entropy_with_logits(logits, y_train)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        train_logits = probe(X_train)
        test_logits = probe(X_test)

    train_preds = (train_logits > 0).float().numpy()
    test_preds = (test_logits > 0).float().numpy()
    train_probs = torch.sigmoid(train_logits).numpy()
    test_probs = torch.sigmoid(test_logits).numpy()

    train_acc = accuracy_score(y_train.numpy(), train_preds)
    test_acc = accuracy_score(y_test.numpy(), test_preds)
    try:
        train_auc = roc_auc_score(y_train.numpy(), train_probs)
        test_auc = roc_auc_score(y_test.numpy(), test_probs)
    except ValueError:
        train_auc = test_auc = 0.5

    return {
        "train_acc": train_acc,
        "test_acc": test_acc,
        "train_auc": train_auc,
        "test_auc": test_auc,
        "probe": probe,
    }


results = {}

# Embedding probe
print("  Probing embedding layer...")
res = train_probe(embed_train, train_y, embed_test, test_y)
results["embed"] = {"train_acc": res["train_acc"], "test_acc": res["test_acc"],
                     "train_auc": res["train_auc"], "test_auc": res["test_auc"]}
print(f"    Embed: train_acc={res['train_acc']:.3f}, test_acc={res['test_acc']:.3f}, test_auc={res['test_auc']:.3f}")

# Per-layer probes
for li in range(n_layers):
    lt = layer_types[li]
    res = train_probe(train_acts[li], train_y, test_acts[li], test_y)
    results[f"layer_{li}"] = {
        "train_acc": res["train_acc"], "test_acc": res["test_acc"],
        "train_auc": res["train_auc"], "test_auc": res["test_auc"],
        "layer_type": lt,
    }
    print(f"    Layer {li:2d} ({lt:14s}): train_acc={res['train_acc']:.3f}, "
          f"test_acc={res['test_acc']:.3f}, test_auc={res['test_auc']:.3f}")


# --- Also probe for NUMBER OF CARRIES (regression) ---
print("\n--- Regression Probes (predicting number of carries) ---")

class LinearRegressionProbe(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, x):
        return self.linear(x).squeeze(-1)

def train_regression_probe(X_train, y_train, X_test, y_test, n_epochs=500, lr=1e-2):
    probe = LinearRegressionProbe(X_train.shape[1])
    optimizer = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=1e-3)

    for epoch in range(n_epochs):
        preds = probe(X_train)
        loss = F.mse_loss(preds, y_train)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        train_preds = probe(X_train).numpy()
        test_preds = probe(X_test).numpy()

    train_mse = float(np.mean((train_preds - y_train.numpy()) ** 2))
    test_mse = float(np.mean((test_preds - y_test.numpy()) ** 2))
    # R^2
    ss_res = np.sum((test_preds - y_test.numpy()) ** 2)
    ss_tot = np.sum((y_test.numpy() - y_test.numpy().mean()) ** 2)
    r2 = 1 - ss_res / max(ss_tot, 1e-8)

    return {"train_mse": train_mse, "test_mse": test_mse, "r2": r2}

reg_results = {}
for li in range(n_layers):
    lt = layer_types[li]
    res = train_regression_probe(train_acts[li], train_nc, test_acts[li], test_nc)
    reg_results[f"layer_{li}"] = {**res, "layer_type": lt}
    print(f"    Layer {li:2d} ({lt:14s}): test_mse={res['test_mse']:.4f}, R²={res['r2']:.3f}")


# --- Positional probes (which token position encodes carry?) ---
print("\n--- Positional Probes (per-position at key layers) ---")

key_layers = [0, 2, 8, 10, 14]

def collect_all_positions(model, examples, layer_idx, device):
    layers_obj = get_model_layers(model)
    all_acts = []

    def hook_fn(module, inp, output):
        out = output[0] if isinstance(output, tuple) else output
        all_acts.append(out[0].detach().cpu().float())

    h = layers_obj[layer_idx].register_forward_hook(hook_fn)
    for ex in examples:
        input_ids = tokenize_prompt(tokenizer, ex.prompt, device=device)
        with torch.no_grad():
            model(input_ids)
    h.remove()
    return all_acts

positional_results = {}
for li in key_layers:
    print(f"\n  Layer {li} ({layer_types[li]}):")
    train_pos_acts = collect_all_positions(model, train_examples, li, model.device)
    test_pos_acts = collect_all_positions(model, test_examples, li, model.device)

    # all examples should have same seq len (3-digit + chat template)
    seq_len = train_pos_acts[0].shape[0]
    sample_ids = tokenize_prompt(tokenizer, train_examples[0].prompt, device=model.device)
    tok_labels = [tokenizer.decode([tid]) for tid in sample_ids[0].cpu().tolist()]

    pos_accs = []
    for pos in range(seq_len):
        X_tr = torch.stack([a[pos] for a in train_pos_acts])
        X_te = torch.stack([a[pos] for a in test_pos_acts])
        res = train_probe(X_tr, train_y, X_te, test_y, n_epochs=300)
        pos_accs.append(res["test_acc"])
        if res["test_acc"] > 0.6:
            lbl = tok_labels[pos] if pos < len(tok_labels) else "?"
            print(f"    Pos {pos:2d} ('{lbl}'): test_acc={res['test_acc']:.3f}")

    positional_results[li] = {"accs": pos_accs, "tok_labels": tok_labels[:seq_len]}


# === PLOTS ===
print("\n--- Generating Plots ---")
sns.set_theme(style="whitegrid", font_scale=1.1)

# 1. Layer-wise probe accuracy (classification)
fig, ax = plt.subplots(figsize=(14, 6))
x_labels = ["embed"] + [f"L{i}\n({layer_types[i][:3]})" for i in range(n_layers)]
test_accs = [results["embed"]["test_acc"]] + [results[f"layer_{i}"]["test_acc"] for i in range(n_layers)]
train_accs = [results["embed"]["train_acc"]] + [results[f"layer_{i}"]["train_acc"] for i in range(n_layers)]
colors = ["gray"] + ["#e74c3c" if is_attention_layer(layer_types[i]) else "#3498db" for i in range(n_layers)]

ax.bar(range(len(test_accs)), test_accs, color=colors, alpha=0.8, label="Test Acc")
ax.plot(range(len(train_accs)), train_accs, "k--o", markersize=4, alpha=0.5, label="Train Acc")
ax.set_xticks(range(len(x_labels)))
ax.set_xticklabels(x_labels, fontsize=8)
ax.set_ylabel("Accuracy")
ax.set_title("Linear Probe: Carry Detection (Binary) — Test Accuracy by Layer")
ax.axhline(y=0.5, color="gray", linestyle=":", alpha=0.5, label="Chance")
ax.legend()
ax.set_ylim(0.3, 1.05)
from matplotlib.patches import Patch
ax.legend(handles=[
    Patch(facecolor="#e74c3c", label="Attention layer"),
    Patch(facecolor="#3498db", label="Conv layer"),
    Patch(facecolor="gray", label="Embedding"),
    plt.Line2D([0],[0], color="k", linestyle="--", marker="o", label="Train"),
    plt.Line2D([0],[0], color="gray", linestyle=":", label="Chance (0.5)"),
], fontsize=8)
path = RESULTS_DIR / "probe_carry_detection.png"
fig.savefig(path, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {path}")

# 2. AUC by layer
fig, ax = plt.subplots(figsize=(14, 5))
test_aucs = [results["embed"]["test_auc"]] + [results[f"layer_{i}"]["test_auc"] for i in range(n_layers)]
ax.bar(range(len(test_aucs)), test_aucs, color=colors, alpha=0.8)
ax.set_xticks(range(len(x_labels)))
ax.set_xticklabels(x_labels, fontsize=8)
ax.set_ylabel("AUC-ROC")
ax.set_title("Linear Probe: Carry Detection — AUC by Layer")
ax.axhline(y=0.5, color="gray", linestyle=":", alpha=0.5)
ax.set_ylim(0.3, 1.05)
path = RESULTS_DIR / "probe_carry_auc.png"
fig.savefig(path, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {path}")

# 3. Regression R^2 by layer
fig, ax = plt.subplots(figsize=(14, 5))
r2_vals = [reg_results[f"layer_{i}"]["r2"] for i in range(n_layers)]
bar_colors = ["#e74c3c" if is_attention_layer(layer_types[i]) else "#3498db" for i in range(n_layers)]
ax.bar(range(n_layers), r2_vals, color=bar_colors, alpha=0.8)
ax.set_xticks(range(n_layers))
ax.set_xticklabels([f"L{i}\n({layer_types[i][:3]})" for i in range(n_layers)], fontsize=8)
ax.set_ylabel("R² (num carries)")
ax.set_title("Regression Probe: Predicting Number of Carries — R² by Layer")
ax.axhline(y=0, color="gray", linestyle=":", alpha=0.5)
path = RESULTS_DIR / "probe_carry_regression.png"
fig.savefig(path, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {path}")

# 4. Positional probe heatmap
fig, axes = plt.subplots(1, len(key_layers), figsize=(4 * len(key_layers), 6), sharey=True)
for idx, li in enumerate(key_layers):
    accs = positional_results[li]["accs"]
    labels = positional_results[li]["tok_labels"]
    # truncate labels
    short_labels = [l[:8] for l in labels]
    axes[idx].barh(range(len(accs)), accs, color="#3498db" if not is_attention_layer(layer_types[li]) else "#e74c3c")
    axes[idx].set_yticks(range(len(short_labels)))
    axes[idx].set_yticklabels(short_labels, fontsize=7)
    axes[idx].set_xlim(0.3, 1.0)
    axes[idx].axvline(x=0.5, color="gray", linestyle=":", alpha=0.5)
    axes[idx].set_title(f"L{li} ({layer_types[li][:4]})", fontsize=10)
    axes[idx].invert_yaxis()

axes[0].set_ylabel("Token Position")
fig.suptitle("Positional Probe: Carry Detection Accuracy per Token", fontsize=12, fontweight="bold")
plt.tight_layout()
path = RESULTS_DIR / "probe_positional.png"
fig.savefig(path, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {path}")

# --- Save results ---
all_results = {
    "classification": results,
    "regression": reg_results,
    "positional": {str(k): {"accs": v["accs"], "tok_labels": v["tok_labels"]}
                   for k, v in positional_results.items()},
}
with open(RESULTS_DIR / "probing_results.json", "w") as f:
    json.dump(all_results, f, indent=2, default=str)

# --- Summary ---
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print("\nCarry detection probe (binary classification):")
best_layer = max(range(n_layers), key=lambda i: results[f"layer_{i}"]["test_acc"])
print(f"  Best layer: L{best_layer} ({layer_types[best_layer]}) — test_acc={results[f'layer_{best_layer}']['test_acc']:.3f}")
print(f"  Embedding baseline: test_acc={results['embed']['test_acc']:.3f}")

print("\nCarry count regression probe:")
best_reg = max(range(n_layers), key=lambda i: reg_results[f"layer_{i}"]["r2"])
print(f"  Best layer: L{best_reg} ({layer_types[best_reg]}) — R²={reg_results[f'layer_{best_reg}']['r2']:.3f}")

print("\nInterpretation:")
attn_avg = np.mean([results[f"layer_{i}"]["test_acc"] for i in range(n_layers) if is_attention_layer(layer_types[i])])
conv_avg = np.mean([results[f"layer_{i}"]["test_acc"] for i in range(n_layers) if not is_attention_layer(layer_types[i])])
print(f"  Avg probe acc (attention layers): {attn_avg:.3f}")
print(f"  Avg probe acc (conv layers):      {conv_avg:.3f}")

print("\n[DONE] Experiment 07 complete.")
