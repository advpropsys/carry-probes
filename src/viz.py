import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from pathlib import Path

RESULTS_DIR = Path("/root/tbanktt/results")
RESULTS_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid", font_scale=1.1)
COLORS = sns.color_palette("husl", 8)


def save_fig(fig, name: str):
    path = RESULTS_DIR / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")
    return path


def plot_accuracy_by_category(results: dict[str, dict[str, float]], title: str = "Addition Accuracy by Category"):
    categories = list(next(iter(results.values())).keys())
    digit_groups = list(results.keys())

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(categories))
    width = 0.8 / len(digit_groups)

    for i, dg in enumerate(digit_groups):
        vals = [results[dg].get(c, 0) for c in categories]
        ax.bar(x + i * width, vals, width, label=dg, color=COLORS[i % len(COLORS)])

    ax.set_xlabel("Category")
    ax.set_ylabel("Accuracy")
    ax.set_title(title)
    ax.set_xticks(x + width * (len(digit_groups) - 1) / 2)
    ax.set_xticklabels(categories, rotation=15)
    ax.legend()
    ax.set_ylim(0, 1.05)
    return save_fig(fig, "accuracy_by_category")


def plot_layer_effects_heatmap(
    effects: np.ndarray,
    layer_types: list[str],
    title: str = "Indirect Effect by Layer",
    filename: str = "layer_effects_heatmap",
):
    fig, ax = plt.subplots(figsize=(14, 6))
    labels = [f"L{i} ({t[:3]})" for i, t in enumerate(layer_types)]

    if effects.ndim == 1:
        effects = effects.reshape(1, -1)

    sns.heatmap(
        effects, ax=ax, cmap="RdBu_r", center=0,
        xticklabels=labels, annot=True, fmt=".2f",
        cbar_kws={"label": "Indirect Effect (logit diff)"},
    )
    ax.set_title(title)
    ax.set_xlabel("Layer")
    return save_fig(fig, filename)


def plot_layer_bar(
    effects: list[float],
    layer_types: list[str],
    title: str = "Layer-wise Indirect Effect",
    filename: str = "layer_effects_bar",
):
    fig, ax = plt.subplots(figsize=(12, 5))
    colors = ["#e74c3c" if "attention" in t.lower() else "#3498db" for t in layer_types]
    labels = [f"L{i}\n({t[:3]})" for i, t in enumerate(layer_types)]

    ax.bar(range(len(effects)), effects, color=colors)
    ax.set_xticks(range(len(effects)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Indirect Effect")
    ax.set_title(title)
    ax.axhline(y=0, color="black", linewidth=0.5)

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#e74c3c", label="Attention"),
        Patch(facecolor="#3498db", label="Conv"),
    ]
    ax.legend(handles=legend_elements)
    return save_fig(fig, filename)


def plot_position_layer_heatmap(
    effects: np.ndarray,
    layer_types: list[str],
    token_labels: list[str],
    title: str = "Position x Layer Indirect Effect",
    filename: str = "position_layer_heatmap",
):
    fig, ax = plt.subplots(figsize=(16, 8))
    layer_labels = [f"L{i}({t[:1]})" for i, t in enumerate(layer_types)]

    sns.heatmap(
        effects, ax=ax, cmap="RdBu_r", center=0,
        xticklabels=layer_labels, yticklabels=token_labels,
        cbar_kws={"label": "Indirect Effect"},
    )
    ax.set_title(title)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Token Position")
    return save_fig(fig, filename)


def plot_ablation_curves(
    results: dict[str, list[float]],
    x_labels: list[str],
    title: str = "Ablation Study",
    filename: str = "ablation_curves",
):
    fig, ax = plt.subplots(figsize=(10, 6))
    for i, (name, vals) in enumerate(results.items()):
        ax.plot(range(len(vals)), vals, marker="o", label=name, color=COLORS[i % len(COLORS)])

    ax.set_xticks(range(len(x_labels)))
    ax.set_xticklabels(x_labels, rotation=45, fontsize=8)
    ax.set_xlabel("Ablated Components")
    ax.set_ylabel("Accuracy")
    ax.set_title(title)
    ax.legend()
    return save_fig(fig, filename)


def plot_head_importance(
    importance: dict[str, float],
    title: str = "Attention Head Importance",
    filename: str = "head_importance",
):
    fig, ax = plt.subplots(figsize=(12, 5))
    sorted_items = sorted(importance.items(), key=lambda x: abs(x[1]), reverse=True)
    names = [x[0] for x in sorted_items[:20]]
    vals = [x[1] for x in sorted_items[:20]]
    colors = ["#e74c3c" if v > 0 else "#3498db" for v in vals]

    ax.barh(range(len(names)), vals, color=colors)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.set_xlabel("Indirect Effect")
    ax.set_title(title)
    ax.invert_yaxis()
    return save_fig(fig, filename)


def plot_attention_patterns(
    attn_weights: np.ndarray,
    token_labels: list[str],
    head_idx: int,
    layer_idx: int,
    filename: str | None = None,
):
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        attn_weights, ax=ax, cmap="Blues",
        xticklabels=token_labels, yticklabels=token_labels,
        cbar_kws={"label": "Attention Weight"},
    )
    ax.set_title(f"Attention Pattern — Layer {layer_idx}, Head {head_idx}")
    fname = filename or f"attn_pattern_L{layer_idx}_H{head_idx}"
    return save_fig(fig, fname)


def create_summary_table(data: dict, filename: str = "summary_table"):
    df = pd.DataFrame(data)
    path = RESULTS_DIR / f"{filename}.csv"
    df.to_csv(path, index=False)
    print(f"Saved: {path}")

    fig, ax = plt.subplots(figsize=(max(12, len(df.columns) * 2), max(4, len(df) * 0.5 + 2)))
    ax.axis("off")
    table = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.2, 1.5)
    return save_fig(fig, filename)
