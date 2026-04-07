"""Experiment 05: Ablation study — necessity & sufficiency of identified components"""
import sys
sys.path.insert(0, "/root/tbanktt")

import json
import re
import numpy as np
import torch
from collections import defaultdict
from tqdm import tqdm

from src.model_utils import (
    load_model_and_tokenizer, get_layer_types, tokenize_prompt,
    get_logits, get_model_layers,
)
from src.data_utils import generate_eval_dataset
from src.patching import ablate_layers_and_eval, collect_activations
from src.viz import plot_ablation_curves, create_summary_table, RESULTS_DIR

print("=" * 60)
print("EXPERIMENT 05: Ablation Study")
print("=" * 60)

model, tokenizer = load_model_and_tokenizer()
layer_types = get_layer_types(model)
n_layers = len(layer_types)

from src.model_utils import is_attention_layer
attn_layers = [i for i, t in enumerate(layer_types) if is_attention_layer(t)]
conv_layers = [i for i, t in enumerate(layer_types) if not is_attention_layer(t)]
print(f"Attention layers: {attn_layers}")
print(f"Conv layers: {conv_layers}")

# Load patching results to find important layers
patching_path = RESULTS_DIR / "patching_results.json"
if patching_path.exists():
    with open(patching_path) as f:
        patching_data = json.load(f)
    noising_effects = np.array(patching_data["noising_mean"])
    important_layers = np.argsort(np.abs(noising_effects))[::-1][:5].tolist()
    print(f"Most important layers (by noising IE): {important_layers}")
else:
    important_layers = attn_layers[:3]
    print(f"No patching results found, using attention layers: {important_layers}")

dataset = generate_eval_dataset(n_per_category=15, digit_range=(2, 3), seed=99)
carry_examples = [ex for ex in dataset if ex.num_carries > 0][:30]
no_carry_examples = [ex for ex in dataset if ex.num_carries == 0][:30]
print(f"Carry examples: {len(carry_examples)}, No-carry: {len(no_carry_examples)}")


def extract_number(text: str) -> int | None:
    text = text.strip()
    if "=" in text:
        text = text.split("=")[-1].strip()
    match = re.match(r"(-?\d[\d,]*)", text)
    if match:
        return int(match.group(1).replace(",", ""))
    return None


def eval_accuracy_gen(model, examples, ablated_layers=None, method="zero"):
    """Evaluate accuracy using full generation (handles prompt repetition)."""
    from src.model_utils import generate_answer
    correct = 0
    total = len(examples)
    hooks = []

    if ablated_layers:
        layers_obj = get_model_layers(model)
        for idx in ablated_layers:
            def make_hook(li):
                def hook_fn(module, input, output):
                    if isinstance(output, tuple):
                        return (torch.zeros_like(output[0]),) + output[1:]
                    return torch.zeros_like(output)
                return hook_fn
            h = layers_obj[idx].register_forward_hook(make_hook(idx))
            hooks.append(h)

    for ex in examples:
        answer_text = generate_answer(model, tokenizer, ex.prompt, max_new_tokens=15)
        predicted = extract_number(answer_text)
        if predicted == ex.result:
            correct += 1

    for h in hooks:
        h.remove()
    return correct / total if total > 0 else 0


# --- Baseline ---
print("\n--- Baseline (no ablation) ---")
carry_baseline = eval_accuracy_gen(model, carry_examples)
no_carry_baseline = eval_accuracy_gen(model, no_carry_examples)
print(f"  Carry accuracy: {carry_baseline:.1%}")
print(f"  No-carry accuracy: {no_carry_baseline:.1%}")

# --- Necessity: Ablate important layers one by one ---
print("\n--- Necessity Test: Ablating Individual Layers ---")
necessity_results = {
    "carry_acc": [carry_baseline],
    "no_carry_acc": [no_carry_baseline],
}
ablation_labels = ["baseline"]

for li in important_layers:
    lt = layer_types[li]
    print(f"\n  Ablating layer {li} ({lt})...")
    carry_acc = eval_accuracy_gen(model, carry_examples, ablated_layers=[li])
    no_carry_acc = eval_accuracy_gen(model, no_carry_examples, ablated_layers=[li])
    print(f"    Carry: {carry_acc:.1%} (delta: {carry_acc - carry_baseline:+.1%})")
    print(f"    No-carry: {no_carry_acc:.1%} (delta: {no_carry_acc - no_carry_baseline:+.1%})")
    necessity_results["carry_acc"].append(carry_acc)
    necessity_results["no_carry_acc"].append(no_carry_acc)
    ablation_labels.append(f"L{li}({lt[:3]})")

# --- Ablate all attention vs all conv ---
print("\n--- Ablating All Attention Layers ---")
carry_no_attn = eval_accuracy_gen(model, carry_examples, ablated_layers=attn_layers)
no_carry_no_attn = eval_accuracy_gen(model, no_carry_examples, ablated_layers=attn_layers)
print(f"  Carry: {carry_no_attn:.1%}, No-carry: {no_carry_no_attn:.1%}")
necessity_results["carry_acc"].append(carry_no_attn)
necessity_results["no_carry_acc"].append(no_carry_no_attn)
ablation_labels.append("all_attn")

print("\n--- Ablating All Conv Layers ---")
carry_no_conv = eval_accuracy_gen(model, carry_examples, ablated_layers=conv_layers)
no_carry_no_conv = eval_accuracy_gen(model, no_carry_examples, ablated_layers=conv_layers)
print(f"  Carry: {carry_no_conv:.1%}, No-carry: {no_carry_no_conv:.1%}")
necessity_results["carry_acc"].append(carry_no_conv)
necessity_results["no_carry_acc"].append(no_carry_no_conv)
ablation_labels.append("all_conv")

plot_ablation_curves(necessity_results, ablation_labels,
                     title="Ablation Study: Layer Necessity", filename="necessity_ablation")

# --- Cumulative ablation of top layers ---
print("\n--- Cumulative Ablation (top layers by importance) ---")
cumulative_carry = [carry_baseline]
cumulative_no_carry = [no_carry_baseline]
cumulative_labels = ["none"]
ablated_so_far = []

for li in important_layers:
    ablated_so_far.append(li)
    carry_acc = eval_accuracy_gen(model, carry_examples, ablated_layers=list(ablated_so_far))
    no_carry_acc = eval_accuracy_gen(model, no_carry_examples, ablated_layers=list(ablated_so_far))
    cumulative_carry.append(carry_acc)
    cumulative_no_carry.append(no_carry_acc)
    label = "+".join(f"L{l}" for l in ablated_so_far)
    cumulative_labels.append(label)
    print(f"  Ablated {label}: carry={carry_acc:.1%}, no-carry={no_carry_acc:.1%}")

plot_ablation_curves(
    {"carry_acc": cumulative_carry, "no_carry_acc": cumulative_no_carry},
    cumulative_labels,
    title="Cumulative Ablation (Most Important First)",
    filename="cumulative_ablation",
)

# --- Sufficiency: Keep only important layers, ablate rest ---
print("\n--- Sufficiency Test: Keep Only Important Layers ---")
all_layers = list(range(n_layers))
non_important = [l for l in all_layers if l not in important_layers]
print(f"  Keeping layers: {important_layers}, ablating: {non_important}")

carry_sufficient = eval_accuracy_gen(model, carry_examples, ablated_layers=non_important)
no_carry_sufficient = eval_accuracy_gen(model, no_carry_examples, ablated_layers=non_important)
print(f"  Carry accuracy (circuit only): {carry_sufficient:.1%}")
print(f"  No-carry accuracy (circuit only): {no_carry_sufficient:.1%}")

# --- Selective ablation: only attn in important, only conv ---
print("\n--- Selective: Ablate Only Important Attn Layers ---")
important_attn = [l for l in important_layers if layer_types[l] == "attention"]
if important_attn:
    carry_no_imp_attn = eval_accuracy_gen(model, carry_examples, ablated_layers=important_attn)
    no_carry_no_imp_attn = eval_accuracy_gen(model, no_carry_examples, ablated_layers=important_attn)
    print(f"  Carry: {carry_no_imp_attn:.1%}, No-carry: {no_carry_no_imp_attn:.1%}")
else:
    carry_no_imp_attn = carry_baseline
    no_carry_no_imp_attn = no_carry_baseline
    print("  No important attention layers found.")

# --- Summary table ---
summary = {
    "Condition": [
        "Baseline", "Ablate all attn", "Ablate all conv",
        "Ablate important attn", "Keep only important (sufficiency)",
    ],
    "Carry Acc": [
        f"{carry_baseline:.1%}", f"{carry_no_attn:.1%}", f"{carry_no_conv:.1%}",
        f"{carry_no_imp_attn:.1%}", f"{carry_sufficient:.1%}",
    ],
    "No-Carry Acc": [
        f"{no_carry_baseline:.1%}", f"{no_carry_no_attn:.1%}", f"{no_carry_no_conv:.1%}",
        f"{no_carry_no_imp_attn:.1%}", f"{no_carry_sufficient:.1%}",
    ],
    "Carry Delta": [
        "—", f"{carry_no_attn - carry_baseline:+.1%}", f"{carry_no_conv - carry_baseline:+.1%}",
        f"{carry_no_imp_attn - carry_baseline:+.1%}", f"{carry_sufficient - carry_baseline:+.1%}",
    ],
}
create_summary_table(summary, "ablation_summary")

# Save results
results = {
    "baseline": {"carry": carry_baseline, "no_carry": no_carry_baseline},
    "ablate_all_attn": {"carry": carry_no_attn, "no_carry": no_carry_no_attn},
    "ablate_all_conv": {"carry": carry_no_conv, "no_carry": no_carry_no_conv},
    "ablate_important_attn": {"carry": carry_no_imp_attn, "no_carry": no_carry_no_imp_attn},
    "sufficiency": {"carry": carry_sufficient, "no_carry": no_carry_sufficient},
    "important_layers": important_layers,
    "necessity_results": necessity_results,
    "ablation_labels": ablation_labels,
    "cumulative_carry": cumulative_carry,
    "cumulative_no_carry": cumulative_no_carry,
    "cumulative_labels": cumulative_labels,
}
with open(RESULTS_DIR / "ablation_results.json", "w") as f:
    json.dump(results, f, indent=2)

print("\n[DONE] Experiment 05 complete.")
