"""Experiment 03: Layer-level activation patching (causal mediation analysis)"""
import sys
sys.path.insert(0, "/root/tbanktt")

import json
import numpy as np
from tqdm import tqdm

from src.model_utils import (
    load_model_and_tokenizer, get_layer_types, is_attention_layer, tokenize_prompt, get_logits,
)
from src.data_utils import generate_counterfactual_pairs
from src.patching import (
    collect_activations, collect_input_output_activations,
    patch_layer_delta_and_get_logits, patch_layer_and_get_logits,
)
from src.viz import (
    plot_layer_bar, plot_layer_effects_heatmap, plot_position_layer_heatmap,
    create_summary_table, RESULTS_DIR,
)

print("=" * 60)
print("EXPERIMENT 03: Activation Patching (Causal Mediation)")
print("=" * 60)

model, tokenizer = load_model_and_tokenizer()
layer_types = get_layer_types(model)
n_layers = len(layer_types)
print(f"Model has {n_layers} layers: {layer_types}")

pairs = generate_counterfactual_pairs(n_pairs=60, num_digits=3, seed=123)
noising_pairs = [p for p in pairs if p.scenario == "noising"][:30]
denoising_pairs = [p for p in pairs if p.scenario == "denoising"][:30]
print(f"Counterfactual pairs: {len(noising_pairs)} noising, {len(denoising_pairs)} denoising")


def run_patching_experiment(pair_list, scenario_name: str):
    """Use delta-based patching: replace each layer's OWN contribution with the corrupt version."""
    all_effects = []
    n_valid = 0

    for pair in tqdm(pair_list, desc=f"Patching ({scenario_name})"):
        clean_ids = tokenize_prompt(tokenizer, pair.clean.prompt, device=model.device)
        corrupt_ids = tokenize_prompt(tokenizer, pair.corrupt.prompt, device=model.device)

        if clean_ids.shape[1] != corrupt_ids.shape[1]:
            continue

        target_pos = clean_ids.shape[1] - 1
        answer_str = str(pair.clean.result)
        first_digit_token = tokenizer.encode(f" {answer_str[0]}", add_special_tokens=False)
        if not first_digit_token:
            first_digit_token = tokenizer.encode(answer_str[0], add_special_tokens=False)
        if not first_digit_token:
            continue
        target_token_id = first_digit_token[0]

        clean_logits = get_logits(model, clean_ids)
        corrupt_io = collect_input_output_activations(model, corrupt_ids)

        layer_effects = []
        for li in range(n_layers):
            key = f"layer_{li}"
            if key not in corrupt_io or "input" not in corrupt_io[key]:
                layer_effects.append(0.0)
                continue
            # corrupt delta = corrupt layer contribution
            corrupt_delta = corrupt_io[key]["output"] - corrupt_io[key]["input"]

            patched_logits = patch_layer_delta_and_get_logits(
                model, clean_ids, li, corrupt_delta
            )
            clean_val = clean_logits[0, target_pos, target_token_id].float().item()
            patched_val = patched_logits[0, target_pos, target_token_id].float().item()
            layer_effects.append(clean_val - patched_val)

        all_effects.append(layer_effects)
        n_valid += 1

    return np.array(all_effects) if all_effects else np.zeros((1, n_layers))


# --- Noising experiment ---
print("\n--- Noising Experiment ---")
print("Clean=no-carry, Corrupt=carry. Patching corrupt activations into clean run.")
noising_effects = run_patching_experiment(noising_pairs, "noising")
mean_noising = noising_effects.mean(axis=0)

print("\nMean indirect effect per layer (noising):")
for i, (eff, lt) in enumerate(zip(mean_noising, layer_types)):
    marker = " ***" if abs(eff) > np.std(mean_noising) else ""
    print(f"  Layer {i:2d} ({lt:10s}): {eff:+.4f}{marker}")

plot_layer_bar(mean_noising.tolist(), layer_types,
               title="Noising: Layer-wise Indirect Effect", filename="noising_layer_effects")
plot_layer_effects_heatmap(mean_noising, layer_types,
                           title="Noising: Layer Indirect Effect Heatmap",
                           filename="noising_heatmap")

# --- Denoising experiment ---
print("\n--- Denoising Experiment ---")
print("Clean=carry, Corrupt=no-carry. Patching no-carry activations into carry run.")
denoising_effects = run_patching_experiment(denoising_pairs, "denoising")
mean_denoising = denoising_effects.mean(axis=0)

print("\nMean indirect effect per layer (denoising):")
for i, (eff, lt) in enumerate(zip(mean_denoising, layer_types)):
    marker = " ***" if abs(eff) > np.std(mean_denoising) else ""
    print(f"  Layer {i:2d} ({lt:10s}): {eff:+.4f}{marker}")

plot_layer_bar(mean_denoising.tolist(), layer_types,
               title="Denoising: Layer-wise Indirect Effect", filename="denoising_layer_effects")
plot_layer_effects_heatmap(mean_denoising, layer_types,
                           title="Denoising: Layer Indirect Effect Heatmap",
                           filename="denoising_heatmap")

# --- Combined comparison ---
combined = np.stack([mean_noising, mean_denoising])
plot_layer_effects_heatmap(combined, layer_types,
                           title="Noising vs Denoising: Layer Effects",
                           filename="combined_effects_heatmap")

# --- Position-level patching for top layers ---
print("\n--- Position-Level Patching (top 3 layers by effect) ---")
top_layers_noising = np.argsort(np.abs(mean_noising))[::-1][:3]
print(f"Top noising layers: {top_layers_noising}")

sample_pair = noising_pairs[0]
clean_ids = tokenize_prompt(tokenizer, sample_pair.clean.prompt, device=model.device)
corrupt_ids = tokenize_prompt(tokenizer, sample_pair.corrupt.prompt, device=model.device)
seq_len = clean_ids.shape[1]

answer_str = str(sample_pair.clean.result)
first_digit_token = tokenizer.encode(f" {answer_str[0]}", add_special_tokens=False)
if not first_digit_token:
    first_digit_token = tokenizer.encode(answer_str[0], add_special_tokens=False)
target_token_id = first_digit_token[0] if first_digit_token else 0
target_pos = seq_len - 1

clean_logits = get_logits(model, clean_ids)
corrupt_acts = collect_activations(model, corrupt_ids)

token_labels = [tokenizer.decode([tid]) for tid in clean_ids[0].tolist()]
pos_layer_effects = np.zeros((seq_len, n_layers))

for li in range(n_layers):
    key = f"layer_{li}"
    if key not in corrupt_acts:
        continue
    for pos in range(min(seq_len, corrupt_acts[key].shape[1])):
        patched_logits = patch_layer_and_get_logits(
            model, clean_ids, li, corrupt_acts[key], position_indices=[pos]
        )
        clean_val = clean_logits[0, target_pos, target_token_id].float().item()
        patched_val = patched_logits[0, target_pos, target_token_id].float().item()
        pos_layer_effects[pos, li] = clean_val - patched_val

plot_position_layer_heatmap(
    pos_layer_effects, layer_types, token_labels,
    title="Position x Layer Indirect Effect (sample)",
    filename="position_layer_heatmap",
)

# --- Summary ---
summary = {
    "Layer": [f"L{i}" for i in range(n_layers)],
    "Type": layer_types,
    "Noising IE": [f"{v:+.4f}" for v in mean_noising],
    "Denoising IE": [f"{v:+.4f}" for v in mean_denoising],
    "Avg |IE|": [f"{(abs(n)+abs(d))/2:.4f}" for n, d in zip(mean_noising, mean_denoising)],
}
create_summary_table(summary, "patching_summary")

# Save raw data
results = {
    "noising_mean": mean_noising.tolist(),
    "denoising_mean": mean_denoising.tolist(),
    "layer_types": layer_types,
    "n_noising_pairs": len(noising_pairs),
    "n_denoising_pairs": len(denoising_pairs),
}
with open(RESULTS_DIR / "patching_results.json", "w") as f:
    json.dump(results, f, indent=2)

print("\n[DONE] Experiment 03 complete.")
