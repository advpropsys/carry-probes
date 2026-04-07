"""Experiment 04: Attention head-level analysis"""
import sys
sys.path.insert(0, "/root/tbanktt")

import json
import numpy as np
import torch
from tqdm import tqdm

from src.model_utils import (
    load_model_and_tokenizer, get_layer_types, tokenize_prompt,
    get_logits, get_model_layers,
)
from src.data_utils import generate_counterfactual_pairs
from src.patching import collect_activations
from src.viz import (
    plot_head_importance, plot_attention_patterns,
    create_summary_table, RESULTS_DIR,
)

print("=" * 60)
print("EXPERIMENT 04: Attention Head-Level Analysis")
print("=" * 60)

model, tokenizer = load_model_and_tokenizer()
layer_types = get_layer_types(model)
config = model.config

from src.model_utils import is_attention_layer
attn_layers = [i for i, t in enumerate(layer_types) if is_attention_layer(t)]
print(f"Attention layers: {attn_layers}")
n_heads = config.num_attention_heads
n_kv_heads = config.num_key_value_heads
hidden_size = config.hidden_size
head_dim = hidden_size // n_heads
print(f"Heads: {n_heads}, KV heads: {n_kv_heads}, head_dim: {head_dim}")

pairs = generate_counterfactual_pairs(n_pairs=30, num_digits=3, seed=456)
noising_pairs = [p for p in pairs if p.scenario == "noising"][:15]

# --- Collect attention weights ---
print("\n--- Collecting Attention Patterns ---")

def get_attention_weights(model, input_ids):
    layers = get_model_layers(model)
    attn_weights = {}

    def make_hook(layer_idx):
        def hook_fn(module, input, output):
            if isinstance(output, tuple) and len(output) > 1 and output[1] is not None:
                attn_weights[layer_idx] = output[1].detach().cpu().float()
        return hook_fn

    hooks = []
    for li in attn_layers:
        layer = layers[li]
        for name, mod in layer.named_modules():
            if "self_attn" in name and not any(c in name for c in ["q_proj", "k_proj", "v_proj", "o_proj"]):
                h = mod.register_forward_hook(make_hook(li))
                hooks.append(h)
                break

    with torch.no_grad():
        model(input_ids, output_attentions=True)

    for h in hooks:
        h.remove()
    return attn_weights


# --- Head-level patching ---
print("\n--- Head-Level Indirect Effect ---")

head_effects = {}
layers_obj = get_model_layers(model)

for pair in tqdm(noising_pairs[:10], desc="Head patching"):
    clean_ids = tokenize_prompt(tokenizer, pair.clean.prompt, device=model.device)
    corrupt_ids = tokenize_prompt(tokenizer, pair.corrupt.prompt, device=model.device)

    target_pos = clean_ids.shape[1] - 1
    answer_str = str(pair.clean.result)
    first_digit_token = tokenizer.encode(f" {answer_str[0]}", add_special_tokens=False)
    if not first_digit_token:
        first_digit_token = tokenizer.encode(answer_str[0], add_special_tokens=False)
    if not first_digit_token:
        continue
    target_token_id = first_digit_token[0]

    clean_logits = get_logits(model, clean_ids)
    clean_baseline = clean_logits[0, target_pos, target_token_id].float().item()

    # collect per-layer attn output from corrupt run
    corrupt_layer_acts = {}
    for li in attn_layers:
        acts_list = []
        def capture_hook(module, input, output, _li=li):
            if isinstance(output, tuple):
                corrupt_layer_acts[_li] = output[0].detach().clone()
            else:
                corrupt_layer_acts[_li] = output.detach().clone()

        layer = layers_obj[li]
        attn_mod = None
        for name, mod in layer.named_modules():
            if "self_attn" in name and (hasattr(mod, "o_proj") or hasattr(mod, "out_proj")):
                attn_mod = mod
                break
        if attn_mod is None:
            continue
        h = attn_mod.register_forward_hook(capture_hook)
        with torch.no_grad():
            model(corrupt_ids)
        h.remove()

    # patch each head
    for li in attn_layers:
        if li not in corrupt_layer_acts:
            continue
        corrupt_attn_out = corrupt_layer_acts[li]

        for hi in range(n_heads):
            key = f"L{li}_H{hi}"

            def make_head_patch_hook(layer_idx, head_idx, corrupt_out):
                def hook_fn(module, input, output):
                    if isinstance(output, tuple):
                        out = output[0].clone()
                    else:
                        out = output.clone()
                    bsz, seq_len, _ = out.shape
                    reshaped = out.view(bsz, seq_len, n_heads, head_dim)
                    corrupt_reshaped = corrupt_out.view(
                        corrupt_out.shape[0], corrupt_out.shape[1], n_heads, head_dim
                    )
                    min_len = min(seq_len, corrupt_reshaped.shape[1])
                    reshaped[0, :min_len, head_idx] = corrupt_reshaped[0, :min_len, head_idx]
                    modified = reshaped.view(bsz, seq_len, -1)
                    if isinstance(output, tuple):
                        return (modified,) + output[1:]
                    return modified
                return hook_fn

            layer = layers_obj[li]
            attn_mod = None
            for name, mod in layer.named_modules():
                if "self_attn" in name and (hasattr(mod, "o_proj") or hasattr(mod, "out_proj")):
                    attn_mod = mod
                    break
            if attn_mod is None:
                continue

            hook = attn_mod.register_forward_hook(
                make_head_patch_hook(li, hi, corrupt_attn_out)
            )
            with torch.no_grad():
                patched_out = model(clean_ids)
            hook.remove()

            patched_val = patched_out.logits[0, target_pos, target_token_id].float().item()
            effect = clean_baseline - patched_val

            if key not in head_effects:
                head_effects[key] = []
            head_effects[key].append(effect)

# Average effects
mean_head_effects = {k: np.mean(v) for k, v in head_effects.items()}
print("\nTop 15 heads by |indirect effect|:")
sorted_heads = sorted(mean_head_effects.items(), key=lambda x: abs(x[1]), reverse=True)
for name, eff in sorted_heads[:15]:
    print(f"  {name}: {eff:+.4f}")

plot_head_importance(mean_head_effects, title="Head-Level Indirect Effect (Noising)")

# --- Attention pattern visualization ---
print("\n--- Attention Pattern Visualization ---")
sample_pair = noising_pairs[0]
clean_ids = tokenize_prompt(tokenizer, sample_pair.clean.prompt, device=model.device)
carry_ids = tokenize_prompt(tokenizer, sample_pair.corrupt.prompt, device=model.device)

token_labels_clean = [tokenizer.decode([tid]) for tid in clean_ids[0].tolist()]

# try to get attention from model forward
try:
    model.config._attn_implementation = "eager"
    with torch.no_grad():
        out_clean = model(clean_ids, output_attentions=True)
        out_carry = model(carry_ids, output_attentions=True)
    model.config._attn_implementation = "sdpa"

    if out_clean.attentions:
        for li_offset, li in enumerate(attn_layers[:3]):
            attn_idx = li_offset
            if attn_idx < len(out_clean.attentions) and out_clean.attentions[attn_idx] is not None:
                attn_w = out_clean.attentions[attn_idx][0].float().cpu().numpy()
                for hi in range(min(4, attn_w.shape[0])):
                    plot_attention_patterns(
                        attn_w[hi], token_labels_clean, hi, li,
                        filename=f"attn_clean_L{li}_H{hi}"
                    )
        print("  Saved attention pattern plots.")
    else:
        print("  Model did not return attention weights.")
except Exception as e:
    print(f"  Could not extract attention patterns: {e}")

# --- Save results ---
results = {
    "head_effects": {k: float(v) for k, v in mean_head_effects.items()},
    "top_heads": [(name, float(eff)) for name, eff in sorted_heads[:20]],
    "attn_layers": attn_layers,
    "n_heads": n_heads,
}
with open(RESULTS_DIR / "head_analysis_results.json", "w") as f:
    json.dump(results, f, indent=2)

# Summary table
if sorted_heads:
    table_data = {
        "Head": [x[0] for x in sorted_heads[:20]],
        "Indirect Effect": [f"{x[1]:+.4f}" for x in sorted_heads[:20]],
        "|Effect|": [f"{abs(x[1]):.4f}" for x in sorted_heads[:20]],
    }
    create_summary_table(table_data, "head_importance_table")
else:
    print("  No head effects found.")

print("\n[DONE] Experiment 04 complete.")
