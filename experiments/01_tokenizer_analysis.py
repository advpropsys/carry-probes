"""Experiment 01: Tokenizer & Model Architecture Analysis"""
import sys
sys.path.insert(0, "/root/tbanktt")

import json
import torch
from src.model_utils import load_model_and_tokenizer, get_layer_types
from src.viz import create_summary_table, RESULTS_DIR

print("=" * 60)
print("EXPERIMENT 01: Tokenizer & Model Architecture Analysis")
print("=" * 60)

model, tokenizer = load_model_and_tokenizer()

# --- Model Architecture ---
config = model.config
layer_types = get_layer_types(model)
from src.model_utils import is_attention_layer
n_attn = sum(1 for t in layer_types if is_attention_layer(t))
n_conv = sum(1 for t in layer_types if not is_attention_layer(t))

arch_info = {
    "Property": [
        "Model", "Parameters", "Hidden Size", "Num Layers",
        "Conv Blocks", "Attention Blocks", "Vocab Size",
        "Num Attn Heads", "Num KV Heads", "Context Length",
        "Layer Types",
    ],
    "Value": [
        "LFM2.5-350M", f"{sum(p.numel() for p in model.parameters()):,}",
        str(config.hidden_size), str(config.num_hidden_layers),
        str(n_conv), str(n_attn), str(config.vocab_size),
        str(config.num_attention_heads), str(config.num_key_value_heads),
        str(getattr(config, "max_position_embeddings", "N/A")),
        str(layer_types),
    ],
}
create_summary_table(arch_info, "model_architecture")
print("\nModel Architecture:")
for k, v in zip(arch_info["Property"], arch_info["Value"]):
    print(f"  {k}: {v}")

# --- Layer type details ---
print(f"\nLayer types ({len(layer_types)} layers):")
for i, lt in enumerate(layer_types):
    print(f"  Layer {i:2d}: {lt}")

# --- Tokenizer Analysis ---
print("\n" + "=" * 60)
print("TOKENIZER ANALYSIS")
print("=" * 60)

test_numbers = [0, 1, 5, 9, 10, 42, 99, 100, 123, 256, 512, 999, 1000, 1234, 9999, 12345, 99999]
tokenizer_data = {"Number": [], "Tokens": [], "Token IDs": [], "Num Tokens": []}

for n in test_numbers:
    s = str(n)
    ids = tokenizer.encode(s, add_special_tokens=False)
    tokens = [tokenizer.decode([tid]) for tid in ids]
    tokenizer_data["Number"].append(s)
    tokenizer_data["Tokens"].append(" | ".join(tokens))
    tokenizer_data["Token IDs"].append(str(ids))
    tokenizer_data["Num Tokens"].append(len(ids))

create_summary_table(tokenizer_data, "tokenizer_numbers")

print("\nNumber tokenization:")
for i in range(len(test_numbers)):
    print(f"  {tokenizer_data['Number'][i]:>6s} -> {tokenizer_data['Tokens'][i]:20s} (IDs: {tokenizer_data['Token IDs'][i]})")

# --- Addition prompt tokenization ---
print("\n" + "=" * 60)
print("ADDITION PROMPT TOKENIZATION")
print("=" * 60)

test_prompts = [
    "12 + 34 =",
    "99 + 1 =",
    "123 + 456 =",
    "999 + 1 =",
    "1234 + 5678 =",
]

prompt_data = {"Prompt": [], "Tokens": [], "Num Tokens": []}
for p in test_prompts:
    ids = tokenizer.encode(p, add_special_tokens=False)
    tokens = [tokenizer.decode([tid]) for tid in ids]
    prompt_data["Prompt"].append(p)
    prompt_data["Tokens"].append(" | ".join(tokens))
    prompt_data["Num Tokens"].append(len(ids))
    print(f"  '{p}' -> [{' | '.join(tokens)}] ({len(ids)} tokens)")

create_summary_table(prompt_data, "tokenizer_prompts")

# --- Full chat template analysis ---
print("\n" + "=" * 60)
print("CHAT TEMPLATE TOKEN STRUCTURE")
print("=" * 60)

from src.model_utils import tokenize_prompt
sample_ids = tokenize_prompt(tokenizer, "123 + 456 =", device=model.device)
ids_list = sample_ids[0].cpu().tolist()
all_tokens = [tokenizer.decode([tid]) for tid in ids_list]
print(f"Full prompt tokens ({len(all_tokens)}):")
for i, tok in enumerate(all_tokens):
    print(f"  [{i:3d}] '{tok}'")

# --- Model layer structure ---
print("\n" + "=" * 60)
print("MODEL LAYER MODULES")
print("=" * 60)

layers = model.model.layers
for i, layer in enumerate(layers):
    lt = layer_types[i] if i < len(layer_types) else "?"
    modules = [name for name, _ in layer.named_children()]
    print(f"  Layer {i:2d} ({lt:10s}): {modules}")

# --- Save config ---
config_dict = {
    "model_id": "LiquidAI/LFM2.5-350M",
    "hidden_size": config.hidden_size,
    "num_layers": config.num_hidden_layers,
    "num_attn_heads": config.num_attention_heads,
    "num_kv_heads": config.num_key_value_heads,
    "vocab_size": config.vocab_size,
    "layer_types": layer_types,
    "n_conv_blocks": n_conv,
    "n_attn_blocks": n_attn,
}
with open(RESULTS_DIR / "model_config.json", "w") as f:
    json.dump(config_dict, f, indent=2)

print("\n[DONE] Experiment 01 complete. Results saved to results/")
