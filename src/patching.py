import torch
from src.model_utils import get_model_layers, get_logits, ActivationCache


def collect_activations(model, input_ids: torch.Tensor) -> dict[str, torch.Tensor]:
    cache = ActivationCache()
    cache.register_hooks(model)
    with torch.no_grad():
        model(input_ids)
    cache.remove_hooks()
    return dict(cache.activations)


def collect_input_output_activations(model, input_ids: torch.Tensor) -> dict[str, dict[str, torch.Tensor]]:
    """Collect both input and output of each layer to compute delta (layer contribution)."""
    layers = get_model_layers(model)
    result: dict[str, dict[str, torch.Tensor]] = {}
    hooks = []

    for i in range(len(layers)):
        key = f"layer_{i}"
        result[key] = {}

        def make_hook(k):
            def hook_fn(module, inp, output):
                inp_tensor = inp[0] if isinstance(inp, tuple) else inp
                out_tensor = output[0] if isinstance(output, tuple) else output
                result[k]["input"] = inp_tensor.detach().clone()
                result[k]["output"] = out_tensor.detach().clone()
            return hook_fn

        h = layers[i].register_forward_hook(make_hook(key))
        hooks.append(h)

    with torch.no_grad():
        model(input_ids)

    for h in hooks:
        h.remove()
    return result


def patch_layer_delta_and_get_logits(
    model,
    input_ids: torch.Tensor,
    layer_idx: int,
    corrupt_delta: torch.Tensor,
    position_indices: list[int] | None = None,
) -> torch.Tensor:
    """Patch only the layer's own contribution (delta = output - input).
    clean_output = clean_input + corrupt_delta (instead of clean_delta)."""
    layers = get_model_layers(model)

    def patch_hook(module, inp, output):
        inp_tensor = inp[0] if isinstance(inp, tuple) else inp
        out_tensor = output[0] if isinstance(output, tuple) else output

        # Replace the layer's contribution with the corrupt contribution
        modified = inp_tensor.clone()
        min_len = min(modified.shape[1], corrupt_delta.shape[1])
        if position_indices is not None:
            for pos in position_indices:
                if pos < min_len:
                    modified[0, pos] = inp_tensor[0, pos] + corrupt_delta[0, pos]
        else:
            modified[0, :min_len] = inp_tensor[0, :min_len] + corrupt_delta[0, :min_len]

        if isinstance(output, tuple):
            return (modified,) + output[1:]
        return modified

    hook = layers[layer_idx].register_forward_hook(patch_hook)
    with torch.no_grad():
        outputs = model(input_ids)
    hook.remove()
    return outputs.logits


def patch_layer_and_get_logits(
    model,
    input_ids: torch.Tensor,
    layer_idx: int,
    patched_activation: torch.Tensor,
    position_indices: list[int] | None = None,
) -> torch.Tensor:
    """Patch the full layer output (for position-level patching)."""
    layers = get_model_layers(model)

    def patch_hook(module, input, output):
        if isinstance(output, tuple):
            modified = output[0].clone()
            if position_indices is not None:
                for pos in position_indices:
                    if pos < modified.shape[1] and pos < patched_activation.shape[1]:
                        modified[0, pos] = patched_activation[0, pos]
            else:
                min_len = min(modified.shape[1], patched_activation.shape[1])
                modified[0, :min_len] = patched_activation[0, :min_len]
            return (modified,) + output[1:]
        else:
            modified = output.clone()
            if position_indices is not None:
                for pos in position_indices:
                    if pos < modified.shape[1] and pos < patched_activation.shape[1]:
                        modified[0, pos] = patched_activation[0, pos]
            else:
                min_len = min(modified.shape[1], patched_activation.shape[1])
                modified[0, :min_len] = patched_activation[0, :min_len]
            return modified

    hook = layers[layer_idx].register_forward_hook(patch_hook)
    with torch.no_grad():
        outputs = model(input_ids)
    hook.remove()
    return outputs.logits


def compute_indirect_effect(
    model,
    tokenizer,
    clean_ids: torch.Tensor,
    corrupt_ids: torch.Tensor,
    target_token_id: int,
    target_position: int,
    layer_idx: int,
    position_indices: list[int] | None = None,
) -> float:
    clean_logits = get_logits(model, clean_ids)
    corrupt_acts = collect_activations(model, corrupt_ids)
    layer_key = f"layer_{layer_idx}"
    if layer_key not in corrupt_acts:
        return 0.0
    patched_logits = patch_layer_and_get_logits(
        model, clean_ids, layer_idx, corrupt_acts[layer_key], position_indices
    )
    clean_logit = clean_logits[0, target_position, target_token_id].item()
    patched_logit = patched_logits[0, target_position, target_token_id].item()
    return clean_logit - patched_logit


def compute_layer_effects_matrix(
    model,
    tokenizer,
    clean_ids: torch.Tensor,
    corrupt_ids: torch.Tensor,
    target_token_id: int,
    target_position: int,
    n_layers: int,
) -> list[float]:
    clean_logits = get_logits(model, clean_ids)
    clean_baseline = clean_logits[0, target_position, target_token_id].item()

    corrupt_acts = collect_activations(model, corrupt_ids)
    effects = []
    for layer_idx in range(n_layers):
        layer_key = f"layer_{layer_idx}"
        if layer_key not in corrupt_acts:
            effects.append(0.0)
            continue
        patched_logits = patch_layer_and_get_logits(
            model, clean_ids, layer_idx, corrupt_acts[layer_key]
        )
        patched_val = patched_logits[0, target_position, target_token_id].item()
        effects.append(clean_baseline - patched_val)
    return effects


def ablate_layers_and_eval(
    model,
    input_ids: torch.Tensor,
    layer_indices: list[int],
    method: str = "zero",
    mean_activations: dict[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    layers = get_model_layers(model)
    hooks = []

    for idx in layer_indices:
        def make_hook(li):
            def hook_fn(module, input, output):
                if isinstance(output, tuple):
                    if method == "zero":
                        zeroed = torch.zeros_like(output[0])
                    else:
                        key = f"layer_{li}"
                        zeroed = mean_activations[key] if mean_activations and key in mean_activations else torch.zeros_like(output[0])
                    return (zeroed,) + output[1:]
                else:
                    if method == "zero":
                        return torch.zeros_like(output)
                    key = f"layer_{li}"
                    return mean_activations[key] if mean_activations and key in mean_activations else torch.zeros_like(output)
            return hook_fn
        h = layers[idx].register_forward_hook(make_hook(idx))
        hooks.append(h)

    with torch.no_grad():
        outputs = model(input_ids)

    for h in hooks:
        h.remove()
    return outputs.logits


def patch_attention_head(
    model,
    input_ids: torch.Tensor,
    layer_idx: int,
    head_idx: int,
    patched_activation: torch.Tensor,
    n_heads: int,
    head_dim: int,
) -> torch.Tensor:
    layers = get_model_layers(model)
    layer = layers[layer_idx]

    attn_module = None
    for name, mod in layer.named_modules():
        if "self_attn" in name and hasattr(mod, "o_proj"):
            attn_module = mod
            break

    if attn_module is None:
        return get_logits(model, input_ids)

    def hook_fn(module, input, output):
        if isinstance(output, tuple):
            out = output[0]
        else:
            out = output
        bsz, seq_len, _ = out.shape
        reshaped = out.view(bsz, seq_len, n_heads, head_dim)
        patch_reshaped = patched_activation.view(
            patched_activation.shape[0],
            patched_activation.shape[1],
            n_heads, head_dim,
        )
        min_len = min(seq_len, patch_reshaped.shape[1])
        reshaped[0, :min_len, head_idx] = patch_reshaped[0, :min_len, head_idx]
        modified = reshaped.view(bsz, seq_len, -1)
        if isinstance(output, tuple):
            return (modified,) + output[1:]
        return modified

    hook = attn_module.register_forward_hook(hook_fn)
    with torch.no_grad():
        outputs = model(input_ids)
    hook.remove()
    return outputs.logits
