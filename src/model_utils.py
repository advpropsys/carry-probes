import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "LiquidAI/LFM2.5-350M"


def load_model_and_tokenizer(device: str = "cuda:0"):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map=device,
        trust_remote_code=True,
    )
    model.eval()
    return model, tokenizer


def get_layer_types(model) -> list[str]:
    config = model.config
    if hasattr(config, "layer_types") and config.layer_types:
        return config.layer_types
    if hasattr(config, "full_attn_idxs") and config.full_attn_idxs:
        n = config.num_hidden_layers
        types = ["conv"] * n
        for idx in config.full_attn_idxs:
            types[idx] = "full_attention"
        return types
    return ["unknown"] * config.num_hidden_layers


def is_attention_layer(layer_type: str) -> bool:
    return "attention" in layer_type.lower()


def get_model_layers(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    raise AttributeError("Cannot find model layers")


def format_addition_prompt(a: int, b: int) -> str:
    return f"{a} + {b} ="


def tokenize_prompt(tokenizer, prompt: str, device: str = "cuda:0") -> torch.Tensor:
    messages = [{"role": "user", "content": prompt}]
    result = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
        tokenize=True,
    )
    if isinstance(result, torch.Tensor):
        return result.to(device)
    if hasattr(result, "input_ids"):
        ids = result.input_ids
        if isinstance(ids, torch.Tensor):
            return ids.to(device)
        return torch.tensor([ids] if isinstance(ids[0], int) else ids, dtype=torch.long, device=device)
    return torch.tensor([result], dtype=torch.long, device=device)


def generate_answer(model, tokenizer, prompt: str, max_new_tokens: int = 20):
    input_ids = tokenize_prompt(tokenizer, prompt, device=model.device)
    with torch.no_grad():
        output = model.generate(
            input_ids,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            temperature=1.0,
        )
    generated = output[0][input_ids.shape[1]:]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def get_logits(model, input_ids):
    with torch.no_grad():
        outputs = model(input_ids)
    return outputs.logits


class ActivationCache:
    def __init__(self):
        self.activations: dict[str, torch.Tensor] = {}
        self.hooks: list[torch.utils.hooks.RemovableHook] = []

    def save_activation(self, name: str):
        def hook_fn(module, input, output):
            if isinstance(output, tuple):
                self.activations[name] = output[0].detach().clone()
            else:
                self.activations[name] = output.detach().clone()
        return hook_fn

    def register_hooks(self, model, layer_indices: list[int] | None = None):
        layers = get_model_layers(model)
        indices = layer_indices if layer_indices is not None else range(len(layers))
        for i in indices:
            h = layers[i].register_forward_hook(self.save_activation(f"layer_{i}"))
            self.hooks.append(h)

    def remove_hooks(self):
        for h in self.hooks:
            h.remove()
        self.hooks.clear()

    def clear(self):
        self.activations.clear()
