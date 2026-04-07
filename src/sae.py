"""Simple Sparse Autoencoder for feature-level interpretability."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path


class TopKActivation(nn.Module):
    """Keep only the top-k activations per input, zero the rest.
    Guarantees a fixed sparsity level (k/hidden_dim) without tuning L1."""
    def __init__(self, k: int):
        super().__init__()
        self.k = k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        topk_vals, topk_idx = x.topk(self.k, dim=-1)
        out = torch.zeros_like(x)
        out.scatter_(-1, topk_idx, F.relu(topk_vals))
        return out


class SparseAutoencoder(nn.Module):
    """SAE with ReLU (default) or TopK activation.
    ReLU: sparsity via L1 penalty — standard for mech-interp SAEs.
    TopK: fixed sparsity level — no L1 tuning needed (Anthropic-style)."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        l1_coeff: float = 1e-3,
        activation: str = "topk",
        topk: int | None = None,
    ):
        super().__init__()
        self.encoder = nn.Linear(input_dim, hidden_dim)
        self.decoder = nn.Linear(hidden_dim, input_dim)
        self.l1_coeff = l1_coeff
        self.activation_name = activation
        # tie decoder weights
        self.decoder.weight = nn.Parameter(self.encoder.weight.t().clone())

        if activation == "topk":
            k = topk if topk is not None else max(1, hidden_dim // 20)
            self.act = TopKActivation(k)
        else:
            self.act = nn.ReLU()

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.encoder(x))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        x_hat = self.decode(z)
        return x_hat, z

    def loss(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        x_hat, z = self.forward(x)
        mse = F.mse_loss(x_hat, x)
        l1 = z.abs().mean()
        # TopK already enforces sparsity, so L1 is just for logging
        if self.activation_name == "topk":
            total = mse
        else:
            total = mse + self.l1_coeff * l1
        sparsity = (z > 0).float().mean().item()
        return total, {
            "mse": mse.item(),
            "l1": l1.item(),
            "total": total.item(),
            "sparsity": sparsity,
        }


def train_sae(
    sae: SparseAutoencoder,
    activations: torch.Tensor,
    n_epochs: int = 200,
    batch_size: int = 256,
    lr: float = 1e-3,
    device: str = "cuda:0",
    verbose: bool = True,
) -> list[dict[str, float]]:
    sae = sae.to(device).float()
    acts = activations.float().to(device)
    # flatten to (n_samples, hidden_dim) — merge batch & seq dims
    if acts.ndim == 3:
        acts = acts.reshape(-1, acts.shape[-1])

    optimizer = torch.optim.Adam(sae.parameters(), lr=lr)
    history = []

    n_samples = acts.shape[0]
    for epoch in range(n_epochs):
        perm = torch.randperm(n_samples, device=device)
        epoch_loss = 0.0
        n_batches = 0
        for i in range(0, n_samples, batch_size):
            batch = acts[perm[i:i + batch_size]]
            loss, metrics = sae.loss(batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            # normalize decoder columns
            with torch.no_grad():
                norms = sae.decoder.weight.norm(dim=0, keepdim=True).clamp(min=1e-8)
                sae.decoder.weight.div_(norms)
            epoch_loss += metrics["total"]
            n_batches += 1

        avg_loss = epoch_loss / max(n_batches, 1)
        _, final_metrics = sae.loss(acts[:min(1024, n_samples)])
        history.append(final_metrics)

        if verbose and (epoch % 50 == 0 or epoch == n_epochs - 1):
            print(f"  SAE Epoch {epoch:3d}: loss={final_metrics['total']:.4f} "
                  f"mse={final_metrics['mse']:.4f} l1={final_metrics['l1']:.4f} "
                  f"sparsity={final_metrics['sparsity']:.3f}")

    return history


def collect_sae_activations(
    model,
    tokenizer,
    prompts: list[str],
    layer_idx: int,
    device: str = "cuda:0",
) -> torch.Tensor:
    from src.model_utils import get_model_layers, tokenize_prompt

    layers = get_model_layers(model)
    all_acts = []

    def hook_fn(module, input, output):
        if isinstance(output, tuple):
            all_acts.append(output[0].detach().cpu().float())
        else:
            all_acts.append(output.detach().cpu().float())

    hook = layers[layer_idx].register_forward_hook(hook_fn)
    for prompt in prompts:
        input_ids = tokenize_prompt(tokenizer, prompt, device=device)
        with torch.no_grad():
            model(input_ids)
    hook.remove()
    return torch.cat(all_acts, dim=0)


def get_top_sae_features(
    sae: SparseAutoencoder,
    activations: torch.Tensor,
    top_k: int = 20,
    device: str = "cuda:0",
) -> dict[str, torch.Tensor]:
    sae = sae.to(device).float()
    acts = activations.float().to(device)
    if acts.ndim == 3:
        acts = acts.reshape(-1, acts.shape[-1])

    with torch.no_grad():
        z = sae.encode(acts)

    mean_activation = z.mean(dim=0)
    max_activation = z.max(dim=0).values
    frequency = (z > 0).float().mean(dim=0)

    _, top_by_mean = mean_activation.topk(top_k)
    _, top_by_max = max_activation.topk(top_k)
    _, top_by_freq = frequency.topk(top_k)

    return {
        "mean_activation": mean_activation.cpu(),
        "max_activation": max_activation.cpu(),
        "frequency": frequency.cpu(),
        "top_by_mean": top_by_mean.cpu(),
        "top_by_max": top_by_max.cpu(),
        "top_by_freq": top_by_freq.cpu(),
        "all_features": z.cpu(),
    }


def compare_sae_features(
    sae: SparseAutoencoder,
    carry_acts: torch.Tensor,
    no_carry_acts: torch.Tensor,
    device: str = "cuda:0",
) -> dict[str, torch.Tensor]:
    sae = sae.to(device).float()

    def encode_flat(acts):
        a = acts.float().to(device)
        if a.ndim == 3:
            a = a.reshape(-1, a.shape[-1])
        with torch.no_grad():
            return sae.encode(a)

    z_carry = encode_flat(carry_acts)
    z_no_carry = encode_flat(no_carry_acts)

    mean_carry = z_carry.mean(dim=0)
    mean_no_carry = z_no_carry.mean(dim=0)
    diff = mean_carry - mean_no_carry

    freq_carry = (z_carry > 0).float().mean(dim=0)
    freq_no_carry = (z_no_carry > 0).float().mean(dim=0)
    freq_diff = freq_carry - freq_no_carry

    return {
        "mean_carry": mean_carry.cpu(),
        "mean_no_carry": mean_no_carry.cpu(),
        "mean_diff": diff.cpu(),
        "freq_carry": freq_carry.cpu(),
        "freq_no_carry": freq_no_carry.cpu(),
        "freq_diff": freq_diff.cpu(),
    }


def save_sae(sae: SparseAutoencoder, path: str | Path):
    torch.save(sae.state_dict(), path)


def load_sae(
    input_dim: int,
    hidden_dim: int,
    path: str | Path,
    l1_coeff: float = 1e-3,
    activation: str = "topk",
    topk: int | None = None,
) -> SparseAutoencoder:
    sae = SparseAutoencoder(input_dim, hidden_dim, l1_coeff, activation=activation, topk=topk)
    sae.load_state_dict(torch.load(path, weights_only=True))
    return sae
