"""
rqvae.py, Residual-Quantized VAE with EMA codebook updates.

"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Dict

import config


# ---------------------------------------------------------------------------
# MLP helper
# ---------------------------------------------------------------------------

def _make_mlp(dims: List[int]) -> nn.Sequential:
    layers = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2:
            layers.append(nn.ReLU())
            layers.append(nn.LayerNorm(dims[i + 1]))
    return nn.Sequential(*layers)


# ---------------------------------------------------------------------------
# EMA Vector Quantizer
# ---------------------------------------------------------------------------

class VectorQuantizer(nn.Module):
    """
    Single-level VQ with:
      - EMA codebook updates 
      - Dead code reset 
      - Straight-through gradient for the encoder
    """

    def __init__(self, num_codes: int, code_dim: int,
                 decay: float = 0.99, eps: float = 1e-5,
                 dead_threshold: float = 1.0):
        super().__init__()
        self.num_codes      = num_codes
        self.code_dim       = code_dim
        self.decay          = decay
        self.eps            = eps
        self.dead_threshold = dead_threshold

        # Codebook is a buffer — updated by EMA, NOT by gradient descent
        embed = torch.randn(num_codes, code_dim)
        nn.init.uniform_(embed, -1 / num_codes, 1 / num_codes)
        self.register_buffer("codebook",    embed)
        self.register_buffer("cluster_size", torch.ones(num_codes))
        self.register_buffer("embed_avg",   embed.clone())

    # ---- nearest-code lookup -------------------------------------------
    def _distances(self, z: torch.Tensor) -> torch.Tensor:
        """Squared L2 distance from z [B,D] to each codebook vector [K,D]."""
        return (
            z.pow(2).sum(1, keepdim=True)          # [B,1]
            - 2 * (z @ self.codebook.t())           # [B,K]
            + self.codebook.pow(2).sum(1)           # [K]
        )                                           # → [B,K]

    # ---- EMA update ----------------------------------------------------
    def _ema_update(self, z: torch.Tensor, indices: torch.Tensor) -> None:
        one_hot = F.one_hot(indices, self.num_codes).float()   # [B,K]

        # Decay cluster sizes and running mean
        self.cluster_size.mul_(self.decay).add_(
            one_hot.sum(0), alpha=1 - self.decay
        )
        self.embed_avg.mul_(self.decay).add_(
            one_hot.t() @ z, alpha=1 - self.decay
        )

        # Laplace smoothing → normalise → update codebook
        n = self.cluster_size.sum()
        smoothed = (
            (self.cluster_size + self.eps)
            / (n + self.num_codes * self.eps) * n
        )
        self.codebook.data.copy_(self.embed_avg / smoothed.unsqueeze(1))

        # Dead code reset: re-init from random encoder outputs
        dead = self.cluster_size < self.dead_threshold
        n_dead = int(dead.sum().item())
        if n_dead > 0 and len(z) >= n_dead:
            perm = torch.randperm(len(z), device=z.device)[:n_dead]
            self.codebook.data[dead] = z[perm].detach()
            self.embed_avg.data[dead] = z[perm].detach()
            self.cluster_size.data[dead] = self.dead_threshold

    # ---- forward -------------------------------------------------------
    def forward(self, z: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            z: [B, D]
        Returns:
            quantized_st : [B, D]  straight-through quantized
            indices      : [B]     selected code indices
            commit_loss  : scalar  ||z - sg(codebook[idx])||²
        """
        dists     = self._distances(z)
        indices   = dists.argmin(dim=1)            # [B]
        quantized = self.codebook[indices]         # [B, D]

        if self.training:
            self._ema_update(z.detach(), indices.detach())

        # Straight-through: gradient flows through z, not the lookup
        quantized_st = z + (quantized - z).detach()
        commit_loss  = F.mse_loss(z, quantized.detach())

        return quantized_st, indices, commit_loss

    @torch.no_grad()
    def get_indices(self, z: torch.Tensor) -> torch.Tensor:
        return self._distances(z).argmin(dim=1)


# ---------------------------------------------------------------------------
# Residual Quantizer
# ---------------------------------------------------------------------------

class ResidualQuantizer(nn.Module):
    """L levels of VectorQuantizer applied to successive residuals."""

    def __init__(self, num_levels: int, num_codes: int, code_dim: int):
        super().__init__()
        self.quantizers = nn.ModuleList([
            VectorQuantizer(num_codes, code_dim) for _ in range(num_levels)
        ])

    def forward(self, z: torch.Tensor
                ) -> Tuple[torch.Tensor, List[torch.Tensor], torch.Tensor]:
        """
        Returns:
            quantized_sum : [B, D]
            all_indices   : list[L] of [B] tensors
            total_commit  : scalar
        """
        quantized_sum = torch.zeros_like(z)
        all_indices   = []
        total_commit  = torch.tensor(0.0, device=z.device)

        for quantizer in self.quantizers:
            residual           = z - quantized_sum.detach()
            q_st, idx, cl      = quantizer(residual)
            quantized_sum      = quantized_sum + q_st
            all_indices.append(idx)
            total_commit       = total_commit + cl

        return quantized_sum, all_indices, total_commit

    @torch.no_grad()
    def get_indices(self, z: torch.Tensor) -> List[torch.Tensor]:
        all_indices   = []
        quantized_sum = torch.zeros_like(z)
        for quantizer in self.quantizers:
            residual = z - quantized_sum
            idx      = quantizer.get_indices(residual)
            quantized_sum = quantized_sum + quantizer.codebook[idx]
            all_indices.append(idx)
        return all_indices


# ---------------------------------------------------------------------------
# Full RQ-VAE
# ---------------------------------------------------------------------------

class RQVAE(nn.Module):
    def __init__(
        self,
        input_dim  : int   = config.EMBEDDING_DIM,
        hidden_dims        = config.RQVAE_HIDDEN_DIMS,
        latent_dim : int   = config.RQVAE_LATENT_DIM,
        num_levels : int   = config.RQVAE_NUM_LEVELS,
        num_codes  : int   = config.RQVAE_CODEBOOK_SIZE,
        commitment_cost: float = config.RQVAE_COMMITMENT_COST,
    ):
        super().__init__()
        self.commitment_cost = commitment_cost

        enc_dims = [input_dim] + list(hidden_dims) + [latent_dim]
        self.encoder = _make_mlp(enc_dims)

        self.rq = ResidualQuantizer(num_levels, num_codes, latent_dim)

        dec_dims = [latent_dim] + list(reversed(hidden_dims)) + [input_dim]
        self.decoder = _make_mlp(dec_dims)

    def forward(self, x: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        z                            = self.encoder(x)
        z_q, all_indices, commit     = self.rq(z)
        x_recon                      = self.decoder(z_q)
        recon_loss                   = F.mse_loss(x_recon, x)
        total_loss                   = recon_loss + self.commitment_cost * commit
        return total_loss, recon_loss, all_indices

    @torch.no_grad()
    def get_indices(self, x: torch.Tensor) -> List[torch.Tensor]:
        z = self.encoder(x)
        return self.rq.get_indices(z)


# ---------------------------------------------------------------------------
# Semantic ID extraction
# ---------------------------------------------------------------------------

def extract_semantic_ids(
    model: RQVAE, embeddings: torch.Tensor,
    device: torch.device, batch_size: int = 1024,
) -> Dict[int, Tuple[int, ...]]:
    model.eval()
    raw_ids = {}
    n = embeddings.shape[0]
    for start in range(0, n, batch_size):
        batch   = embeddings[start: start + batch_size].to(device)
        indices = model.get_indices(batch)   # list[L] of [B]
        for i, item_id in enumerate(range(start, start + len(batch))):
            raw_ids[item_id] = tuple(idx[i].item() for idx in indices)
    return raw_ids


def assign_suffix_tokens(
    raw_ids: Dict[int, Tuple[int, ...]]
) -> Tuple[Dict[int, Tuple[int, ...]], Dict[Tuple[int, ...], int]]:
    from collections import defaultdict
    tuple2items: Dict[Tuple, list] = defaultdict(list)
    for item_id, code_tuple in raw_ids.items():
        tuple2items[code_tuple].append(item_id)

    n_collisions  = sum(len(v) > 1 for v in tuple2items.values())
    max_collision = max(len(v) for v in tuple2items.values())
    print(f"  Collision groups : {n_collisions:,}  (max {max_collision} items share one tuple)")
    if max_collision >= config.RQVAE_MAX_SUFFIX:
        print(f"  ⚠ max collision ({max_collision}) >= MAX_SUFFIX ({config.RQVAE_MAX_SUFFIX})")

    semantic_ids: Dict[int, Tuple[int, ...]] = {}
    tok2item:     Dict[Tuple[int, ...], int] = {}
    for code_tuple, item_ids in tuple2items.items():
        for suffix_val, item_id in enumerate(item_ids):
            suffix_val = min(suffix_val, config.RQVAE_MAX_SUFFIX - 1)
            tok_tuple  = tuple(
                config.code_to_token(level, code_idx)
                for level, code_idx in enumerate(code_tuple)
            ) + (config.suffix_to_token(suffix_val),)
            semantic_ids[item_id] = tok_tuple
            tok2item[tok_tuple]   = item_id
    return semantic_ids, tok2item


def codebook_usage(model: RQVAE, embeddings: torch.Tensor,
                   device: torch.device) -> None:
    raw_ids = extract_semantic_ids(model, embeddings, device)
    k = config.RQVAE_CODEBOOK_SIZE
    for level in range(config.RQVAE_NUM_LEVELS):
        used = len({code[level] for code in raw_ids.values()})
        print(f"  Level {level}: {used}/{k} codes used ({100*used/k:.1f}%)")
