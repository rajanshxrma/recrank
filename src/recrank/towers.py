"""Two-tower retrieval model.

A context tower and an ad tower each embed their categorical hash-buckets, concatenate
with their (log1p-transformed) numeric features, and pass through a small MLP to a shared
embedding dimension. Retrieval score is the dot product of the two tower outputs -- the
standard two-tower architecture (Google's "Sampling-Bias-Corrected Neural Modeling" line of
work, and the shape used across most production retrieval systems).
"""

from __future__ import annotations

import torch
from torch import nn

from recrank.data import HASH_BUCKETS


class Tower(nn.Module):
    def __init__(self, n_cat: int, n_int: int, embed_dim: int = 16, hidden: int = 128, out_dim: int = 64):
        super().__init__()
        self.embed_dim = embed_dim
        self.embeddings = nn.ModuleList([nn.Embedding(HASH_BUCKETS, embed_dim) for _ in range(n_cat)])
        in_dim = n_cat * embed_dim + n_int
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, cat: torch.Tensor, num: torch.Tensor) -> torch.Tensor:
        # cat: (batch, n_cat) int64 bucket ids, num: (batch, n_int) float32
        embedded = [emb(cat[:, i]) for i, emb in enumerate(self.embeddings)]
        x = torch.cat(embedded + [num], dim=1)
        out = self.mlp(x)
        return nn.functional.normalize(out, dim=1)  # unit-norm, so dot product == cosine similarity


class TwoTowerModel(nn.Module):
    def __init__(self, n_context_cat: int, n_context_int: int, n_ad_cat: int, n_ad_int: int, out_dim: int = 64):
        super().__init__()
        self.context_tower = Tower(n_context_cat, n_context_int, out_dim=out_dim)
        self.ad_tower = Tower(n_ad_cat, n_ad_int, out_dim=out_dim)

    def forward(
        self,
        context_cat: torch.Tensor,
        context_num: torch.Tensor,
        ad_cat: torch.Tensor,
        ad_num: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.context_tower(context_cat, context_num), self.ad_tower(ad_cat, ad_num)

    def retrieval_logits(
        self,
        context_cat: torch.Tensor,
        context_num: torch.Tensor,
        ad_cat: torch.Tensor,
        ad_num: torch.Tensor,
    ) -> torch.Tensor:
        """In-batch scores: row i, col j = similarity of context_i with ad_j.

        The diagonal is the true (context, ad) pair from the same impression; every
        off-diagonal entry in the same batch serves as an in-batch negative. This is the
        standard in-batch sampled-softmax retrieval training objective.
        """
        c_emb, a_emb = self.forward(context_cat, context_num, ad_cat, ad_num)
        return c_emb @ a_emb.T
