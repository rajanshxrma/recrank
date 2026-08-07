"""CTR ranking model.

A deep MLP over every embedded categorical feature plus every numeric feature, trained
directly on the binary click label -- the actual task the Criteo benchmark measures (not
the retrieval task the two towers are trained for). This is a standalone model, not built
on top of the two-tower embeddings, so it can serve as an honest ranking-only baseline for
the retrieval-vs-no-retrieval ablation in evaluate.py.
"""

from __future__ import annotations

import torch
from torch import nn

from recrank.data import HASH_BUCKETS, N_CAT_FEATURES, N_INT_FEATURES


class CTRRanker(nn.Module):
    def __init__(self, embed_dim: int = 16, hidden: int = 256):
        super().__init__()
        self.embed_dim = embed_dim
        self.embeddings = nn.ModuleList([nn.Embedding(HASH_BUCKETS, embed_dim) for _ in range(N_CAT_FEATURES)])
        in_dim = N_CAT_FEATURES * embed_dim + N_INT_FEATURES
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, cat: torch.Tensor, num: torch.Tensor) -> torch.Tensor:
        # cat: (batch, 26) int64 bucket ids, num: (batch, 13) float32
        embedded = [emb(cat[:, i]) for i, emb in enumerate(self.embeddings)]
        x = torch.cat(embedded + [num], dim=1)
        logit = self.mlp(x).squeeze(-1)
        return logit  # raw logit; apply sigmoid outside for probability, or BCEWithLogitsLoss for training
