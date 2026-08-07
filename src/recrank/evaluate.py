"""Offline evaluation: ranker AUC, retrieval Recall@K, and the retrieval-vs-ranking-only
ablation.

Criteo's dataset has no explicit "candidate pool per impression" -- it's one row per
impression, not a query with N candidate ads. To evaluate retrieval quality at all, this
module builds a synthetic-but-realistic candidate pool per test impression: the true ad
paired with N-1 ads sampled from *other* impressions in the same test set, then measures
whether retrieval scores the true ad in the top-K. This is the standard way two-tower
retrieval gets evaluated offline when no real serving-time candidate log exists, and it's
stated here plainly as a constructed eval protocol, not a claim about real production
candidate pools.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from recrank.data import AD_CAT_COLS, AD_INT_COLS, CAT_COLS, CONTEXT_CAT_COLS, CONTEXT_INT_COLS, INT_COLS
from recrank.ranker import CTRRanker
from recrank.towers import TwoTowerModel


def ranker_auc(model: CTRRanker, test_df, device: str = "cpu", batch_size: int = 4096) -> float:
    model.eval()
    dev = torch.device(device)
    probs, labels = [], []
    with torch.no_grad():
        for start in range(0, len(test_df), batch_size):
            batch = test_df.iloc[start : start + batch_size]
            cat = torch.tensor(batch[CAT_COLS].to_numpy(dtype="int64"), device=dev)
            num = torch.tensor(batch[INT_COLS].to_numpy(dtype="float32"), device=dev)
            logit = model(cat, num)
            probs.append(torch.sigmoid(logit).cpu().numpy())
            labels.append(batch["label"].to_numpy())
    return float(roc_auc_score(np.concatenate(labels), np.concatenate(probs)))


@dataclass
class RetrievalReport:
    pool_size: int
    n_queries: int
    recall_at_k: dict[int, float] = field(default_factory=dict)


def retrieval_recall_at_k(
    model: TwoTowerModel,
    test_df,
    ks: tuple[int, ...] = (1, 10, 50),
    pool_size: int = 100,
    n_queries: int = 2000,
    seed: int = 0,
    device: str = "cpu",
) -> RetrievalReport:
    rng = np.random.default_rng(seed)
    pos = test_df[test_df["label"] == 1].reset_index(drop=True)
    if len(pos) < n_queries:
        n_queries = len(pos)
    query_idx = rng.choice(len(pos), size=n_queries, replace=False)

    dev = torch.device(device)
    model.eval()
    hits = {k: 0 for k in ks}

    with torch.no_grad():
        for qi in query_idx:
            true_row = pos.iloc[[qi]]
            neg_rows = test_df.sample(n=pool_size - 1, random_state=int(rng.integers(0, 2**31)))
            pool = pd_concat(true_row, neg_rows)

            context_cat = torch.tensor(true_row[CONTEXT_CAT_COLS].to_numpy(dtype="int64"), device=dev)
            context_num = torch.tensor(true_row[CONTEXT_INT_COLS].to_numpy(dtype="float32"), device=dev)
            ad_cat = torch.tensor(pool[AD_CAT_COLS].to_numpy(dtype="int64"), device=dev)
            ad_num = torch.tensor(pool[AD_INT_COLS].to_numpy(dtype="float32"), device=dev)

            c_emb, a_emb = model(context_cat, context_num, ad_cat, ad_num)
            scores = (c_emb @ a_emb.T).squeeze(0)  # (pool_size,)
            ranked = torch.argsort(scores, descending=True).cpu().numpy()
            true_rank = int(np.where(ranked == 0)[0][0])  # true ad is always row 0 of `pool`

            for k in ks:
                if true_rank < k:
                    hits[k] += 1

    report = RetrievalReport(pool_size=pool_size, n_queries=n_queries)
    report.recall_at_k = {k: hits[k] / n_queries for k in ks}
    return report


def pd_concat(a, b):
    import pandas as pd

    return pd.concat([a, b], ignore_index=True)


@dataclass
class AblationReport:
    pool_size: int
    n_queries: int
    retrieval_then_rank_precision_at_1: float
    ranking_only_precision_at_1: float
    retrieval_then_rank_latency_ms: float
    ranking_only_latency_ms: float


def retrieval_vs_ranking_only(
    tower_model: TwoTowerModel,
    ranker_model: CTRRanker,
    test_df,
    pool_size: int = 100,
    retrieval_k: int = 10,
    n_queries: int = 500,
    seed: int = 0,
    device: str = "cpu",
) -> AblationReport:
    """The real ablation: does a retrieval pre-filter help the ranker find the true ad at
    rank 1, and what does skipping retrieval (score every candidate with the ranker) cost
    in latency versus scoring only the retrieval-narrowed shortlist.
    """
    rng = np.random.default_rng(seed)
    pos = test_df[test_df["label"] == 1].reset_index(drop=True)
    if len(pos) < n_queries:
        n_queries = len(pos)
    query_idx = rng.choice(len(pos), size=n_queries, replace=False)

    dev = torch.device(device)
    tower_model.eval()
    ranker_model.eval()

    retrieval_hits = 0
    ranking_only_hits = 0
    retrieval_times, ranking_only_times = [], []

    with torch.no_grad():
        for qi in query_idx:
            true_row = pos.iloc[[qi]]
            neg_rows = test_df.sample(n=pool_size - 1, random_state=int(rng.integers(0, 2**31)))
            pool = pd_concat(true_row, neg_rows)

            context_cat = torch.tensor(true_row[CONTEXT_CAT_COLS].to_numpy(dtype="int64"), device=dev)
            context_num = torch.tensor(true_row[CONTEXT_INT_COLS].to_numpy(dtype="float32"), device=dev)
            ad_cat_full = torch.tensor(pool[AD_CAT_COLS].to_numpy(dtype="int64"), device=dev)
            ad_num_full = torch.tensor(pool[AD_INT_COLS].to_numpy(dtype="float32"), device=dev)
            cat_full = torch.tensor(pool[CAT_COLS].to_numpy(dtype="int64"), device=dev)
            num_full = torch.tensor(pool[INT_COLS].to_numpy(dtype="float32"), device=dev)

            # --- retrieval-then-rank ---
            t0 = time.perf_counter()
            c_emb, a_emb = tower_model(context_cat, context_num, ad_cat_full, ad_num_full)
            retrieval_scores = (c_emb @ a_emb.T).squeeze(0)
            shortlist = torch.argsort(retrieval_scores, descending=True)[:retrieval_k].cpu().numpy()
            shortlist_logit = ranker_model(cat_full[shortlist], num_full[shortlist])
            best_in_shortlist = shortlist[torch.argmax(shortlist_logit).item()]
            retrieval_times.append((time.perf_counter() - t0) * 1000)
            if best_in_shortlist == 0:
                retrieval_hits += 1

            # --- ranking-only: score every candidate in the pool directly ---
            t0 = time.perf_counter()
            all_logit = ranker_model(cat_full, num_full)
            best_overall = torch.argmax(all_logit).item()
            ranking_only_times.append((time.perf_counter() - t0) * 1000)
            if best_overall == 0:
                ranking_only_hits += 1

    return AblationReport(
        pool_size=pool_size,
        n_queries=n_queries,
        retrieval_then_rank_precision_at_1=retrieval_hits / n_queries,
        ranking_only_precision_at_1=ranking_only_hits / n_queries,
        retrieval_then_rank_latency_ms=float(np.mean(retrieval_times)),
        ranking_only_latency_ms=float(np.mean(ranking_only_times)),
    )
