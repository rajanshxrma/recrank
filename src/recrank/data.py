"""Criteo click-log loading and preprocessing.

The Criteo CTR benchmark (13 anonymized integer features, 26 anonymized categorical
features, binary click label) carries no user_id/item_id fields -- the features are
hashed/anonymized display-ad impression attributes, not an explicit user-item interaction
table. A real two-tower system needs two disjoint feature groups to build a context tower
and an ad tower from, so this module partitions the 39 features by column index into a
first-half "context" group and a second-half "ad" group. Because the features are
anonymized, there is no semantic basis for the split beyond "some features go in tower A,
the rest in tower B" -- that's stated plainly here and in the README rather than implying
the split carries meaning it doesn't.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

N_INT_FEATURES = 13
N_CAT_FEATURES = 26

INT_COLS = [f"integer_feature_{i}" for i in range(1, N_INT_FEATURES + 1)]
CAT_COLS = [f"categorical_feature_{i}" for i in range(1, N_CAT_FEATURES + 1)]

# First half of each feature family -> context tower, second half -> ad tower.
CONTEXT_INT_COLS = INT_COLS[:7]
CONTEXT_CAT_COLS = CAT_COLS[:13]
AD_INT_COLS = INT_COLS[7:]
AD_CAT_COLS = CAT_COLS[13:]

# Categorical cardinalities observed in a single 1.5M-row shard already reach 340k+ for
# the highest-cardinality column, and only grow with more data -- a literal per-value
# embedding table doesn't scale. Hash every categorical value into a fixed bucket count
# (the standard "hashing trick" for high-cardinality ad features), independent of how
# many distinct raw values actually exist.
HASH_BUCKETS = 50_000


@dataclass
class Batch:
    context_int: np.ndarray
    context_cat: np.ndarray
    ad_int: np.ndarray
    ad_cat: np.ndarray
    label: np.ndarray


def load_shard(path: str | Path) -> pd.DataFrame:
    return pd.read_parquet(path)


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Null-handling + numeric transform, done once before any train/val/test split.

    Integer features: Criteo's own documentation and the standard CTR-benchmark practice
    (DeepFM/DCN/xDeepFM data pipelines) is log1p on the non-negative count-like integer
    features, with missing values filled with 0 after the transform -- these features are
    approximately log-normal (impression/click counts), so log1p compresses the long tail
    instead of letting a handful of huge counts dominate the loss.
    """
    out = df.copy()
    for c in INT_COLS:
        out[c] = out[c].astype("float32")
        out[c] = out[c].clip(lower=0)  # a small number of negative values exist in raw Criteo data
        out[c] = np.log1p(out[c])
        out[c] = out[c].fillna(0.0)
    for c in CAT_COLS:
        out[c] = out[c].fillna("__missing__").astype(str)
        # stable hash -> fixed bucket, not Python's salted hash() (varies per process)
        out[c] = out[c].apply(lambda v: (hash_stable(v) % HASH_BUCKETS))
    return out


def hash_stable(s: str) -> int:
    import hashlib

    return int(hashlib.md5(s.encode("utf-8")).hexdigest(), 16)


def split_frame(df: pd.DataFrame, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """80/10/10 train/val/test, shuffled once with a fixed seed for reproducibility."""
    shuffled = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    n = len(shuffled)
    n_train = int(n * 0.8)
    n_val = int(n * 0.1)
    train = shuffled.iloc[:n_train]
    val = shuffled.iloc[n_train : n_train + n_val]
    test = shuffled.iloc[n_train + n_val :]
    return train, val, test


def to_batch(df: pd.DataFrame) -> Batch:
    return Batch(
        context_int=df[CONTEXT_INT_COLS].to_numpy(dtype="float32"),
        context_cat=df[CONTEXT_CAT_COLS].to_numpy(dtype="int64"),
        ad_int=df[AD_INT_COLS].to_numpy(dtype="float32"),
        ad_cat=df[AD_CAT_COLS].to_numpy(dtype="int64"),
        label=df["label"].to_numpy(dtype="float32"),
    )
