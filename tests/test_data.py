import numpy as np

from recrank.data import (
    AD_CAT_COLS,
    AD_INT_COLS,
    CAT_COLS,
    CONTEXT_CAT_COLS,
    CONTEXT_INT_COLS,
    HASH_BUCKETS,
    INT_COLS,
    hash_stable,
    preprocess,
    split_frame,
    to_batch,
)


def test_context_ad_split_is_disjoint_and_covers_all_features():
    assert set(CONTEXT_INT_COLS).isdisjoint(AD_INT_COLS)
    assert set(CONTEXT_CAT_COLS).isdisjoint(AD_CAT_COLS)
    assert set(CONTEXT_INT_COLS) | set(AD_INT_COLS) == set(INT_COLS)
    assert set(CONTEXT_CAT_COLS) | set(AD_CAT_COLS) == set(CAT_COLS)


def test_hash_stable_is_deterministic_and_bounded():
    a = hash_stable("some_value")
    b = hash_stable("some_value")
    assert a == b
    assert hash_stable("other_value") != a
    assert 0 <= a % HASH_BUCKETS < HASH_BUCKETS


def test_preprocess_handles_nulls_and_bounds_categoricals(raw_df):
    raw_df.loc[0, INT_COLS[0]] = np.nan
    raw_df.loc[0, CAT_COLS[0]] = None
    raw_df.loc[1, INT_COLS[0]] = -5  # raw Criteo data has some negative ints

    out = preprocess(raw_df)

    assert not out[INT_COLS].isna().any().any()
    assert (out[INT_COLS] >= 0).all().all()  # log1p output, always non-negative
    for c in CAT_COLS:
        assert out[c].between(0, HASH_BUCKETS - 1).all()


def test_split_frame_is_disjoint_and_covers_all_rows(raw_df):
    train, val, test = split_frame(raw_df, seed=0)
    assert len(train) + len(val) + len(test) == len(raw_df)
    assert len(set(train.index) & set(val.index) & set(test.index)) == 0


def test_split_frame_is_reproducible_per_seed(raw_df):
    train_a, _, _ = split_frame(raw_df, seed=1)
    train_b, _, _ = split_frame(raw_df, seed=1)
    train_c, _, _ = split_frame(raw_df, seed=2)
    assert train_a.equals(train_b)
    assert not train_a.equals(train_c)


def test_to_batch_shapes(raw_df):
    processed = preprocess(raw_df)
    batch = to_batch(processed)
    n = len(raw_df)
    assert batch.context_int.shape == (n, len(CONTEXT_INT_COLS))
    assert batch.context_cat.shape == (n, len(CONTEXT_CAT_COLS))
    assert batch.ad_int.shape == (n, len(AD_INT_COLS))
    assert batch.ad_cat.shape == (n, len(AD_CAT_COLS))
    assert batch.label.shape == (n,)
