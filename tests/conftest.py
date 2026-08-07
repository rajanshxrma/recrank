import numpy as np
import pandas as pd
import pytest

from recrank.data import CAT_COLS, INT_COLS


@pytest.fixture
def raw_df():
    rng = np.random.default_rng(0)
    n = 500
    data = {c: rng.integers(0, 100, size=n).astype("float64") for c in INT_COLS}
    for i, c in enumerate(CAT_COLS):
        data[c] = rng.choice([f"cat{i}_{v}" for v in range(20)], size=n)
    data["label"] = rng.integers(0, 2, size=n)
    return pd.DataFrame(data)
