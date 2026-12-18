# RecRank

RecRank trains a two-tower retriever and a separate click-through rate (CTR) ranker on
Criteo click logs. In the offline test, retrieval kept the clicked impression in the
top 10 for 96.65% of queries. Passing only that shortlist to the ranker improved
precision@1 from 4.8% to 24.2% relative to ranking all 100 candidates, while
increasing measured scoring time.

## Follow a query through the models

1. **Build the pool.** [Offline evaluation](src/recrank/evaluate.py) takes the context
   columns from one clicked test impression. The pool contains that impression and 99
   rows sampled from the test set. Row 0 is the target.
2. **Retrieve 10 rows.** The [two towers](src/recrank/towers.py) map that context and
   each candidate's ad columns to unit-normalized 64-dimensional vectors. Their dot
   product gives cosine similarity. During training, the true pairs from clicked
   impressions are the diagonal of the batch similarity matrix, and the off-diagonal
   pairs serve as negatives.
3. **Score the shortlist.** The [CTR ranker](src/recrank/ranker.py) uses all 39
   features from each shortlisted impression row, including that row's original
   context columns. It learns from clicked and unclicked rows with class-weighted
   binary cross-entropy. The highest logit wins. The ranking-only control applies this
   same model to all 100 rows.

[Criteo Click Logs](https://huggingface.co/datasets/criteo/CriteoClickLogs) provides
13 integer features, 26 categorical features and a binary label under CC BY-NC-SA 4.0.
The 1,529,035-row shard used here had a 3.21% click rate. Because the data lacks
explicit user and ad IDs, the [preprocessor](src/recrank/data.py) splits each
anonymized feature family by column index, then applies `log1p` to nonnegative numeric
values and maps categorical values into 50,000 buckets with MD5.

### What each score measures

- **Recall@K** asks if the retriever kept the clicked row among the first K
  candidates. On 2,000 sampled queries, recall was 73.35% at K=1, 96.65% at K=10 and
  99.95% at K=50.
- **ROC AUC** measures click discrimination by the ranker over the full held-out
  impression set. It was 0.7120.
- **Precision@1** asks if the designated clicked row finished first. Both strategies
  score the same 500 pools in the [recorded ablation](results/report.json).

| Strategy | Ranker inputs per query | Precision@1 | Scoring time per query |
|---|---:|---:|---:|
| Retrieval then rank | 10 | 24.2% | 0.538 ms |
| Rank all candidates | 100 | 4.8% | 0.240 ms |

The timer includes embedding and sorting the 100 rows for retrieval. These results
apply to one shard and constructed pools. Negative candidates are sampled rows, and
the evaluation uses the ranker's original impression features as described above.
Validation loss rose after epoch 2 while training loss fell. The report uses the
epoch-5 checkpoint.

## Train and evaluate a shard

Use Python 3.11+ and [uv](https://docs.astral.sh/uv/). In the checkout, put a Criteo
Parquet shard at `data/raw/shard0.parquet`. Its columns must be `label`,
`integer_feature_1` through `integer_feature_13`, and `categorical_feature_1` through
`categorical_feature_26`. Both trainers and the evaluator default to seed 0 for the
same shuffled 80/10/10 split.

```bash
uv sync

uv run recrank train-retrieval --data data/raw/shard0.parquet \
  --epochs 5 --batch-size 1024 --out checkpoints/retrieval.pt

uv run recrank train-ranker --data data/raw/shard0.parquet \
  --epochs 5 --batch-size 1024 --out checkpoints/ranker.pt

uv run recrank eval --data data/raw/shard0.parquet \
  --retrieval-checkpoint checkpoints/retrieval.pt \
  --ranker-checkpoint checkpoints/ranker.pt \
  --json-out results/report.json
```

## Score an impression over HTTP

Run `uv run recrank serve` from the checkout with `checkpoints/ranker.pt` present and
open [the API docs](http://127.0.0.1:8000/docs). The app starts with random weights
if the file is absent. `POST /score` takes 13 numeric values in `integer_features` and
26 strings in `categorical_features`, in column order. It returns the ranker's
sigmoid score in `click_probability`. Candidate retrieval runs in the offline
evaluator.

The [batcher](src/recrank/serve.py) follows the pattern used in
`torchserve_sentinel`. It waits 10 ms, processes up to 64 requests in one forward
pass and schedules another flush for any remaining requests. `GET /metrics` exposes request and forward-pass counts
so you can measure batching under your own load. The
[concurrency test](tests/test_serve.py) checks that 20 concurrent requests use fewer
than 20 passes.

```bash
uv run pytest -q
```

The [Linux CI job](.github/workflows/ci.yml) runs the tests with Python 3.12 on
fixture data. The code is [MIT-licensed](LICENSE).
