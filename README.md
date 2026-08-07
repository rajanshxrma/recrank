# recrank

[![ci](https://github.com/rajanshxrma/recrank/actions/workflows/ci.yml/badge.svg)](https://github.com/rajanshxrma/recrank/actions/workflows/ci.yml)

A two-tower candidate-retrieval model feeding a deep CTR ranking model, trained on real Criteo click-log data and served behind a batched FastAPI endpoint.

## Why This Exists

Large-scale recommendation and ads systems don't rank every candidate directly against a query — scoring millions of ads with a deep ranker per request doesn't fit any latency budget. The standard production shape splits the problem in two: a cheap two-tower retrieval model narrows millions of candidates down to a short list by embedding similarity, then a heavier ranking model scores only that short list. `recrank` builds both halves of that pipeline end to end — retrieval and ranking — on real click data, and measures what the retrieval stage actually buys over just running the ranker on everything, rather than assuming the standard architecture pays for itself.

It also extends the batched-serving pattern from `torchserve_sentinel` (fine-tuned NLP classification, served behind async micro-batching) out of NLP and into ads/ranking — the same production concern, a different domain.

## Data

[Criteo's public Click Logs dataset](https://huggingface.co/datasets/criteo/CriteoClickLogs) (`cc-by-nc-sa-4.0`), the standard academic CTR benchmark used by the DeepFM/DCN/xDeepFM line of ranking papers: 13 anonymized integer features, 26 anonymized categorical features, and a binary click label, one row per ad impression. This project trains on one real shard of that dataset — 1,529,035 rows, a 3.21% click rate (consistent with the dataset's published ~3.4% rate) — not a synthetic or hand-rolled stand-in.

The dataset carries no explicit user_id/item_id fields — the features are anonymized impression attributes, not an explicit user-item interaction table. A two-tower model needs two disjoint feature groups to build a context tower and an ad tower from, so this project partitions the 39 features by column index: the first half of each feature family goes to the context tower, the second half to the ad tower. Because the features are anonymized there is no semantic basis for the split beyond "some features go in tower A, the rest in tower B" — stated plainly here rather than implying the split carries meaning it doesn't.

Categorical cardinality reaches 340,000+ distinct values for the highest-cardinality column in this single shard alone — a literal per-value embedding table doesn't scale. Every categorical value is hashed (stable MD5, not Python's per-process-salted `hash()`) into a fixed 50,000-bucket space, the standard hashing trick for high-cardinality ad features.

## Quickstart

```bash
git clone https://github.com/rajanshxrma/recrank.git
cd recrank
uv sync

# download a real Criteo shard (~93MB, ~1.5M rows) — see Data section for source
# place it at data/raw/shard0.parquet

uv run recrank train-retrieval --data data/raw/shard0.parquet \
    --epochs 5 --batch-size 1024 --out checkpoints/retrieval.pt

uv run recrank train-ranker --data data/raw/shard0.parquet \
    --epochs 5 --batch-size 1024 --out checkpoints/ranker.pt

uv run recrank eval --data data/raw/shard0.parquet \
    --retrieval-checkpoint checkpoints/retrieval.pt \
    --ranker-checkpoint checkpoints/ranker.pt \
    --json-out results/report.json

uv run recrank serve  # batched FastAPI endpoint on :8000
```

## Results

Trained on the full 1,529,035-row shard (80/10/10 train/val/test split), 5 epochs each, retrieval and ranker trained independently:

| Metric | Value |
|---|---|
| Ranker AUC (full test set) | 0.7120 |
| Retrieval Recall@1 | 73.35% |
| Retrieval Recall@10 | 96.65% |
| Retrieval Recall@50 | 99.95% |

Recall@K is measured against a constructed 100-item candidate pool per query (the true ad plus 99 sampled from other test impressions) — see [How It Works](#how-it-works) for why. The two-tower model puts the true ad in its top-1 nearly three-quarters of the time and in its top-10 96.65% of the time, from a cold start with no explicit user/item IDs.

**Does retrieval actually help?** The ablation compares retrieval-then-rank (tower narrows 100 candidates to a shortlist of 10, ranker scores only those) against ranking-only (ranker scores all 100 directly), on the same 500 query pools:

| Strategy | Precision@1 | Latency/query |
|---|---|---|
| Retrieval-then-rank | 24.2% | 0.538 ms |
| Ranking-only | 4.8% | 0.240 ms |

Retrieval-then-rank is 5x more likely to put the true ad at rank 1 than scoring the pool directly with the ranker — the ranker alone is a weaker CTR model (AUC 0.71) than the two-tower embeddings are a retrieval signal, so pre-filtering with retrieval and then re-ranking only the shortlist beats going straight to the ranker, at roughly 2.2x the per-query latency. That tradeoff — real accuracy gain for a real but small latency cost — is the actual argument for the two-stage architecture, not an assumption.

Ranker training loss fell steadily (1.20 → 1.00 over 5 epochs) while validation loss rose after epoch 2 (1.17 → 1.33) — real overfitting on one shard with no regularization sweep, left visible here rather than papered over. The AUC and precision@1 numbers above are the epoch-5 checkpoint as shipped; an earlier-stopped checkpoint would likely generalize better.

Full report: [`results/report.json`](results/report.json).

**Serving latency**, measured against the running `uv run recrank serve` endpoint on the trained ranker checkpoint, on an Apple M-series laptop CPU: a single request sent alone costs ~14 ms (dominated by the 10 ms batching window it waits out with nothing to batch against — the real cost of this design under low concurrency, worth stating plainly). Under a burst of 50 concurrent requests, average latency drops to ~1.3 ms/request, and 70 requests across the run were served with only 24 forward passes — a ~2.9x reduction in model invocations versus one-forward-pass-per-request, confirming the batching genuinely pays off once there's concurrent load to batch.

## How It Works

**Two-tower retrieval.** A context tower and an ad tower each embed their categorical hash-buckets, concatenate with log1p-transformed numeric features, and pass through a small MLP to a shared 64-dim embedding space, L2-normalized so dot product equals cosine similarity. Trained with an in-batch sampled-softmax objective: for a batch of B real (context, ad) pairs from clicked impressions, the true pairing is the diagonal of the B×B similarity matrix and every off-diagonal entry serves as an in-batch negative — the standard two-tower retrieval training objective.

**CTR ranker.** A standalone deep MLP (not built on the retrieval embeddings) over every embedded categorical feature plus every numeric feature, trained directly on the binary click label with `BCEWithLogitsLoss` and a positive-class weight correcting for the ~3.2% click rate. This is the actual task the Criteo benchmark measures, and it doubles as the honest ranking-only baseline for the ablation below.

**Retrieval-vs-ranking-only ablation.** Since Criteo ships one row per impression rather than a query with N logged candidates, retrieval quality is measured with a constructed-but-realistic candidate pool: the true ad paired with 99 ads sampled from other test impressions, and the question is whether retrieval scores the true ad in its top-K. The ablation then compares two serving strategies head to head on the same pools: retrieval narrows to a shortlist and the ranker scores only that shortlist, versus the ranker scoring the entire pool directly — measuring both accuracy (precision@1) and latency for each.

**Serving.** The FastAPI endpoint (`src/recrank/serve.py`) collects concurrent scoring requests into a queue and runs one forward pass per batch (10ms window or 64 requests, whichever comes first) instead of one forward pass per request — proven by a test (`tests/test_serve.py`) that asserts N concurrent requests cost fewer than N forward passes, not just that it responds.

## Limitations & Roadmap

- **One shard, not the full dataset** — trained on a 1.5M-row shard of Criteo's Click Logs release, not the full multi-terabyte dataset. Results should be read as a real but laptop-scale result, not a state-of-the-art claim.
- **Constructed retrieval eval** — Recall@K and the ablation use synthetic candidate pools (true ad + sampled negatives), the standard way to evaluate two-tower retrieval offline when no real serving-time candidate log exists, but it is a constructed protocol, not a measurement against real production traffic.
- **Anonymized-feature tower split** — the context/ad feature partition is a defensible but arbitrary column-index split, since Criteo's features carry no semantic labels.
- **No hyperparameter sweep** — one architecture and learning rate, not a tuned result.
- **Fixed batching window costs low-concurrency requests** — the 10ms wait window that makes concurrent batching pay off also means a single isolated request pays that wait even with nothing to batch against; an adaptive window (shrink toward 0 when the queue is empty) is the natural fix, not yet implemented.

Natural next steps: train on more shards to see whether Recall@K and the retrieval-vs-ranking-only gap hold at scale, and a hyperparameter sweep over embedding dimension and hash-bucket count.

## Development

```bash
uv run pytest
```

## License

MIT — see [LICENSE](LICENSE).
