"""Command-line interface: recrank train-retrieval | train-ranker | eval | serve."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def cmd_train_retrieval(args: argparse.Namespace) -> None:
    from recrank.data import load_shard, preprocess, split_frame
    from recrank.train import TrainConfig, save_checkpoint, train_retrieval

    df = preprocess(load_shard(args.data))
    train_df, val_df, _ = split_frame(df, seed=args.seed)
    config = TrainConfig(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, seed=args.seed)
    model, history = train_retrieval(train_df, val_df, config)
    save_checkpoint(model, args.out)
    print(f"saved retrieval checkpoint to {args.out}")


def cmd_train_ranker(args: argparse.Namespace) -> None:
    from recrank.data import load_shard, preprocess, split_frame
    from recrank.train import TrainConfig, save_checkpoint, train_ranker

    df = preprocess(load_shard(args.data))
    train_df, val_df, _ = split_frame(df, seed=args.seed)
    config = TrainConfig(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, seed=args.seed)
    model, history = train_ranker(train_df, val_df, config)
    save_checkpoint(model, args.out)
    print(f"saved ranker checkpoint to {args.out}")


def cmd_eval(args: argparse.Namespace) -> None:
    from recrank.data import (
        AD_CAT_COLS,
        AD_INT_COLS,
        CONTEXT_CAT_COLS,
        CONTEXT_INT_COLS,
        load_shard,
        preprocess,
        split_frame,
    )
    from recrank.evaluate import ranker_auc, retrieval_recall_at_k, retrieval_vs_ranking_only
    from recrank.ranker import CTRRanker
    from recrank.towers import TwoTowerModel
    from recrank.train import load_checkpoint

    df = preprocess(load_shard(args.data))
    _, _, test_df = split_frame(df, seed=args.seed)

    tower = TwoTowerModel(
        n_context_cat=len(CONTEXT_CAT_COLS),
        n_context_int=len(CONTEXT_INT_COLS),
        n_ad_cat=len(AD_CAT_COLS),
        n_ad_int=len(AD_INT_COLS),
    )
    tower = load_checkpoint(tower, args.retrieval_checkpoint)
    ranker = load_checkpoint(CTRRanker(), args.ranker_checkpoint)

    auc = ranker_auc(ranker, test_df)
    print(f"ranker AUC (full test set): {auc:.4f}")

    retrieval_report = retrieval_recall_at_k(tower, test_df, ks=(1, 10, 50), pool_size=100, n_queries=args.n_queries, seed=args.seed)
    print(f"retrieval Recall@K (pool_size={retrieval_report.pool_size}, n_queries={retrieval_report.n_queries}):")
    for k, r in retrieval_report.recall_at_k.items():
        print(f"  Recall@{k}: {r:.4f}")

    ablation = retrieval_vs_ranking_only(tower, ranker, test_df, pool_size=100, retrieval_k=10, n_queries=min(args.n_queries, 500), seed=args.seed)
    print("retrieval-then-rank vs ranking-only ablation:")
    print(f"  retrieval-then-rank precision@1: {ablation.retrieval_then_rank_precision_at_1:.4f}  ({ablation.retrieval_then_rank_latency_ms:.3f} ms/query)")
    print(f"  ranking-only precision@1:        {ablation.ranking_only_precision_at_1:.4f}  ({ablation.ranking_only_latency_ms:.3f} ms/query)")

    if args.json_out:
        report = {
            "ranker_auc": auc,
            "retrieval_recall_at_k": retrieval_report.recall_at_k,
            "retrieval_pool_size": retrieval_report.pool_size,
            "retrieval_n_queries": retrieval_report.n_queries,
            "ablation": {
                "pool_size": ablation.pool_size,
                "n_queries": ablation.n_queries,
                "retrieval_then_rank_precision_at_1": ablation.retrieval_then_rank_precision_at_1,
                "ranking_only_precision_at_1": ablation.ranking_only_precision_at_1,
                "retrieval_then_rank_latency_ms": ablation.retrieval_then_rank_latency_ms,
                "ranking_only_latency_ms": ablation.ranking_only_latency_ms,
            },
        }
        Path(args.json_out).write_text(json.dumps(report, indent=2))
        print(f"wrote {args.json_out}")


def cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn

    uvicorn.run("recrank.serve:app", host=args.host, port=args.port)


def main() -> None:
    parser = argparse.ArgumentParser(prog="recrank", description="Two-tower retrieval + CTR ranking on Criteo click logs")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("train-retrieval", help="train the two-tower retrieval model")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=cmd_train_retrieval)

    p = sub.add_parser("train-ranker", help="train the CTR ranking model")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=cmd_train_ranker)

    p = sub.add_parser("eval", help="offline eval: ranker AUC, retrieval Recall@K, ablation")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--retrieval-checkpoint", type=Path, required=True)
    p.add_argument("--ranker-checkpoint", type=Path, required=True)
    p.add_argument("--n-queries", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json-out", type=Path, default=None)
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("serve", help="run the FastAPI serving endpoint")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=cmd_serve)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
