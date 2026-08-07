"""Training loops for the two-tower retrieval model and the standalone CTR ranker."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from recrank.data import (
    AD_CAT_COLS,
    AD_INT_COLS,
    CONTEXT_CAT_COLS,
    CONTEXT_INT_COLS,
    CAT_COLS,
    INT_COLS,
)
from recrank.ranker import CTRRanker
from recrank.towers import TwoTowerModel


@dataclass
class TrainConfig:
    epochs: int = 3
    batch_size: int = 1024
    lr: float = 3e-4
    seed: int = 0
    device: str = "cpu"


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def train_retrieval(train_df, val_df, config: TrainConfig) -> tuple[TwoTowerModel, dict]:
    """In-batch sampled-softmax retrieval training, positives only.

    Only click==1 rows are used as (context, ad) training pairs -- a click is the one
    signal this dataset carries that a context/ad pairing is a real positive; retrieval
    training doesn't use non-clicked impressions the way the ranker does.
    """
    _set_seed(config.seed)
    device = torch.device(config.device)

    pos_train = train_df[train_df["label"] == 1].reset_index(drop=True)
    pos_val = val_df[val_df["label"] == 1].reset_index(drop=True)

    model = TwoTowerModel(
        n_context_cat=len(CONTEXT_CAT_COLS),
        n_context_int=len(CONTEXT_INT_COLS),
        n_ad_cat=len(AD_CAT_COLS),
        n_ad_int=len(AD_INT_COLS),
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=config.lr)

    def batches(df):
        idx = np.random.permutation(len(df))
        for start in range(0, len(df), config.batch_size):
            yield df.iloc[idx[start : start + config.batch_size]]

    history = {"train_loss": [], "val_loss": []}
    for epoch in range(config.epochs):
        model.train()
        epoch_losses = []
        for batch in batches(pos_train):
            if len(batch) < 2:
                continue  # in-batch negatives need at least 2 rows
            context_cat = torch.tensor(batch[CONTEXT_CAT_COLS].to_numpy(dtype="int64"), device=device)
            context_num = torch.tensor(batch[CONTEXT_INT_COLS].to_numpy(dtype="float32"), device=device)
            ad_cat = torch.tensor(batch[AD_CAT_COLS].to_numpy(dtype="int64"), device=device)
            ad_num = torch.tensor(batch[AD_INT_COLS].to_numpy(dtype="float32"), device=device)

            logits = model.retrieval_logits(context_cat, context_num, ad_cat, ad_num) / 0.05  # temperature
            targets = torch.arange(logits.shape[0], device=device)
            loss = nn.functional.cross_entropy(logits, targets)

            opt.zero_grad()
            loss.backward()
            opt.step()
            epoch_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch in batches(pos_val):
                if len(batch) < 2:
                    continue
                context_cat = torch.tensor(batch[CONTEXT_CAT_COLS].to_numpy(dtype="int64"), device=device)
                context_num = torch.tensor(batch[CONTEXT_INT_COLS].to_numpy(dtype="float32"), device=device)
                ad_cat = torch.tensor(batch[AD_CAT_COLS].to_numpy(dtype="int64"), device=device)
                ad_num = torch.tensor(batch[AD_INT_COLS].to_numpy(dtype="float32"), device=device)
                logits = model.retrieval_logits(context_cat, context_num, ad_cat, ad_num) / 0.05
                targets = torch.arange(logits.shape[0], device=device)
                val_losses.append(nn.functional.cross_entropy(logits, targets).item())

        train_loss = float(np.mean(epoch_losses))
        val_loss = float(np.mean(val_losses)) if val_losses else float("nan")
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        print(f"[retrieval] epoch {epoch + 1}/{config.epochs}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}")

    return model, history


def train_ranker(train_df, val_df, config: TrainConfig) -> tuple[CTRRanker, dict]:
    """Standard binary-cross-entropy CTR training on every row (clicked and not)."""
    _set_seed(config.seed)
    device = torch.device(config.device)

    model = CTRRanker().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=config.lr)
    # ~30x more negatives than positives at a 3.2% click rate -- weight positives up so
    # the loss doesn't just learn to predict "no click" for everything.
    pos_weight = torch.tensor([(1 - train_df["label"].mean()) / train_df["label"].mean()], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    def batches(df):
        idx = np.random.permutation(len(df))
        for start in range(0, len(df), config.batch_size):
            yield df.iloc[idx[start : start + config.batch_size]]

    history = {"train_loss": [], "val_loss": []}
    for epoch in range(config.epochs):
        model.train()
        epoch_losses = []
        for batch in batches(train_df):
            cat = torch.tensor(batch[CAT_COLS].to_numpy(dtype="int64"), device=device)
            num = torch.tensor(batch[INT_COLS].to_numpy(dtype="float32"), device=device)
            label = torch.tensor(batch["label"].to_numpy(dtype="float32"), device=device)

            logit = model(cat, num)
            loss = criterion(logit, label)

            opt.zero_grad()
            loss.backward()
            opt.step()
            epoch_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch in batches(val_df):
                cat = torch.tensor(batch[CAT_COLS].to_numpy(dtype="int64"), device=device)
                num = torch.tensor(batch[INT_COLS].to_numpy(dtype="float32"), device=device)
                label = torch.tensor(batch["label"].to_numpy(dtype="float32"), device=device)
                logit = model(cat, num)
                val_losses.append(criterion(logit, label).item())

        train_loss = float(np.mean(epoch_losses))
        val_loss = float(np.mean(val_losses))
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        print(f"[ranker] epoch {epoch + 1}/{config.epochs}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}")

    return model, history


def save_checkpoint(model: nn.Module, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)


def load_checkpoint(model: nn.Module, path: str | Path) -> nn.Module:
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model
