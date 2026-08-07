from recrank.data import preprocess, split_frame
from recrank.train import TrainConfig, load_checkpoint, save_checkpoint, train_ranker, train_retrieval
from recrank.ranker import CTRRanker
from recrank.data import AD_CAT_COLS, AD_INT_COLS, CONTEXT_CAT_COLS, CONTEXT_INT_COLS
from recrank.towers import TwoTowerModel


def test_train_retrieval_runs_and_saves_checkpoint(raw_df, tmp_path):
    df = preprocess(raw_df)
    train_df, val_df, _ = split_frame(df, seed=0)
    config = TrainConfig(epochs=1, batch_size=32, seed=0)

    model, history = train_retrieval(train_df, val_df, config)

    assert len(history["train_loss"]) == 1
    assert history["train_loss"][0] > 0

    out = tmp_path / "retrieval.pt"
    save_checkpoint(model, out)
    assert out.exists()

    fresh = TwoTowerModel(
        n_context_cat=len(CONTEXT_CAT_COLS),
        n_context_int=len(CONTEXT_INT_COLS),
        n_ad_cat=len(AD_CAT_COLS),
        n_ad_int=len(AD_INT_COLS),
    )
    loaded = load_checkpoint(fresh, out)
    assert loaded is not None


def test_train_ranker_runs_and_saves_checkpoint(raw_df, tmp_path):
    df = preprocess(raw_df)
    train_df, val_df, _ = split_frame(df, seed=0)
    config = TrainConfig(epochs=1, batch_size=32, seed=0)

    model, history = train_ranker(train_df, val_df, config)

    assert len(history["train_loss"]) == 1
    assert len(history["val_loss"]) == 1

    out = tmp_path / "ranker.pt"
    save_checkpoint(model, out)
    loaded = load_checkpoint(CTRRanker(), out)
    assert loaded is not None
