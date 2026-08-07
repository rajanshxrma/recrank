import torch

from recrank.data import AD_CAT_COLS, AD_INT_COLS, CAT_COLS, CONTEXT_CAT_COLS, CONTEXT_INT_COLS, N_INT_FEATURES
from recrank.ranker import CTRRanker
from recrank.towers import TwoTowerModel


def _random_inputs(batch=8):
    context_cat = torch.randint(0, 100, (batch, len(CONTEXT_CAT_COLS)))
    context_num = torch.randn(batch, len(CONTEXT_INT_COLS))
    ad_cat = torch.randint(0, 100, (batch, len(AD_CAT_COLS)))
    ad_num = torch.randn(batch, len(AD_INT_COLS))
    return context_cat, context_num, ad_cat, ad_num


def test_two_tower_forward_shapes_and_unit_norm():
    model = TwoTowerModel(
        n_context_cat=len(CONTEXT_CAT_COLS),
        n_context_int=len(CONTEXT_INT_COLS),
        n_ad_cat=len(AD_CAT_COLS),
        n_ad_int=len(AD_INT_COLS),
        out_dim=32,
    )
    context_cat, context_num, ad_cat, ad_num = _random_inputs()
    c_emb, a_emb = model(context_cat, context_num, ad_cat, ad_num)
    assert c_emb.shape == (8, 32)
    assert a_emb.shape == (8, 32)
    torch.testing.assert_close(c_emb.norm(dim=1), torch.ones(8), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(a_emb.norm(dim=1), torch.ones(8), atol=1e-5, rtol=1e-5)


def test_retrieval_logits_diagonal_is_true_pair_similarity():
    model = TwoTowerModel(
        n_context_cat=len(CONTEXT_CAT_COLS),
        n_context_int=len(CONTEXT_INT_COLS),
        n_ad_cat=len(AD_CAT_COLS),
        n_ad_int=len(AD_INT_COLS),
    )
    context_cat, context_num, ad_cat, ad_num = _random_inputs(batch=6)
    logits = model.retrieval_logits(context_cat, context_num, ad_cat, ad_num)
    assert logits.shape == (6, 6)
    c_emb, a_emb = model(context_cat, context_num, ad_cat, ad_num)
    diag_expected = (c_emb * a_emb).sum(dim=1)
    torch.testing.assert_close(logits.diagonal(), diag_expected, atol=1e-5, rtol=1e-5)


def test_ranker_forward_shape_and_dtype():
    model = CTRRanker()
    cat = torch.randint(0, 100, (10, len(CAT_COLS)))
    num = torch.randn(10, N_INT_FEATURES)
    logit = model(cat, num)
    assert logit.shape == (10,)
    assert logit.dtype == torch.float32


def test_ranker_is_batch_independent():
    """Same row scored alone or inside a larger batch should give the same logit --
    catches accidental cross-row leakage (e.g. wrong reduction axis)."""
    model = CTRRanker()
    model.eval()
    cat = torch.randint(0, 100, (5, len(CAT_COLS)))
    num = torch.randn(5, N_INT_FEATURES)
    with torch.no_grad():
        full = model(cat, num)
        single = model(cat[2:3], num[2:3])
    torch.testing.assert_close(full[2], single[0], atol=1e-5, rtol=1e-5)
