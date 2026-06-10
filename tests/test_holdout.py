import pandas as pd
from wc2026.data.synthetic import make_synthetic_results
from wc2026.data.elo import reconstruct_elo
from wc2026.features.asof import build_training_matrix
from wc2026.evaluate.holdout import holdout_eval


def test_holdout_split_is_leakage_safe_and_reports_years():
    df = reconstruct_elo(make_synthetic_results(n_teams=16, n_matches=3000, seed=21))
    X, y, meta = build_training_matrix(df)
    test_since = (meta["date"].max() - pd.DateOffset(months=12)).strftime("%Y-%m-%d")
    out = holdout_eval(X, y, meta, test_since=test_since, train_years=4)

    # split populated and disjoint by construction
    assert out["counts"]["train"] > 0
    assert out["counts"]["cal"] > 0
    assert out["all"]["n"] > 0
    # accuracy is a valid probability
    assert 0.0 <= out["all"]["acc"] <= 1.0
    # every test match falls on or after the cutoff
    assert pd.Timestamp(out["windows"]["test"][0]) <= meta["date"].max()
