import pandas as pd
from wc2026.data.synthetic import make_synthetic_results
from wc2026.data.elo import reconstruct_elo
from wc2026.features.longform import to_long_form
from wc2026.features.asof import build_training_matrix


def test_long_form_two_rows_per_match():
    df = reconstruct_elo(make_synthetic_results(n_teams=8, n_matches=100, seed=5))
    lf = to_long_form(df)
    assert len(lf) == 2 * len(df)
    assert {"team", "opponent", "date", "gf", "ga", "points"}.issubset(lf.columns)


def test_training_matrix_has_differential_features_and_label():
    df = reconstruct_elo(make_synthetic_results(n_teams=10, n_matches=600, seed=6))
    X, y, meta = build_training_matrix(df)
    assert "elo_diff" in X.columns
    assert "form5_diff" in X.columns
    assert set(y.unique()).issubset({0, 1, 2})
    assert len(X) == len(y) == len(meta)
    assert X.isna().sum().sum() == 0  # imputed, no NaNs reach the model
