import pandas as pd
from wc2026.data.synthetic import make_synthetic_results
from wc2026.data.load import normalize_results, REQUIRED_COLS


def test_synthetic_has_canonical_schema():
    df = make_synthetic_results(n_teams=8, n_matches=200, seed=1)
    for col in REQUIRED_COLS:
        assert col in df.columns
    assert df["date"].is_monotonic_increasing
    assert df["home_score"].ge(0).all()
    assert set(df["neutral"].unique()).issubset({True, False})


def test_normalize_lowercases_and_parses_dates():
    raw = pd.DataFrame({
        "date": ["2023-01-01"], "home_team": ["Brazil"], "away_team": ["Peru"],
        "home_score": [2], "away_score": [0], "tournament": ["Friendly"],
        "neutral": [False],
    })
    out = normalize_results(raw)
    assert str(out["date"].dtype).startswith("datetime64")
    assert out["tournament"].iloc[0] == "friendly"
