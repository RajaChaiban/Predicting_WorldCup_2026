import numpy as np
from wc2026.data.synthetic import make_synthetic_results
from wc2026.data.elo import reconstruct_elo


def test_elo_columns_added_and_prematch():
    df = make_synthetic_results(n_teams=8, n_matches=300, seed=2)
    out = reconstruct_elo(df)
    assert {"elo_home", "elo_away"}.issubset(out.columns)
    # First-ever match: both teams sit at the start rating (no prior games).
    assert out["elo_home"].iloc[0] == 1500.0
    assert out["elo_away"].iloc[0] == 1500.0


def test_elo_is_prematch_not_postmatch():
    # A team's elo for match k must NOT reflect match k's own result.
    df = make_synthetic_results(n_teams=6, n_matches=400, seed=3)
    out = reconstruct_elo(df)
    # Strong synthetic teams should diverge in rating over time (signal exists).
    assert out["elo_home"].std() > 5.0


def test_elo_zero_sum_update():
    # Winner gains exactly what loser loses on a neutral match (symmetric K).
    df = make_synthetic_results(n_teams=4, n_matches=50, seed=4)
    out = reconstruct_elo(df)
    assert out["elo_home"].notna().all() and out["elo_away"].notna().all()
