import numpy as np
from wc2026.data.synthetic import make_synthetic_results
from wc2026.data.elo import reconstruct_elo
from wc2026.features.asof import build_training_matrix


def test_features_for_a_match_are_invariant_to_future_matches():
    """A match's feature vector must be identical whether or not future matches exist."""
    full = make_synthetic_results(n_teams=12, n_matches=800, seed=7)
    cutoff = full["date"].sort_values().iloc[500]
    target = full[full["date"] == cutoff].iloc[[0]]
    target_idx = target.index[0]

    # Build features on the FULL dataset.
    Xf, yf, mf = build_training_matrix(reconstruct_elo(full))
    pos_full = mf.index[
        (mf["date"] == full.loc[target_idx, "date"]) &
        (mf["home_team"] == full.loc[target_idx, "home_team"]) &
        (mf["away_team"] == full.loc[target_idx, "away_team"])
    ][0]
    row_full = Xf.loc[pos_full]

    # Build features on the dataset truncated to <= cutoff (no future matches).
    truncated = full[full["date"] <= cutoff].copy()
    Xt, yt, mt = build_training_matrix(reconstruct_elo(truncated))
    pos_tr = mt.index[
        (mt["date"] == full.loc[target_idx, "date"]) &
        (mt["home_team"] == full.loc[target_idx, "home_team"]) &
        (mt["away_team"] == full.loc[target_idx, "away_team"])
    ][0]
    row_tr = Xt.loc[pos_tr]

    np.testing.assert_array_almost_equal(
        row_full.values.astype(float), row_tr.values.astype(float), decimal=9,
        err_msg="LEAKAGE: feature vector changed when future matches were added/removed",
    )
