import numpy as np
from wc2026.data.synthetic import make_synthetic_results
from wc2026.data.elo import reconstruct_elo
from wc2026.features.asof import build_training_matrix
from wc2026.evaluate.backtest import walk_forward
from wc2026.evaluate.reliability import draw_rate_gap


def test_walk_forward_returns_per_fold_metrics_and_baseline_delta():
    df = reconstruct_elo(make_synthetic_results(n_teams=16, n_matches=2500, seed=11))
    X, y, meta = build_training_matrix(df)
    report = walk_forward(X, y, meta, n_folds=3)
    assert "folds" in report and len(report["folds"]) == 3
    for f in report["folds"]:
        assert "rps_model" in f and "rps_baseline1" in f and "rps_delta" in f
    # On signal-rich synthetic data the full model should not be worse than Elo-only on average.
    assert report["mean_rps_delta"] <= 0.02  # delta = model - baseline; <=0 means model wins


def test_draw_rate_gap():
    probs = np.full((100, 3), [0.4, 0.2, 0.4])
    y = np.array([1] * 26 + [0] * 37 + [2] * 37)  # 26% actual draws
    gap = draw_rate_gap(probs, y)
    assert abs(gap["predicted_draw_rate"] - 0.2) < 1e-9
    assert abs(gap["observed_draw_rate"] - 0.26) < 1e-9
