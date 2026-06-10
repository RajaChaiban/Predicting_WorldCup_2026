from wc2026.data.synthetic import make_synthetic_results
from wc2026.data.elo import reconstruct_elo
from wc2026.features.asof import build_training_matrix
from wc2026.evaluate.backtest import walk_forward
from wc2026.predict.predictor import Predictor
from wc2026.predict.group_runner import run_group_stage


def test_end_to_end_runs():
    df = make_synthetic_results(n_teams=16, n_matches=2500, seed=99)
    X, y, meta = build_training_matrix(reconstruct_elo(df))
    report = walk_forward(X, y, meta, n_folds=2)
    assert report["mean_rps_model"] > 0
    p = Predictor(use_mc=True).fit(df)
    teams = p.known_teams()
    table = run_group_stage(p, [(teams[0], teams[1], "neutral")])
    assert len(table) == 1
