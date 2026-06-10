import numpy as np
from wc2026.data.synthetic import make_synthetic_results
from wc2026.predict.predictor import Predictor


def test_predict_match_returns_valid_probs():
    df = make_synthetic_results(n_teams=12, n_matches=1500, seed=12)
    p = Predictor(half_life=15.0, use_mc=True).fit(df)
    teams = p.known_teams()
    out = p.predict_match(teams[0], teams[1], venue="neutral")
    assert {"p_win", "p_draw", "p_loss", "called", "coverage_flag"} <= set(out)
    assert abs(out["p_win"] + out["p_draw"] + out["p_loss"] - 1.0) < 1e-6
    assert out["called"] in {teams[0], "Draw", teams[1]}


def test_unknown_team_flagged_low_coverage():
    df = make_synthetic_results(n_teams=12, n_matches=1500, seed=12)
    p = Predictor().fit(df)
    out = p.predict_match("NEVER_SEEN_A", "NEVER_SEEN_B", venue="neutral")
    assert out["coverage_flag"] == "low"


def test_group_runner_produces_table():
    from wc2026.predict.group_runner import run_group_stage
    df = make_synthetic_results(n_teams=12, n_matches=1500, seed=12)
    p = Predictor().fit(df)
    teams = p.known_teams()
    fixtures = [(teams[0], teams[1], "neutral"), (teams[2], teams[3], teams[2])]
    table = run_group_stage(p, fixtures)
    assert len(table) == 2
    assert {"P(A win)", "P(draw)", "P(B win)", "called", "coverage"} <= set(table.columns)
