import numpy as np
from wc2026.data.synthetic import make_synthetic_results
from wc2026.simulate.dixon_coles import fit_dixon_coles, team_lambdas
from wc2026.simulate.montecarlo import simulate_wdl


def test_dc_fit_returns_params_per_team():
    df = make_synthetic_results(n_teams=8, n_matches=600, seed=8)
    params = fit_dixon_coles(df)
    assert "attack" in params and "defense" in params
    assert len(params["attack"]) == 8
    assert "home_adv" in params and "tau_rho" in params


def test_lambdas_positive():
    df = make_synthetic_results(n_teams=8, n_matches=600, seed=8)
    params = fit_dixon_coles(df)
    teams = list(params["attack"].keys())
    la, lb = team_lambdas(params, teams[0], teams[1], home=True)
    assert la > 0 and lb > 0


def test_simulate_wdl_sums_to_one():
    p_w, p_d, p_l = simulate_wdl(1.6, 1.1, tau_rho=-0.05, n=5000, seed=1)
    assert abs((p_w + p_d + p_l) - 1.0) < 1e-9
    assert p_w > p_l  # higher lambda should win more often
