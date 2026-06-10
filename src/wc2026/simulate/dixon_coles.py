import numpy as np
import pandas as pd
from scipy.optimize import minimize


def _tau(hs, as_, lam_h, lam_a, rho):
    """Dixon-Coles low-score dependence adjustment (elementwise on score pairs)."""
    out = np.ones_like(lam_h, dtype=float)
    m00 = (hs == 0) & (as_ == 0)
    m01 = (hs == 0) & (as_ == 1)
    m10 = (hs == 1) & (as_ == 0)
    m11 = (hs == 1) & (as_ == 1)
    out[m00] = 1 - lam_h[m00] * lam_a[m00] * rho
    out[m01] = 1 + lam_h[m01] * rho
    out[m10] = 1 + lam_a[m10] * rho
    out[m11] = 1 - rho
    return np.clip(out, 1e-9, None)


def fit_dixon_coles(results: pd.DataFrame, max_iter=200):
    teams = sorted(set(results["home_team"]) | set(results["away_team"]))
    idx = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    hs = results["home_score"].values.astype(int)
    as_ = results["away_score"].values.astype(int)
    hi = results["home_team"].map(idx).values
    ai = results["away_team"].map(idx).values
    neutral = results["neutral"].values.astype(bool)

    def unpack(p):
        att = p[:n]
        deff = p[n:2 * n]
        home = p[2 * n]
        rho = p[2 * n + 1]
        return att, deff, home, rho

    def negloglik(p):
        att, deff, home, rho = unpack(p)
        h_adv = np.where(neutral, 0.0, home)
        lam_h = np.exp(att[hi] - deff[ai] + h_adv)
        lam_a = np.exp(att[ai] - deff[hi])
        ll = (-lam_h + hs * np.log(lam_h) - lam_a + as_ * np.log(lam_a)
              + np.log(_tau(hs, as_, lam_h, lam_a, rho)))
        # soft zero-sum constraint on attack to fix identifiability
        penalty = 100.0 * att.mean() ** 2
        return -np.sum(ll) + penalty

    p0 = np.concatenate([np.zeros(n), np.zeros(n), [0.25], [-0.05]])
    res = minimize(negloglik, p0, method="L-BFGS-B",
                   bounds=[(-3, 3)] * (2 * n) + [(-1, 1), (-0.2, 0.2)],
                   options={"maxiter": max_iter})
    att, deff, home, rho = unpack(res.x)
    return {
        "attack": {t: float(att[idx[t]]) for t in teams},
        "defense": {t: float(deff[idx[t]]) for t in teams},
        "home_adv": float(home), "tau_rho": float(rho),
    }


def team_lambdas(params, team_a, team_b, home=True):
    att, deff = params["attack"], params["defense"]
    # unknown team -> league-average (0) attack/defense
    aa, da = att.get(team_a, 0.0), deff.get(team_a, 0.0)
    ab, db = att.get(team_b, 0.0), deff.get(team_b, 0.0)
    h_adv = params["home_adv"] if home else 0.0
    lam_a = np.exp(aa - db + h_adv)
    lam_b = np.exp(ab - da)
    return float(lam_a), float(lam_b)
