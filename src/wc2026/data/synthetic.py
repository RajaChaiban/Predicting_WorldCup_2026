import numpy as np
import pandas as pd

_TOURNEYS = ["friendly", "qualifier", "continental", "worldcup"]


def make_synthetic_results(n_teams=24, n_matches=2000, seed=0):
    """Generate plausible international results with stable latent team strengths.

    Stronger teams score more (Poisson goals), so Elo/features have real signal to learn.
    Returns canonical schema sorted by date.
    """
    rng = np.random.default_rng(seed)
    teams = [f"T{i:02d}" for i in range(n_teams)]
    strength = {t: rng.normal(0, 0.5) for t in teams}
    start = np.datetime64("2018-01-01")
    rows = []
    for m in range(n_matches):
        h, a = rng.choice(teams, size=2, replace=False)
        neutral = bool(rng.random() < 0.4)
        hfa = 0.0 if neutral else 0.3
        lam_h = np.exp(0.2 + strength[h] - strength[a] + hfa)
        lam_a = np.exp(0.2 + strength[a] - strength[h])
        hs, as_ = rng.poisson(lam_h), rng.poisson(lam_a)
        day = start + np.timedelta64(int(m * (2900 / n_matches)), "D")
        rows.append((day, h, a, int(hs), int(as_),
                     _TOURNEYS[rng.integers(0, 4)], neutral))
    df = pd.DataFrame(rows, columns=["date", "home_team", "away_team",
                                     "home_score", "away_score", "tournament", "neutral"])
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)
