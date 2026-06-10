import numpy as np
import pandas as pd
from wc2026.config import ELO_K, ELO_HFA, ELO_START


def _expected(elo_a, elo_b):
    return 1.0 / (1.0 + 10 ** ((elo_b - elo_a) / 400.0))


def reconstruct_elo(results: pd.DataFrame, k=ELO_K, hfa=ELO_HFA,
                    start=ELO_START) -> pd.DataFrame:
    """Walk matches in date order, recording each team's PRE-match rating, then update.

    Leakage-safe by construction: elo_home/elo_away are the ratings BEFORE the match,
    and the update using the result happens only after the row is recorded.
    """
    df = results.sort_values("date").reset_index(drop=True)
    rating = {}
    elo_home = np.empty(len(df))
    elo_away = np.empty(len(df))
    for i, row in enumerate(df.itertuples(index=False)):
        rh = rating.get(row.home_team, start)
        ra = rating.get(row.away_team, start)
        elo_home[i] = rh
        elo_away[i] = ra
        # Apply HFA only for the expected-result calc, only when not neutral.
        adj = 0.0 if row.neutral else hfa
        exp_h = _expected(rh + adj, ra)
        if row.home_score > row.away_score:
            s_h = 1.0
        elif row.home_score < row.away_score:
            s_h = 0.0
        else:
            s_h = 0.5
        delta = k * (s_h - exp_h)
        rating[row.home_team] = rh + delta
        rating[row.away_team] = ra - delta
    df["elo_home"] = elo_home
    df["elo_away"] = elo_away
    return df


def current_ratings(results: pd.DataFrame) -> dict:
    """Final post-last-match rating per team, for live prediction."""
    df = reconstruct_elo(results)
    rating = {}
    for row in df.itertuples(index=False):
        adj = 0.0 if row.neutral else ELO_HFA
        exp_h = _expected(row.elo_home + adj, row.elo_away)
        if row.home_score > row.away_score:
            s_h = 1.0
        elif row.home_score < row.away_score:
            s_h = 0.0
        else:
            s_h = 0.5
        delta = ELO_K * (s_h - exp_h)
        rating[row.home_team] = row.elo_home + delta
        rating[row.away_team] = row.elo_away - delta
    return rating
