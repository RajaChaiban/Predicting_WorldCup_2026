import numpy as np
import pandas as pd
from wc2026.features.longform import to_long_form
from wc2026.features.encode import importance_weight

_ROLL_COLS = ["form5", "form10", "gd5", "gd10", "gf_roll", "ga_roll", "rest_days"]


def _team_rolling(lf: pd.DataFrame) -> pd.DataFrame:
    """Compute as-of (shifted) rolling features per team. shift(1) excludes current match.

    Uses groupby().transform so every result aligns 1:1 back to the input rows — the
    single defence against leakage is that each rolling window is shifted by one match.
    """
    lf = lf.sort_values(["team", "date"]).copy()
    g = lf.groupby("team", group_keys=False)
    lf["gd"] = lf["gf"] - lf["ga"]
    lf["form5"] = g["points"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).sum())
    lf["form10"] = g["points"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).sum())
    lf["gd5"] = g["gd"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).sum())
    lf["gd10"] = g["gd"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).sum())
    lf["gf_roll"] = g["gf"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).mean())
    lf["ga_roll"] = g["ga"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).mean())
    lf["prev_date"] = g["date"].transform(lambda s: s.shift(1))
    lf["rest_days"] = (lf["date"] - lf["prev_date"]).dt.days
    return lf


def build_training_matrix(results_with_elo: pd.DataFrame):
    """Return (X, y, meta). y is W/D/L from HOME (Team A) perspective.

    Differentials = home_team_feature - away_team_feature, computed as-of match date.
    """
    df = results_with_elo.sort_values("date").reset_index(drop=True)
    lf = _team_rolling(to_long_form(df))

    # index team-rolling features by (match_id, team) for a fast lookup back to wide form
    feat = lf.set_index(["match_id", "team"])[_ROLL_COLS]

    rows = []
    for mid, row in df.iterrows():
        h, a = row["home_team"], row["away_team"]
        fh = feat.loc[(mid, h)]
        fa = feat.loc[(mid, a)]
        rec = {
            "elo_diff": row["elo_home"] - row["elo_away"],
            "form5_diff": fh["form5"] - fa["form5"],
            "form10_diff": fh["form10"] - fa["form10"],
            "gd5_diff": fh["gd5"] - fa["gd5"],
            "gd10_diff": fh["gd10"] - fa["gd10"],
            "gf_roll_diff": fh["gf_roll"] - fa["gf_roll"],
            "ga_roll_diff": fh["ga_roll"] - fa["ga_roll"],
            "rest_diff": fh["rest_days"] - fa["rest_days"],
            "importance": importance_weight(row["tournament"]),
            "neutral": float(row["neutral"]),
        }
        rows.append(rec)
    X = pd.DataFrame(rows)
    X = X.fillna(0.0)  # cold-start teams (no history) impute to 0 differential

    hs, as_ = df["home_score"].values, df["away_score"].values
    y = np.where(hs > as_, 0, np.where(hs == as_, 1, 2))
    meta = df[["date", "home_team", "away_team", "tournament"]].copy()
    meta["age_months"] = (df["date"].max() - df["date"]).dt.days / 30.4375
    return X.reset_index(drop=True), pd.Series(y, name="y"), meta.reset_index(drop=True)
