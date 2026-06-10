import pandas as pd


def to_long_form(results_with_elo: pd.DataFrame) -> pd.DataFrame:
    """Explode each match into two team-perspective rows (for rolling team features)."""
    df = results_with_elo
    home = pd.DataFrame({
        "match_id": df.index, "date": df["date"], "team": df["home_team"],
        "opponent": df["away_team"], "gf": df["home_score"], "ga": df["away_score"],
        "elo": df["elo_home"], "is_home": True, "neutral": df["neutral"],
    })
    away = pd.DataFrame({
        "match_id": df.index, "date": df["date"], "team": df["away_team"],
        "opponent": df["home_team"], "gf": df["away_score"], "ga": df["home_score"],
        "elo": df["elo_away"], "is_home": False, "neutral": df["neutral"],
    })
    lf = pd.concat([home, away], ignore_index=True)
    lf["points"] = lf.apply(
        lambda r: 3 if r.gf > r.ga else (1 if r.gf == r.ga else 0), axis=1)
    return lf.sort_values(["team", "date"]).reset_index(drop=True)
