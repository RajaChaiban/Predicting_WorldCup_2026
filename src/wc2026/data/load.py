import pandas as pd

REQUIRED_COLS = ["date", "home_team", "away_team", "home_score",
                 "away_score", "tournament", "neutral"]

# Map raw Kaggle tournament strings to our importance buckets (substring match).
# Order matters: later, more-specific needles override earlier ones.
_TOURNEY_BUCKET = [
    ("friendly", "friendly"),
    ("qualif", "qualifier"),
    ("uefa euro", "continental"), ("copa am", "continental"),
    ("african cup", "continental"), ("afc asian", "continental"),
    ("gold cup", "continental"), ("nations league", "continental"),
    ("fifa world cup", "worldcup"),
    ("fifa world cup qualif", "qualifier"),
]


def bucket_tournament(name: str) -> str:
    n = str(name).lower()
    bucket = "friendly"
    for needle, b in _TOURNEY_BUCKET:
        if needle in n:
            bucket = b  # later, more-specific needles win
    return bucket


def normalize_results(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    for c in ["home_team", "away_team"]:
        out[c] = out[c].astype(str).str.strip()
    out["tournament"] = out["tournament"].map(bucket_tournament)
    if out["neutral"].dtype == object:
        out["neutral"] = out["neutral"].astype(str).str.lower().isin(["true", "1", "yes"])
    out["neutral"] = out["neutral"].astype(bool)
    # Drop unplayed/scheduled matches (the dataset ships future fixtures with NaN scores).
    out["home_score"] = pd.to_numeric(out["home_score"], errors="coerce")
    out["away_score"] = pd.to_numeric(out["away_score"], errors="coerce")
    out = out.dropna(subset=["home_score", "away_score"])
    out["home_score"] = out["home_score"].astype(int)
    out["away_score"] = out["away_score"].astype(int)
    return out.sort_values("date").reset_index(drop=True)[REQUIRED_COLS]


def load_results(path) -> pd.DataFrame:
    """Load a real Kaggle results CSV from disk and normalize it."""
    return normalize_results(pd.read_csv(path))
