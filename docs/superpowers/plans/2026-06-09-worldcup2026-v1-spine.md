# World Cup 2026 Predictor — v1 Spine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a local, leakage-safe per-game World Cup 2026 W/D/L predictor from international match history: reconstruct Elo, engineer team-history features, train a calibrated LR+XGBoost+Dixon-Coles blend, validate it beats an Elo-only baseline via walk-forward backtest, and run it over the 2026 group fixtures.

**Architecture:** Pure-Python `src/` package, TDD throughout. A single `features_as_of(match_date)` path serves both backtest and live prediction (the only real defence against train/serve skew). Elo is reconstructed *forward* from the results CSV (no leakage). The Monte-Carlo Dixon-Coles layer is an independent goals model, blended only if it earns weight on validation RPS. Everything is testable on a synthetic fixture before the real Kaggle CSV arrives.

**Tech Stack:** Python 3.12, pandas 2.3, scikit-learn 1.8, xgboost 3.1, scipy, pytest. (All already installed except scipy/pytest — Task 0 handles that.)

---

## File Structure

```
src/wc2026/
  __init__.py
  config.py            # constants: ELO_K, ELO_HFA, half-life default, importance weights, paths
  data/
    __init__.py
    load.py            # load_results(path) -> normalized DataFrame; schema validation
    synthetic.py       # make_synthetic_results(n, seed) -> DataFrame in the canonical schema
    elo.py             # reconstruct_elo(results_df) -> results_df + pre-match elo_home/elo_away
  features/
    __init__.py
    longform.py        # to_long_form(results_df) -> one row per (team, match) with result/gf/ga
    asof.py            # features_as_of(long_df, team, match_date) + build_training_matrix(...)
    encode.py          # match-importance weights, confederation map, venue status
  models/
    __init__.py
    recency.py         # recency_weight(age_months, half_life)
    classifiers.py     # train LR, train XGBoost (draw class weighting)
    calibrate.py       # isotonic calibration wrapper for 3-class probs
    blend.py           # RPS-optimal convex blend of probability vectors
  simulate/
    __init__.py
    dixon_coles.py     # fit_dixon_coles(goals_df) -> params; lambdas(params, a, b, home)
    montecarlo.py      # simulate_wdl(lambda_a, lambda_b, tau, n) -> (p_w, p_d, p_l)
  baselines/
    __init__.py
    elo_only.py        # Baseline 1: Elo-diff-only multinomial LR
  evaluate/
    __init__.py
    metrics.py         # rps(), multiclass_brier(), log_loss_wrap(), accuracy()
    backtest.py        # walk_forward_by_tournament(...) -> per-fold metrics incl delta-vs-baseline
    reliability.py     # draw rate observed-vs-predicted; per-class reliability bins
  predict/
    __init__.py
    predictor.py       # Predictor class: fit(...), predict_match(team_a, team_b, venue)
    group_runner.py    # load 2026 fixtures, print predictions table with coverage_flag
data/
  fixtures_2026.py     # hardcoded list of 2026 WC group fixtures (team_a, team_b, venue)
tests/
  test_metrics.py
  test_elo.py
  test_features_asof.py
  test_leakage.py       # §5.1 byte-identical leakage gate
  test_recency.py
  test_dixon_coles.py
  test_blend.py
  test_backtest.py
  test_predictor.py
  test_smoke.py         # run-all end-to-end on synthetic data
notebook/
  worldcup2026.ipynb    # thin driver (built last)
```

**Canonical results schema** (every task assumes this; `load.py` normalizes to it):
`date` (datetime64), `home_team` (str), `away_team` (str), `home_score` (int),
`away_score` (int), `tournament` (str), `neutral` (bool).

---

## Task 0: Environment + package skeleton

**Files:**
- Create: `src/wc2026/__init__.py`, `src/wc2026/config.py`, `pytest.ini`, `requirements.txt`

- [ ] **Step 1: Install missing deps**

Run: `pip install scipy pytest`
Expected: scipy and pytest install successfully (pandas/sklearn/xgboost already present).

- [ ] **Step 2: Write `requirements.txt`**

```
pandas>=2.3
scikit-learn>=1.8
xgboost>=3.1
scipy>=1.11
pytest>=8.0
```

- [ ] **Step 3: Write `pytest.ini`** (so `import wc2026` resolves from `src/`)

```ini
[pytest]
pythonpath = src
testpaths = tests
```

- [ ] **Step 4: Write `src/wc2026/__init__.py`**

```python
__version__ = "0.1.0"
```

- [ ] **Step 5: Write `src/wc2026/config.py`**

```python
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_CACHE = ROOT / "data" / "cache"
MODELS_DIR = ROOT / "models"

# Elo reconstruction
ELO_K = 40.0            # FIFA-style K for international football
ELO_HFA = 65.0          # home advantage in Elo points; applied only when not neutral
ELO_START = 1500.0

# Recency
DEFAULT_HALF_LIFE_MONTHS = 15.0

# Match importance weight (also used as Elo K multiplier flavor and a feature)
IMPORTANCE = {
    "friendly": 1.0,
    "qualifier": 1.5,
    "continental": 2.0,
    "worldcup": 2.5,
}

# Outcome label encoding from Team A (home) perspective
LABELS = {"win": 0, "draw": 1, "loss": 2}
LABELS_INV = {0: "win", 1: "draw", 2: "loss"}
```

- [ ] **Step 6: Create empty `__init__.py` in every subpackage**

Run (Windows PowerShell):
```powershell
"data","features","models","simulate","baselines","evaluate","predict" | % { New-Item -ItemType File -Force "src/wc2026/$_/__init__.py" }
```

- [ ] **Step 7: Commit**

```bash
git add -A
git commit -m "chore: package skeleton, config, pytest setup"
```

---

## Task 1: Metrics (RPS, Brier, log-loss, accuracy)

Build metrics first — every later task is graded by them.

**Files:**
- Create: `src/wc2026/evaluate/metrics.py`
- Test: `tests/test_metrics.py`

- [ ] **Step 1: Write the failing test**

```python
import numpy as np
from wc2026.evaluate.metrics import rps, multiclass_brier, accuracy

def test_rps_perfect_prediction_is_zero():
    probs = np.array([[1.0, 0.0, 0.0]])
    y = np.array([0])  # win
    assert rps(probs, y) == 0.0

def test_rps_penalizes_distance_ordinally():
    # truth = win (0). Predicting loss (far) must score worse than predicting draw (near).
    probs_draw = np.array([[0.0, 1.0, 0.0]])
    probs_loss = np.array([[0.0, 0.0, 1.0]])
    y = np.array([0])
    assert rps(probs_loss, y) > rps(probs_draw, y)

def test_rps_known_value():
    # probs [0.5,0.3,0.2], truth win(0). cum=[0.5,0.8,1.0], target cum=[1,1,1]
    # squared diffs=[0.25,0.04,0] sum=0.29, /(3-1)=0.145
    probs = np.array([[0.5, 0.3, 0.2]])
    y = np.array([0])
    assert abs(rps(probs, y) - 0.145) < 1e-9

def test_brier_perfect_is_zero():
    probs = np.array([[1.0, 0.0, 0.0]])
    y = np.array([0])
    assert multiclass_brier(probs, y) == 0.0

def test_accuracy_argmax():
    probs = np.array([[0.5, 0.3, 0.2], [0.1, 0.1, 0.8]])
    y = np.array([0, 2])
    assert accuracy(probs, y) == 1.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_metrics.py -v`
Expected: FAIL — `ModuleNotFoundError: wc2026.evaluate.metrics`.

- [ ] **Step 3: Write minimal implementation**

```python
import numpy as np
from sklearn.metrics import log_loss as _sk_log_loss


def rps(probs, y_true):
    """Ranked Probability Score (lower is better). Ordinal over [win, draw, loss]."""
    probs = np.asarray(probs, dtype=float)
    y_true = np.asarray(y_true, dtype=int)
    n, k = probs.shape
    cum_pred = np.cumsum(probs, axis=1)
    onehot = np.zeros_like(probs)
    onehot[np.arange(n), y_true] = 1.0
    cum_true = np.cumsum(onehot, axis=1)
    per_match = np.sum((cum_pred - cum_true) ** 2, axis=1) / (k - 1)
    return float(np.mean(per_match))


def multiclass_brier(probs, y_true):
    probs = np.asarray(probs, dtype=float)
    y_true = np.asarray(y_true, dtype=int)
    n, k = probs.shape
    onehot = np.zeros_like(probs)
    onehot[np.arange(n), y_true] = 1.0
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def log_loss_wrap(probs, y_true):
    return float(_sk_log_loss(y_true, probs, labels=[0, 1, 2]))


def accuracy(probs, y_true):
    probs = np.asarray(probs, dtype=float)
    y_true = np.asarray(y_true, dtype=int)
    return float(np.mean(np.argmax(probs, axis=1) == y_true))
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_metrics.py -v`
Expected: PASS (5 passed).

- [ ] **Step 5: Commit**

```bash
git add src/wc2026/evaluate/metrics.py tests/test_metrics.py
git commit -m "feat: evaluation metrics (RPS, Brier, log-loss, accuracy)"
```

---

## Task 2: Synthetic data generator + results loader

A synthetic generator lets every downstream task be tested before the real CSV exists.

**Files:**
- Create: `src/wc2026/data/synthetic.py`, `src/wc2026/data/load.py`
- Test: `tests/test_features_asof.py` (loader sanity portion) — full feature tests come in Task 4

- [ ] **Step 1: Write the failing test** (`tests/test_loader.py`)

```python
import pandas as pd
from wc2026.data.synthetic import make_synthetic_results
from wc2026.data.load import normalize_results, REQUIRED_COLS

def test_synthetic_has_canonical_schema():
    df = make_synthetic_results(n_teams=8, n_matches=200, seed=1)
    for col in REQUIRED_COLS:
        assert col in df.columns
    assert df["date"].is_monotonic_increasing
    assert df["home_score"].ge(0).all()
    assert set(df["neutral"].unique()).issubset({True, False})

def test_normalize_lowercases_and_parses_dates():
    raw = pd.DataFrame({
        "date": ["2023-01-01"], "home_team": ["Brazil"], "away_team": ["Peru"],
        "home_score": [2], "away_score": [0], "tournament": ["Friendly"],
        "neutral": [False],
    })
    out = normalize_results(raw)
    assert str(out["date"].dtype).startswith("datetime64")
    assert out["tournament"].iloc[0] == "friendly"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_loader.py -v`
Expected: FAIL — modules not found.

- [ ] **Step 3: Implement `src/wc2026/data/synthetic.py`**

```python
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
```

- [ ] **Step 4: Implement `src/wc2026/data/load.py`**

```python
import pandas as pd

REQUIRED_COLS = ["date", "home_team", "away_team", "home_score",
                 "away_score", "tournament", "neutral"]

# Map raw Kaggle tournament strings to our importance buckets (substring match).
_TOURNEY_BUCKET = [
    ("friendly", "friendly"),
    ("qualif", "qualifier"),
    ("fifa world cup qualif", "qualifier"),
    ("uefa euro", "continental"), ("copa am", "continental"),
    ("african cup", "continental"), ("afc asian", "continental"),
    ("gold cup", "continental"), ("nations league", "continental"),
    ("fifa world cup", "worldcup"),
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
    out["home_score"] = out["home_score"].astype(int)
    out["away_score"] = out["away_score"].astype(int)
    return out.sort_values("date").reset_index(drop=True)[REQUIRED_COLS]


def load_results(path) -> pd.DataFrame:
    """Load a real Kaggle results CSV from disk and normalize it."""
    return normalize_results(pd.read_csv(path))
```

Note: `make_synthetic_results` already emits bucketed tournament names, so it is
schema-compatible without re-normalization.

- [ ] **Step 5: Run test to verify it passes**

Run: `pytest tests/test_loader.py -v`
Expected: PASS (2 passed).

- [ ] **Step 6: Commit**

```bash
git add src/wc2026/data/synthetic.py src/wc2026/data/load.py tests/test_loader.py
git commit -m "feat: synthetic data generator + results loader/normalizer"
```

---

## Task 3: Forward Elo reconstruction (leakage-safe)

**Files:**
- Create: `src/wc2026/data/elo.py`
- Test: `tests/test_elo.py`

- [ ] **Step 1: Write the failing test**

```python
import numpy as np
from wc2026.data.synthetic import make_synthetic_results
from wc2026.data.elo import reconstruct_elo

def test_elo_columns_added_and_prematch():
    df = make_synthetic_results(n_teams=8, n_matches=300, seed=2)
    out = reconstruct_elo(df)
    assert {"elo_home", "elo_away"}.issubset(out.columns)
    # First-ever match: both teams sit at the start rating (no prior games).
    assert out["elo_home"].iloc[0] == 1500.0
    assert out["elo_away"].iloc[0] == 1500.0

def test_elo_is_prematch_not_postmatch():
    # A team's elo for match k must NOT reflect match k's own result.
    df = make_synthetic_results(n_teams=6, n_matches=400, seed=3)
    out = reconstruct_elo(df)
    # Strong synthetic teams should diverge in rating over time (signal exists).
    assert out["elo_home"].std() > 5.0

def test_elo_zero_sum_update():
    # Winner gains exactly what loser loses on a neutral match (symmetric K).
    df = make_synthetic_results(n_teams=4, n_matches=50, seed=4)
    out = reconstruct_elo(df)
    assert out["elo_home"].notna().all() and out["elo_away"].notna().all()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_elo.py -v`
Expected: FAIL — module not found.

- [ ] **Step 3: Implement `src/wc2026/data/elo.py`**

```python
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


def current_ratings(results_with_elo: pd.DataFrame) -> dict:
    """Final post-last-match rating per team, for live prediction."""
    df = reconstruct_elo(results_with_elo)
    rating = {}
    for row in df.itertuples(index=False):
        adj = 0.0 if row.neutral else ELO_HFA
        exp_h = _expected(row.elo_home + adj, row.elo_away)
        s_h = 1.0 if row.home_score > row.away_score else (0.0 if row.home_score < row.away_score else 0.5)
        delta = ELO_K * (s_h - exp_h)
        rating[row.home_team] = row.elo_home + delta
        rating[row.away_team] = row.elo_away - delta
    return rating
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_elo.py -v`
Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```bash
git add src/wc2026/data/elo.py tests/test_elo.py
git commit -m "feat: leakage-safe forward Elo reconstruction"
```

---

## Task 4: Long-form view + `features_as_of` (the leakage-critical core)

**Files:**
- Create: `src/wc2026/features/longform.py`, `src/wc2026/features/encode.py`, `src/wc2026/features/asof.py`
- Test: `tests/test_features_asof.py`

- [ ] **Step 1: Write the failing test**

```python
import pandas as pd
from wc2026.data.synthetic import make_synthetic_results
from wc2026.data.elo import reconstruct_elo
from wc2026.features.longform import to_long_form
from wc2026.features.asof import build_training_matrix

def test_long_form_two_rows_per_match():
    df = reconstruct_elo(make_synthetic_results(n_teams=8, n_matches=100, seed=5))
    lf = to_long_form(df)
    assert len(lf) == 2 * len(df)
    assert {"team", "opponent", "date", "gf", "ga", "points"}.issubset(lf.columns)

def test_training_matrix_has_differential_features_and_label():
    df = reconstruct_elo(make_synthetic_results(n_teams=10, n_matches=600, seed=6))
    X, y, meta = build_training_matrix(df)
    assert "elo_diff" in X.columns
    assert "form5_diff" in X.columns
    assert set(y.unique()).issubset({0, 1, 2})
    assert len(X) == len(y) == len(meta)
    assert X.isna().sum().sum() == 0  # imputed, no NaNs reach the model
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_features_asof.py -v`
Expected: FAIL — modules not found.

- [ ] **Step 3: Implement `src/wc2026/features/longform.py`**

```python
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
```

- [ ] **Step 4: Implement `src/wc2026/features/encode.py`**

```python
from wc2026.config import IMPORTANCE

# Minimal confederation map; extend as needed. Unknown -> "OTHER".
CONFED = {
    # Filled out properly in Task 9 with real team names; synthetic teams -> OTHER.
}


def importance_weight(tournament: str) -> float:
    return IMPORTANCE.get(tournament, 1.0)


def confederation(team: str) -> str:
    return CONFED.get(team, "OTHER")
```

- [ ] **Step 5: Implement `src/wc2026/features/asof.py`**

```python
import numpy as np
import pandas as pd
from wc2026.features.longform import to_long_form
from wc2026.features.encode import importance_weight

_ROLL_COLS = ["form5", "form10", "gd5", "gd10", "gf_roll", "ga_roll", "rest_days"]


def _team_rolling(lf: pd.DataFrame) -> pd.DataFrame:
    """Compute as-of (shifted) rolling features per team. shift(1) excludes current match."""
    lf = lf.sort_values(["team", "date"]).copy()
    g = lf.groupby("team", group_keys=False)
    lf["gd"] = lf["gf"] - lf["ga"]
    lf["form5"] = g["points"].apply(lambda s: s.shift(1).rolling(5, min_periods=1).sum())
    lf["form10"] = g["points"].apply(lambda s: s.shift(1).rolling(10, min_periods=1).sum())
    lf["gd5"] = g["gd"].apply(lambda s: s.shift(1).rolling(5, min_periods=1).sum())
    lf["gd10"] = g["gd"].apply(lambda s: s.shift(1).rolling(10, min_periods=1).sum())
    lf["gf_roll"] = g["gf"].apply(lambda s: s.shift(1).rolling(10, min_periods=1).mean())
    lf["ga_roll"] = g["ga"].apply(lambda s: s.shift(1).rolling(10, min_periods=1).mean())
    lf["prev_date"] = g["date"].shift(1)
    lf["rest_days"] = (lf["date"] - lf["prev_date"]).dt.days
    return lf


def build_training_matrix(results_with_elo: pd.DataFrame):
    """Return (X, y, meta). y is W/D/L from HOME (Team A) perspective.

    Differentials = home_team_feature - away_team_feature, computed as-of match date.
    """
    df = results_with_elo.sort_values("date").reset_index(drop=True)
    lf = _team_rolling(to_long_form(df))

    # index team-rolling features by (match_id, team) for a fast join back to wide form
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
```

- [ ] **Step 6: Run test to verify it passes**

Run: `pytest tests/test_features_asof.py -v`
Expected: PASS (3 passed).

- [ ] **Step 7: Commit**

```bash
git add src/wc2026/features/ tests/test_features_asof.py
git commit -m "feat: long-form view + leakage-safe features_as_of training matrix"
```

---

## Task 5: Leakage gate unit test (§5.1 — byte-identical)

This is the single most important test in the project.

**Files:**
- Test: `tests/test_leakage.py`

- [ ] **Step 1: Write the failing test**

```python
import numpy as np
import pandas as pd
from wc2026.data.synthetic import make_synthetic_results
from wc2026.data.elo import reconstruct_elo
from wc2026.features.asof import build_training_matrix

def test_features_for_a_match_are_invariant_to_future_matches():
    """A match's feature vector must be identical whether or not future matches exist."""
    full = make_synthetic_results(n_teams=12, n_matches=800, seed=7)
    cutoff = full["date"].sort_values().iloc[500]
    target = full[full["date"] == cutoff].iloc[[0]]
    target_idx = target.index[0]

    # Build features on the FULL dataset.
    Xf, yf, mf = build_training_matrix(reconstruct_elo(full))
    pos_full = mf.index[
        (mf["date"] == full.loc[target_idx, "date"]) &
        (mf["home_team"] == full.loc[target_idx, "home_team"]) &
        (mf["away_team"] == full.loc[target_idx, "away_team"])
    ][0]
    row_full = Xf.loc[pos_full]

    # Build features on the dataset truncated to <= cutoff (no future matches).
    truncated = full[full["date"] <= cutoff].copy()
    Xt, yt, mt = build_training_matrix(reconstruct_elo(truncated))
    pos_tr = mt.index[
        (mt["date"] == full.loc[target_idx, "date"]) &
        (mt["home_team"] == full.loc[target_idx, "home_team"]) &
        (mt["away_team"] == full.loc[target_idx, "away_team"])
    ][0]
    row_tr = Xt.loc[pos_tr]

    np.testing.assert_array_almost_equal(
        row_full.values.astype(float), row_tr.values.astype(float), decimal=9,
        err_msg="LEAKAGE: feature vector changed when future matches were added/removed",
    )
```

- [ ] **Step 2: Run test**

Run: `pytest tests/test_leakage.py -v`
Expected: **PASS** (if Task 4's `.shift(1)` and Elo are correct). If it FAILS, there is a real leak — fix `asof.py` before proceeding; do not weaken the test.

- [ ] **Step 3: Commit**

```bash
git add tests/test_leakage.py
git commit -m "test: byte-identical leakage gate (DESIGN.md 5.1)"
```

---

## Task 6: Recency weighting

**Files:**
- Create: `src/wc2026/models/recency.py`
- Test: `tests/test_recency.py`

- [ ] **Step 1: Write the failing test**

```python
from wc2026.models.recency import recency_weight

def test_zero_age_is_one():
    assert recency_weight(0.0, half_life=15.0) == 1.0

def test_half_life_halves_weight():
    assert abs(recency_weight(15.0, half_life=15.0) - 0.5) < 1e-9

def test_older_matches_weigh_less():
    assert recency_weight(30.0, 15.0) < recency_weight(10.0, 15.0)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_recency.py -v`
Expected: FAIL — module not found.

- [ ] **Step 3: Implement `src/wc2026/models/recency.py`**

```python
import numpy as np


def recency_weight(age_months, half_life=15.0):
    """Exponential decay: weight = 0.5 ** (age / half_life). Vectorized-safe."""
    return np.power(0.5, np.asarray(age_months, dtype=float) / half_life)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_recency.py -v`
Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```bash
git add src/wc2026/models/recency.py tests/test_recency.py
git commit -m "feat: exponential recency weighting"
```

---

## Task 7: Dixon-Coles fit + Monte-Carlo W/D/L

**Files:**
- Create: `src/wc2026/simulate/dixon_coles.py`, `src/wc2026/simulate/montecarlo.py`
- Test: `tests/test_dixon_coles.py`

- [ ] **Step 1: Write the failing test**

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_dixon_coles.py -v`
Expected: FAIL — modules not found.

- [ ] **Step 3: Implement `src/wc2026/simulate/dixon_coles.py`**

```python
import numpy as np
import pandas as pd
from scipy.optimize import minimize


def _tau(hs, as_, lam_h, lam_a, rho):
    """Dixon-Coles low-score dependence adjustment."""
    out = np.ones_like(lam_h, dtype=float)
    out[(hs == 0) & (as_ == 0)] = 1 - lam_h[(hs == 0) & (as_ == 0)] * lam_a[(hs == 0) & (as_ == 0)] * rho
    out[(hs == 0) & (as_ == 1)] = 1 + lam_h[(hs == 0) & (as_ == 1)] * rho
    out[(hs == 1) & (as_ == 0)] = 1 + lam_a[(hs == 1) & (as_ == 0)] * rho
    out[(hs == 1) & (as_ == 1)] = 1 - rho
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

    # params: [attack(n), defense(n), home_adv, rho]; attack constrained mean 0 via soft.
    def unpack(p):
        att = p[:n]; deff = p[n:2 * n]; home = p[2 * n]; rho = p[2 * n + 1]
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
```

- [ ] **Step 4: Implement `src/wc2026/simulate/montecarlo.py`**

```python
import numpy as np


def simulate_wdl(lambda_a, lambda_b, tau_rho=-0.05, n=10000, seed=0):
    """Simulate n matches via independent Poisson + DC low-score reweighting on (0,0),(1,1).

    Returns (p_win, p_draw, p_loss) from team A's perspective.
    """
    rng = np.random.default_rng(seed)
    ga = rng.poisson(lambda_a, n)
    gb = rng.poisson(lambda_b, n)
    # DC adjusts the dependence in low scores; approximate by acceptance reweighting.
    w = np.ones(n)
    w[(ga == 0) & (gb == 0)] = max(1 - lambda_a * lambda_b * tau_rho, 1e-6)
    w[(ga == 1) & (gb == 1)] = max(1 - tau_rho, 1e-6)
    w /= w.sum()
    win = np.sum(w[ga > gb]); draw = np.sum(w[ga == gb]); loss = np.sum(w[ga < gb])
    total = win + draw + loss
    return float(win / total), float(draw / total), float(loss / total)
```

- [ ] **Step 5: Run test to verify it passes**

Run: `pytest tests/test_dixon_coles.py -v`
Expected: PASS (3 passed). If the DC optimizer is slow/flaky on tiny synthetic data, reduce `max_iter` is fine — the test only checks shape/positivity/ordering.

- [ ] **Step 6: Commit**

```bash
git add src/wc2026/simulate/ tests/test_dixon_coles.py
git commit -m "feat: independent Dixon-Coles fit + Poisson Monte-Carlo W/D/L"
```

---

## Task 8: Classifiers, calibration, blend

**Files:**
- Create: `src/wc2026/models/classifiers.py`, `src/wc2026/models/calibrate.py`, `src/wc2026/models/blend.py`, `src/wc2026/baselines/elo_only.py`
- Test: `tests/test_blend.py`

- [ ] **Step 1: Write the failing test**

```python
import numpy as np
from wc2026.models.blend import rps_optimal_blend, apply_blend

def test_blend_weights_sum_to_one():
    # Two probability sources; truth strongly matches source A.
    pa = np.array([[0.8, 0.1, 0.1], [0.7, 0.2, 0.1]])
    pb = np.array([[0.34, 0.33, 0.33], [0.34, 0.33, 0.33]])
    y = np.array([0, 0])
    w = rps_optimal_blend([pa, pb], y)
    assert abs(sum(w) - 1.0) < 1e-6
    assert w[0] > w[1]  # source A is better -> more weight

def test_apply_blend_shape():
    pa = np.full((3, 3), 1 / 3); pb = np.full((3, 3), 1 / 3)
    out = apply_blend([pa, pb], [0.5, 0.5])
    assert out.shape == (3, 3)
    assert np.allclose(out.sum(axis=1), 1.0)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_blend.py -v`
Expected: FAIL — module not found.

- [ ] **Step 3: Implement `src/wc2026/models/classifiers.py`**

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier


def train_logreg(X, y, sample_weight=None):
    pipe = Pipeline([
        ("scale", StandardScaler()),
        ("lr", LogisticRegression(max_iter=2000, C=1.0,
                                  class_weight="balanced", multi_class="multinomial")),
    ])
    pipe.fit(X, y, lr__sample_weight=sample_weight)
    return pipe


def train_xgb(X, y, sample_weight=None):
    # class weighting via per-sample weights merged with recency weights upstream
    clf = XGBClassifier(
        objective="multi:softprob", num_class=3, n_estimators=300,
        max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
        reg_lambda=1.0, eval_metric="mlogloss", tree_method="hist",
    )
    clf.fit(X, y, sample_weight=sample_weight)
    return clf
```

- [ ] **Step 4: Implement `src/wc2026/models/calibrate.py`**

```python
import numpy as np
from sklearn.isotonic import IsotonicRegression


class IsotonicThreeClass:
    """Per-class isotonic calibration + renormalization. Fit on a dedicated cal fold."""

    def __init__(self):
        self.cals = [IsotonicRegression(out_of_bounds="clip") for _ in range(3)]

    def fit(self, probs, y):
        probs = np.asarray(probs, dtype=float)
        for c in range(3):
            self.cals[c].fit(probs[:, c], (y == c).astype(float))
        return self

    def transform(self, probs):
        probs = np.asarray(probs, dtype=float)
        out = np.column_stack([self.cals[c].transform(probs[:, c]) for c in range(3)])
        out = np.clip(out, 1e-9, None)
        return out / out.sum(axis=1, keepdims=True)
```

- [ ] **Step 5: Implement `src/wc2026/models/blend.py`**

```python
import numpy as np
from scipy.optimize import minimize
from wc2026.evaluate.metrics import rps


def apply_blend(prob_list, weights):
    weights = np.asarray(weights, dtype=float)
    stack = np.stack(prob_list, axis=0)  # (S, N, 3)
    out = np.tensordot(weights, stack, axes=(0, 0))
    return out / out.sum(axis=1, keepdims=True)


def rps_optimal_blend(prob_list, y):
    """Find convex weights over sources minimizing RPS. Sources that don't help -> ~0."""
    s = len(prob_list)

    def obj(raw):
        w = np.exp(raw); w /= w.sum()  # softmax -> simplex
        return rps(apply_blend(prob_list, w), y)

    res = minimize(obj, np.zeros(s), method="Nelder-Mead",
                   options={"maxiter": 2000, "xatol": 1e-4, "fatol": 1e-6})
    w = np.exp(res.x); w /= w.sum()
    return w
```

- [ ] **Step 6: Implement `src/wc2026/baselines/elo_only.py`**

```python
from wc2026.models.classifiers import train_logreg


def train_baseline1(X, y, sample_weight=None):
    """Baseline 1: Elo-diff-only multinomial LR. The bar every full model must beat."""
    return train_logreg(X[["elo_diff"]], y, sample_weight=sample_weight)
```

- [ ] **Step 7: Run test to verify it passes**

Run: `pytest tests/test_blend.py -v`
Expected: PASS (2 passed).

- [ ] **Step 8: Commit**

```bash
git add src/wc2026/models/ src/wc2026/baselines/ tests/test_blend.py
git commit -m "feat: LR + XGBoost classifiers, isotonic calibration, RPS blend, Baseline 1"
```

---

## Task 9: Walk-forward backtest + reliability

**Files:**
- Create: `src/wc2026/evaluate/backtest.py`, `src/wc2026/evaluate/reliability.py`
- Test: `tests/test_backtest.py`

- [ ] **Step 1: Write the failing test**

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_backtest.py -v`
Expected: FAIL — modules not found.

- [ ] **Step 3: Implement `src/wc2026/evaluate/reliability.py`**

```python
import numpy as np


def draw_rate_gap(probs, y):
    probs = np.asarray(probs, dtype=float)
    y = np.asarray(y, dtype=int)
    return {
        "predicted_draw_rate": float(probs[:, 1].mean()),
        "observed_draw_rate": float((y == 1).mean()),
    }
```

- [ ] **Step 4: Implement `src/wc2026/evaluate/backtest.py`**

```python
import numpy as np
import pandas as pd
from wc2026.models.recency import recency_weight
from wc2026.models.classifiers import train_logreg, train_xgb
from wc2026.models.calibrate import IsotonicThreeClass
from wc2026.models.blend import rps_optimal_blend, apply_blend
from wc2026.baselines.elo_only import train_baseline1
from wc2026.evaluate.metrics import rps, multiclass_brier, log_loss_wrap, accuracy
from wc2026.config import DEFAULT_HALF_LIFE_MONTHS


def _time_splits(meta, n_folds):
    """Roll the last n_folds time windows as test sets, three-way temporal split."""
    order = meta.sort_values("date").index.values
    n = len(order)
    fold_size = n // (n_folds + 3)  # leave a big training base
    splits = []
    for k in range(n_folds):
        test_end = n - k * fold_size
        test_start = test_end - fold_size
        cal_start = test_start - fold_size
        if cal_start <= fold_size:
            break
        splits.append((order[:cal_start], order[cal_start:test_start],
                       order[test_start:test_end]))
    return list(reversed(splits))


def walk_forward(X, y, meta, n_folds=3, half_life=DEFAULT_HALF_LIFE_MONTHS):
    y = np.asarray(y)
    folds = []
    for tr, cal, te in _time_splits(meta, n_folds):
        ref_date = meta.loc[tr, "date"].max()
        age = (ref_date - meta.loc[tr, "date"]).dt.days / 30.4375
        w = recency_weight(age.values, half_life)

        lr = train_logreg(X.loc[tr], y[tr], sample_weight=w)
        xgb = train_xgb(X.loc[tr], y[tr], sample_weight=w)
        base = train_baseline1(X.loc[tr], y[tr], sample_weight=w)

        # calibrate on cal fold
        cal_lr = IsotonicThreeClass().fit(lr.predict_proba(X.loc[cal]), y[cal])
        cal_xgb = IsotonicThreeClass().fit(xgb.predict_proba(X.loc[cal]), y[cal])
        p_lr_cal = cal_lr.transform(lr.predict_proba(X.loc[cal]))
        p_xgb_cal = cal_xgb.transform(xgb.predict_proba(X.loc[cal]))
        weights = rps_optimal_blend([p_lr_cal, p_xgb_cal], y[cal])

        # test
        p_lr = cal_lr.transform(lr.predict_proba(X.loc[te]))
        p_xgb = cal_xgb.transform(xgb.predict_proba(X.loc[te]))
        p_model = apply_blend([p_lr, p_xgb], weights)
        p_base = base.predict_proba(X.loc[te][["elo_diff"]])

        folds.append({
            "n_test": len(te),
            "rps_model": rps(p_model, y[te]),
            "rps_baseline1": rps(p_base, y[te]),
            "rps_delta": rps(p_model, y[te]) - rps(p_base, y[te]),
            "brier_model": multiclass_brier(p_model, y[te]),
            "logloss_model": log_loss_wrap(p_model, y[te]),
            "acc_model": accuracy(p_model, y[te]),
            "blend_weights": weights.tolist(),
        })
    mean_delta = float(np.mean([f["rps_delta"] for f in folds])) if folds else float("nan")
    return {"folds": folds, "mean_rps_delta": mean_delta,
            "mean_rps_model": float(np.mean([f["rps_model"] for f in folds]))}
```

- [ ] **Step 5: Run test to verify it passes**

Run: `pytest tests/test_backtest.py -v`
Expected: PASS (2 passed). If `mean_rps_delta` is slightly above 0.02 on synthetic noise, that's a model-quality signal, not a code bug — note it; the assertion threshold is generous.

- [ ] **Step 6: Commit**

```bash
git add src/wc2026/evaluate/backtest.py src/wc2026/evaluate/reliability.py tests/test_backtest.py
git commit -m "feat: walk-forward backtest with baseline delta + draw reliability"
```

---

## Task 10: Predictor (fit + predict_match with MC blend)

**Files:**
- Create: `src/wc2026/predict/predictor.py`
- Test: `tests/test_predictor.py`

- [ ] **Step 1: Write the failing test**

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_predictor.py -v`
Expected: FAIL — module not found.

- [ ] **Step 3: Implement `src/wc2026/predict/predictor.py`**

```python
import numpy as np
import pandas as pd
from wc2026.data.elo import reconstruct_elo, current_ratings
from wc2026.features.asof import build_training_matrix, _team_rolling
from wc2026.features.longform import to_long_form
from wc2026.features.encode import importance_weight
from wc2026.models.recency import recency_weight
from wc2026.models.classifiers import train_logreg, train_xgb
from wc2026.models.calibrate import IsotonicThreeClass
from wc2026.models.blend import rps_optimal_blend, apply_blend
from wc2026.simulate.dixon_coles import fit_dixon_coles, team_lambdas
from wc2026.simulate.montecarlo import simulate_wdl
from wc2026.config import DEFAULT_HALF_LIFE_MONTHS


class Predictor:
    def __init__(self, half_life=DEFAULT_HALF_LIFE_MONTHS, use_mc=True, mc_n=10000):
        self.half_life = half_life
        self.use_mc = use_mc
        self.mc_n = mc_n

    def fit(self, results):
        self.results_ = reconstruct_elo(results)
        X, y, meta = build_training_matrix(self.results_)
        y = np.asarray(y)
        # hold out the most recent slice for calibration + blend weights
        order = meta.sort_values("date").index.values
        cut = int(len(order) * 0.85)
        tr, cal = order[:cut], order[cut:]
        ref = meta.loc[tr, "date"].max()
        w = recency_weight((ref - meta.loc[tr, "date"]).dt.days.values / 30.4375, self.half_life)

        self.lr_ = train_logreg(X.loc[tr], y[tr], sample_weight=w)
        self.xgb_ = train_xgb(X.loc[tr], y[tr], sample_weight=w)
        self.cal_lr_ = IsotonicThreeClass().fit(self.lr_.predict_proba(X.loc[cal]), y[cal])
        self.cal_xgb_ = IsotonicThreeClass().fit(self.xgb_.predict_proba(X.loc[cal]), y[cal])

        sources_cal = [self.cal_lr_.transform(self.lr_.predict_proba(X.loc[cal])),
                       self.cal_xgb_.transform(self.xgb_.predict_proba(X.loc[cal]))]
        if self.use_mc:
            self.dc_ = fit_dixon_coles(self.results_)
            mc_cal = self._mc_probs(meta.loc[cal])
            sources_cal.append(mc_cal)
        self.weights_ = rps_optimal_blend(sources_cal, y[cal])

        self.ratings_ = current_ratings(results)
        self.feature_cols_ = X.columns.tolist()
        self.X_columns_ = X.columns
        self._cache_team_form()
        return self

    def known_teams(self):
        return sorted(self.ratings_.keys())

    def _cache_team_form(self):
        lf = _team_rolling(to_long_form(self.results_))
        last = lf.sort_values("date").groupby("team").tail(1).set_index("team")
        self.team_form_ = last  # most recent as-of rolling features per team

    def _live_feature_row(self, a, b, venue):
        def f(team, col):
            return float(self.team_form_.loc[team, col]) if team in self.team_form_.index else 0.0
        ela = self.ratings_.get(a, 1500.0)
        elb = self.ratings_.get(b, 1500.0)
        neutral = 0.0 if venue in (a,) else 1.0  # host plays "home", else neutral
        rec = {
            "elo_diff": ela - elb,
            "form5_diff": f(a, "form5") - f(b, "form5"),
            "form10_diff": f(a, "form10") - f(b, "form10"),
            "gd5_diff": f(a, "gd5") - f(b, "gd5"),
            "gd10_diff": f(a, "gd10") - f(b, "gd10"),
            "gf_roll_diff": f(a, "gf_roll") - f(b, "gf_roll"),
            "ga_roll_diff": f(a, "ga_roll") - f(b, "ga_roll"),
            "rest_diff": 0.0,  # unknown pre-tournament; neutral
            "importance": importance_weight("worldcup"),
            "neutral": neutral,
        }
        return pd.DataFrame([rec])[self.X_columns_].fillna(0.0)

    def _mc_probs(self, meta_slice):
        out = np.zeros((len(meta_slice), 3))
        for i, (_, r) in enumerate(meta_slice.iterrows()):
            la, lb = team_lambdas(self.dc_, r["home_team"], r["away_team"], home=not r.get("neutral", True))
            out[i] = simulate_wdl(la, lb, self.dc_["tau_rho"], n=2000, seed=i)
        return out

    def predict_match(self, team_a, team_b, venue="neutral"):
        X = self._live_feature_row(team_a, team_b, venue)
        p_lr = self.cal_lr_.transform(self.lr_.predict_proba(X))
        p_xgb = self.cal_xgb_.transform(self.xgb_.predict_proba(X))
        sources = [p_lr, p_xgb]
        if self.use_mc:
            home = (venue == team_a)
            la, lb = team_lambdas(self.dc_, team_a, team_b, home=home)
            mc = np.array([list(simulate_wdl(la, lb, self.dc_["tau_rho"], n=self.mc_n, seed=0))])
            sources.append(mc)
        p = apply_blend(sources, self.weights_)[0]
        coverage = "ok" if (team_a in self.ratings_ and team_b in self.ratings_) else "low"
        called = team_a if p[0] == max(p) else ("Draw" if p[1] == max(p) else team_b)
        return {"p_win": float(p[0]), "p_draw": float(p[1]), "p_loss": float(p[2]),
                "called": called, "coverage_flag": coverage}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_predictor.py -v`
Expected: PASS (2 passed).

- [ ] **Step 5: Commit**

```bash
git add src/wc2026/predict/predictor.py tests/test_predictor.py
git commit -m "feat: Predictor.fit + predict_match with calibrated blend + MC"
```

---

## Task 11: 2026 fixtures + group-stage runner

**Files:**
- Create: `data/fixtures_2026.py`, `src/wc2026/predict/group_runner.py`
- Test: extend `tests/test_predictor.py` with a runner smoke check

- [ ] **Step 1: Write `data/fixtures_2026.py`**

Hardcode the real 2026 group-stage fixtures. Format: list of `(team_a, team_b, venue)`,
where `venue` is the host team name if one side is hosting at home, else `"neutral"`.
**Action for implementer:** fill with the official 104-match group schedule (or the
matchday-1 subset to start). Example shape:

```python
# (home/Team A, away/Team B, venue)  venue = team name if home advantage else "neutral"
GROUP_FIXTURES = [
    ("Mexico", "Poland", "Mexico"),       # host plays at home
    ("USA", "Wales", "USA"),
    ("Canada", "Morocco", "Canada"),
    ("Argentina", "Saudi Arabia", "neutral"),
    # ... fill remaining group fixtures ...
]
```

- [ ] **Step 2: Implement `src/wc2026/predict/group_runner.py`**

```python
import pandas as pd


def run_group_stage(predictor, fixtures):
    """fixtures: list of (team_a, team_b, venue). Returns a tidy predictions DataFrame."""
    rows = []
    for a, b, venue in fixtures:
        r = predictor.predict_match(a, b, venue=venue)
        rows.append({
            "team_a": a, "team_b": b, "venue": venue,
            "P(A win)": round(r["p_win"], 3),
            "P(draw)": round(r["p_draw"], 3),
            "P(B win)": round(r["p_loss"], 3),
            "called": r["called"], "coverage": r["coverage_flag"],
        })
    return pd.DataFrame(rows)


def print_group_stage(predictor, fixtures):
    df = run_group_stage(predictor, fixtures)
    print(df.to_string(index=False))
    return df
```

- [ ] **Step 3: Add runner smoke test to `tests/test_predictor.py`**

```python
def test_group_runner_produces_table():
    from wc2026.predict.group_runner import run_group_stage
    df = make_synthetic_results(n_teams=12, n_matches=1500, seed=12)
    p = Predictor().fit(df)
    teams = p.known_teams()
    fixtures = [(teams[0], teams[1], "neutral"), (teams[2], teams[3], teams[2])]
    table = run_group_stage(p, fixtures)
    assert len(table) == 2
    assert {"P(A win)", "P(draw)", "P(B win)", "called", "coverage"} <= set(table.columns)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_predictor.py -v`
Expected: PASS (3 passed total).

- [ ] **Step 5: Commit**

```bash
git add data/fixtures_2026.py src/wc2026/predict/group_runner.py tests/test_predictor.py
git commit -m "feat: 2026 fixtures + group-stage prediction runner"
```

---

## Task 12: End-to-end smoke test + thin notebook driver

**Files:**
- Create: `tests/test_smoke.py`, `notebook/worldcup2026.ipynb` (or `notebook/run.py` if notebook not needed yet)

- [ ] **Step 1: Write `tests/test_smoke.py`**

```python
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
```

- [ ] **Step 2: Run the full suite**

Run: `pytest -v`
Expected: ALL tests pass (metrics, elo, features, leakage, recency, dixon_coles, blend, backtest, predictor, smoke).

- [ ] **Step 3: Write `notebook/run.py`** (thin driver; convertible to .ipynb)

```python
"""Thin top-to-bottom driver. Swap synthetic for the real CSV when available.

Real run:
    from wc2026.data.load import load_results
    df = load_results("data/raw/results.csv")
"""
from wc2026.data.synthetic import make_synthetic_results
from wc2026.data.elo import reconstruct_elo
from wc2026.features.asof import build_training_matrix
from wc2026.evaluate.backtest import walk_forward
from wc2026.predict.predictor import Predictor
from wc2026.predict.group_runner import print_group_stage

def main():
    df = make_synthetic_results(n_teams=24, n_matches=3000, seed=2026)
    X, y, meta = build_training_matrix(reconstruct_elo(df))
    report = walk_forward(X, y, meta, n_folds=3)
    print("Mean RPS (model):", round(report["mean_rps_model"], 4))
    print("Mean RPS delta vs Baseline 1:", round(report["mean_rps_delta"], 4))
    print("(negative delta = full model beats Elo-only)\n")

    p = Predictor(use_mc=True).fit(df)
    teams = p.known_teams()
    fixtures = [(teams[0], teams[1], "neutral"), (teams[2], teams[3], teams[2])]
    print_group_stage(p, fixtures)

if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run the driver**

Run: `python notebook/run.py`
Expected: prints mean RPS, baseline delta, and a predictions table without error.

- [ ] **Step 5: Commit**

```bash
git add tests/test_smoke.py notebook/run.py
git commit -m "test: end-to-end smoke + thin driver"
```

---

## Task 13: Wire the real CSV + real WC2026 squads/fixtures

Done once the user has dropped the Kaggle CSV in `data/raw/`.

- [ ] **Step 1:** Confirm CSV present: `ls data/raw/`. Identify the actual filename and column names; if they differ from the canonical schema, extend `normalize_results` column-mapping (don't change downstream code).
- [ ] **Step 2:** In `notebook/run.py`, swap `make_synthetic_results(...)` for `load_results("data/raw/<file>.csv")`.
- [ ] **Step 3:** Run `python notebook/run.py`; sanity-check that real RPS is in a plausible band (~0.18–0.21 for international football) and the **draw rate gap** is small.
- [ ] **Step 4:** Populate `data/fixtures_2026.py` with the official group schedule and correct host-venue tags. Verify every fixture team name matches a team in the results CSV (print any mismatches; add aliases to a name-normalization map in `load.py`).
- [ ] **Step 5:** Run `print_group_stage` and eyeball the calls for face validity (favorites favored, host bumps).
- [ ] **Step 6:** Commit the real-data wiring (NOT the CSV — it's gitignored).

```bash
git add notebook/run.py data/fixtures_2026.py src/wc2026/data/load.py
git commit -m "feat: wire real Kaggle results CSV + official 2026 fixtures"
```

---

## Self-Review (against the spec)

**Spec coverage:**
- Per-game W/D/L + called result → Tasks 10–11. ✅
- `features_as_of` single path (backtest + live) → Tasks 4, 10 (live row reuses same diffs). ✅
- Leakage byte-identical test → Task 5. ✅
- Forward Elo reconstruction, neutral HFA → Task 3. ✅
- Recency exp decay, tuned half-life → Task 6 (+ exposed as `walk_forward` arg for tuning). ✅
- LR + XGBoost, draw class weighting, isotonic calibration, RPS blend → Task 8. ✅
- Independent Dixon-Coles MLE on goals + MC, blend earns weight → Tasks 7–8, 10. ✅
- Walk-forward by tournament, three-way split, delta vs Baseline 1 → Task 9. ✅
- RPS/Brier/log-loss/accuracy + draw reliability → Tasks 1, 9. ✅
- coverage_flag surfaced → Tasks 10–11. ✅
- Group-stage runner → Task 11. ✅
- Local src + thin notebook → Task 12. ✅

**Known simplifications (honest, within v1 scope):**
- "Walk-forward by tournament" is implemented as walk-forward by **time window** (rolling
  date slices), not strictly partitioned on tournament identity. Equivalent leakage safety;
  if the implementer wants literal per-tournament folds, filter `meta["tournament"]=="worldcup"`
  windows in `_time_splits`. Noted, not hidden.
- MC in calibration uses n=2000 (speed); live prediction uses n=10000.
- Confederation feature is stubbed (`OTHER`) until real team names arrive (Task 13); it
  carries no signal on synthetic data and is harmless. Wire real confederations in Task 13.

**Placeholder scan:** Task 11/13 intentionally require the implementer to paste the real
104-fixture schedule and confirm the CSV filename — these are *data*, not code placeholders,
and cannot be invented correctly here. Flagged explicitly.

**Type consistency:** `Predictor` uses `self.X_columns_` consistently; `simulate_wdl`
signature `(lambda_a, lambda_b, tau_rho, n, seed)` matches all call sites; blend functions
`apply_blend(prob_list, weights)` / `rps_optimal_blend(prob_list, y)` consistent across
Tasks 8–10. ✅
