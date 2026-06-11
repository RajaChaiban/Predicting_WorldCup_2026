# 🏆 Predicting the FIFA World Cup 2026

A probabilistic forecast of the 2026 World Cup — every group game, the knockout bracket, and **championship odds from 10,000 Monte-Carlo tournament simulations**.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RajaChaiban/Predicting_WorldCup_2026/blob/master/WC2026_Colab.ipynb)

> **Top of the board:** Argentina **21.2%**, Spain **13.2%**, Brazil **9.1%**, Portugal **7.8%**, Colombia **7.6%** — a clear favourite, but the field is wide open (no team better than ~1-in-5).

---

## What it does

1. **Group stage** — W/D/L probabilities for all 72 matches, with a draw-aware call.
2. **Knockout bracket** — the single most-likely ("chalk") path, R32 → Final.
3. **Championship odds** — a full Monte-Carlo simulation of the tournament that turns *"Argentina champion"* into a probability distribution plus per-round survival odds.

## The model

A calibrated **blend of three estimators**:

| Component | Role |
|---|---|
| **Logistic Regression** | linear baseline on Elo + form differentials |
| **XGBoost** | non-linear interactions on the same features |
| **Dixon–Coles Monte-Carlo** | scoreline model capturing low-score goal correlation (~57% of the blend weight) |

- **Elo** reconstructed over full international history (accurate current strength); the **model trains on a ~4-year window** so tactics/rosters stay relevant.
- **Isotonic 3-class calibration**, then **RPS-optimal blend weights** (optimising the proper ordinal score, not accuracy).
- **Recency-weighted** training (15-month half-life).
- **Draw-aware calling:** names a draw when it trails the favourite by ≤ `DRAW_MARGIN` (tuned to **0.06** for max accuracy on the holdout).

## Validation (production-aligned)

Trained on the 4 years to end-2024, tested on **1,287 unseen 2025 + 2026 matches** — using the **same LR + XGB + Dixon-Coles MC blend that serves the predictions**:

| Metric | Model | Elo baseline |
|---|---|---|
| Accuracy | **0.618** | 0.580 |
| RPS (lower = better) | **0.162** | 0.170 |
| Draw rate (pred / obs) | 0.24 / 0.22 | — |

Calibration is strong (predicted draw rate ≈ observed), and the splits are strictly date-ordered (leakage-safe).

## Quickstart

**Run in the cloud (recommended):** click the **Open in Colab** badge above, then run all cells. You'll be prompted to upload `results.csv` (Kaggle *International football results 1872–2026*) — it's not bundled in the repo.

**Run locally:**
```bash
pip install pandas numpy scikit-learn xgboost scipy
# place the Kaggle results.csv at data/raw/results.csv
python notebook/predict_worldcup.py     # group-stage CSV
python notebook/run_montecarlo.py        # championship odds
python notebook/evaluate_holdout.py      # holdout accuracy / RPS
```

## Repository layout

```
WC2026_Colab.ipynb           end-to-end reproducible notebook
src/wc2026/
  data/        Elo reconstruction, loaders
  features/    as-of (leakage-safe) rolling features
  models/      LR, XGBoost, isotonic calibration, RPS-optimal blend
  simulate/    Dixon-Coles fit, Monte-Carlo (match + full tournament)
  predict/     Predictor, group runner, knockout bracket
  evaluate/    holdout, metrics, reliability
notebook/                    runnable scripts (predict, tune, simulate, evaluate)
predictions/                 group_stage_predictions.csv, bracket.json,
                             championship_odds.csv, worldcup_bracket.excalidraw
```

## Outputs

- `predictions/group_stage_predictions.csv` — all 72 games, W/D/L + called result + draw-risk flag
- `predictions/championship_odds.csv` — per-team championship + per-round survival probabilities
- `predictions/bracket.json` — full knockout projection
- `predictions/worldcup_bracket.excalidraw` — bracket diagram (open at [excalidraw.com](https://excalidraw.com))

## Known limitations

- The chalk **bracket** is one storyline; trust the **Monte-Carlo odds** for how likely each outcome actually is.
- Group-stage goal difference uses a tiebreak proxy, not a full scoreline model (second-order effect on title odds).
- No player-level data (injuries, squads, managers) — this is a team-strength model.

---

_Model and notebook by **Raja Chaiban**._
