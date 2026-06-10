# World Cup 2026 Predictor — v1 "Elo + Team-History Spine" Scope

**Date:** 2026-06-09
**Status:** Brainstormed scope, pending user approval → writing-plans
**North-star spec:** `DESIGN.md` (full design). This doc pins down exactly what **v1**
builds and what is deliberately deferred. Where this doc and `DESIGN.md` disagree, this
doc wins for v1.

---

## 1. Decisions locked in this session

| Decision | Choice | Rationale |
|---|---|---|
| **Output** | Per-game **W / D / L + called winner** for each fixture. **No** tournament-bracket / champion sim. | User goal: predict each game, not the whole tournament. Matches `DESIGN.md` §9 YAGNI. |
| **Build priority** | **Elo + team-history spine first.** Squad features deferred. | Robust, no fragile scraping, and the spine *is* Baseline 1. De-risks the 80% (data). |
| **Training data** | **User provides** the Kaggle "International results 1872→2026" CSV in `data/`. | Kaggle auth is painful to script; manual drop is most reliable. |
| **Surface** | **Local Python in `src/`** runnable from terminal + a thin notebook driver. | User is on local Windows; modules port to Colab unchanged later. |

---

## 2. v1 in scope

### 2.1 Output contract
`predict_match(team_a, team_b, venue) ->` dict/Series with:
`p_win, p_draw, p_loss` (from A's perspective, sum to 1), `called` ∈ {A, Draw, B},
`coverage_flag`. Plus a **group-stage runner** that loops the 2026 group fixtures and
prints a predictions table including `coverage_flag`.

### 2.2 Features (v1 — **no scraping**)
All temporal features built via a single `features_as_of(match_date)` path using only
rows with `date < match_date` (sort → `groupby(team)` → rolling/expanding → `.shift(1)`).
The **same** code path serves backtest and live prediction.

1. **Elo difference** — reconstructed *forward* from the results CSV with a fixed
   K-factor and a home-advantage constant (neutral for non-host WC games). Elo is the
   single source of strength truth.
2. **Recent form** — points won in last 5 and last 10 matches (W=3/D=1/L=0).
3. **Recent goal difference** — last 5 and last 10.
4. **Rolling goals scored / conceded** per match.
5. **Days of rest** before the match.
6. **Head-to-head** — capped to last ~8 years, neutral unless ≥3 prior meetings.
7. **Match-importance weight** — friendly < qualifier < continental < World Cup.
8. **Confederation** (UEFA, CONMEBOL, …) — both teams / differential where sensible.
9. **Venue status** — host nation / home-continent / neutral (shared context feature).

All numeric strength comparisons are **Team-A-minus-Team-B differentials** except shared
match context (venue, stage).

### 2.3 Models
- **Multinomial Logistic Regression** — regularized, calibrated, interpretable.
- **XGBoost** `multi:softprob` — with class weighting so the **draw** class isn't
  under-predicted.
- **Isotonic calibration** fit on a dedicated calibration fold (never the test fold).
- **Blend** of LR + XGBoost + independent MC, weights chosen by **validation RPS**.
  A component that can't beat weight-0 on validation RPS is dropped.

### 2.4 Independent Monte Carlo (Dixon-Coles)
- **Standard Dixon-Coles**: independent Poisson per side + the low-score **τ (tau)**
  dependence adjustment, parameters by **MLE on observed goals** in the 4-year window —
  never back-solved from the classifier (avoids the circularity trap, `DESIGN.md` §4.5).
- Derive λ_A, λ_B → simulate N=10,000 → W/D/L frequencies → blend (gated on RPS).
- Goals are internal only; **only W/D/L is surfaced.**

### 2.5 Recency weighting
Exponential decay `weight = 0.5 ** (age_in_months / H)`, default half-life **H = 12–18
months**, tuned on validation RPS.

### 2.6 Evaluation (a model is ungraded without this)
- **Walk-forward by tournament**, three-way temporal split (train → calibration → test).
- **Baseline 1 — Elo-only multinomial LR.** Every metric reported as a **delta vs
  Baseline 1.** Ship nothing that doesn't beat it.
- **Metrics:** RPS (headline), log-loss, Brier, accuracy.
- **Per-class draw reliability:** expected-vs-observed draw rate; fix draw
  calibration/weighting before anything else if it's off.
- **Leakage unit test:** a known match's feature vector is byte-identical whether or not
  future matches exist in the dataframe.

### 2.7 Robustness
- All derived data cached to `data/cache/`; failed refresh falls back to last good cache.
- `coverage_flag` surfaced on every prediction (in v1 it mainly flags teams with thin
  recent match history rather than thin squad data).

---

## 3. Deferred to v2 (gated on beating Baseline 1)
- **FBref + Transfermarkt core-15 squad features** (`DESIGN.md` §4.C: market value, xG/90
  attack, creation, defensive solidity, GK rating, age, top-5-league minutes, elite count).
  Built **only if** the spine shows squad signal is worth the fragile scrapers.
- **FIFA-ranking feature** (needs a second clean source).
- Symmetric team-only fallback machinery (`DESIGN.md` §6) — trivial in v1 because there is
  only the team-only feature set.
- Colab/Drive caching surface.

## 4. Explicitly out of scope (YAGNI, per `DESIGN.md` §9)
Tournament bracket sim, champion forecast, advancement/group-qualification odds, surfaced
scorelines, web dashboard, live in-match data.

---

## 5. Module layout (v1 subset of `DESIGN.md` §8)
```
src/
  data/        # results CSV loader + caching; forward Elo reconstruction
  features/    # features_as_of(match_date): team features + differentials
  models/      # LR + XGBoost, class weights, isotonic calibration, blend, persist
  simulate/    # independent Dixon-Coles fit + Poisson MC
  baselines/   # Elo-only logistic (Baseline 1)
  evaluate/    # walk-forward backtest, RPS/Brier/log-loss, draw reliability
  predict/     # predict_match + 2026 group-stage runner
tests/         # leakage unit test + run-all smoke test
notebook/      # thin top-to-bottom driver
data/raw/      # user-provided results CSV
data/cache/    # derived/cached artifacts (gitignored)
models/        # persisted trained models
```

## 6. Success criteria for v1
1. End-to-end run from CSV → trained calibrated blend → group-fixture prediction table.
2. Leakage unit test passes.
3. Backtest reports RPS **as a delta vs Baseline 1** across walk-forward folds.
4. Draw rate: observed-vs-predicted within a sane band (no systematic draw under-prediction).
