# World Cup 2026 Match Predictor — Design Spec

**Date:** 2026-06-09
**Status:** Approved design + senior football-ML review folded in, ready for implementation planning
**Deliverable target:** Google Colab notebook (primary) backed by clean Python modules
**Data policy:** Free sources only

**Senior-review changelog (2026-06-09):** closed three must-fix items from a senior
football-ML review — (1) point-in-time/leakage discipline now mandated for all temporal
features (§4.A, §5.1); (2) the Monte Carlo layer is **de-circularized** — it is now an
**independent** Dixon-Coles goals model, not calibrated to the classifier (§4.5); (3) explicit
**baselines to beat** added (Elo-only logistic + bookmaker-implied) (§5.2). Plus: symmetric
team-only fallback (§6), per-class draw calibration (§5.3), specified recency half-life (§3),
walk-forward-by-tournament backtest (§5.1), and core-15 selection de-coupled from market value
(§4.C).

---

## 1. Goal

Train a match-outcome model on recent international football, then run it **before each
World Cup 2026 game** to output **Win / Draw / Loss probabilities** for the matchup and the
called winner. The same engine runs over the group-stage fixtures and can be re-run before
each matchday with refreshed data.

An **independent Monte Carlo layer runs alongside the ML models** to provide a second,
goals-based view of the draw (see Section 4.5) — it is *not* tuned to reproduce the
classifier, so its blend carries real information. The final reported output is still just
**W / D / L + called result** — no scorelines, no tournament/bracket logic.

The model **learns** from 4 years of match history, but every individual **prediction** is
built from this-week's data (current Elo, current FIFA ranking, the 2024-25 + 2025-26 club
seasons, current market values, and the actual 2026 squads). Freshness is the whole point.

**Honest expectation:** with ~48 strong teams, draws and upsets cap match accuracy around
50-55%. The value is in **calibrated probabilities**, not certainty.

---

## 2. Two models, compared head-to-head

Target is a 3-class label — **Win / Draw / Loss** from Team A's perspective.

- **Multinomial Logistic Regression** — regularized, calibrated. Interpretable; coefficients
  are directly readable. (Note: the *baseline-to-beat* in §5.2 is a separate, Elo-only
  logistic — this full-feature LR must outperform it.)
- **XGBoost** (`multi:softprob`) — captures nonlinearities and feature interactions. Use
  `sample_weight` / class weighting so the minority **draw** class isn't under-predicted.

Both get **probability calibration** (isotonic regression, fit on a dedicated calibration
fold — never the test fold, see §5.1) because honest W/D/L probabilities are the objective.
Final predictor is a **calibrated blend** of the two classifiers plus the independent Monte
Carlo goals model (§4.5), with blend weights chosen by validation RPS.

---

## 3. Data sources & extraction windows

| Source | Provides | Window pulled | Rationale |
|---|---|---|---|
| Kaggle "International results 1872→2026" | Every international match result (friendlies, qualifiers, continental cups, World Cups) | **Jun 2022 → Jun 2026** for training (recency-weighted) | Rosters/tactics/scoring drift; 4 years keeps the model on football as played now. ~3,000-4,000 matches globally — plenty. |
| World Football Elo (`soccerdata` ELO) | Pre-match Elo per team | Rating **as of each match date** historically; **current** for prediction | Elo already encodes accumulated current strength |
| FIFA World Ranking | Rank + points | Rank **at match date** historically; **latest (Jun 2026)** for prediction | Freshness |
| FBref club stats (`soccerdata`) | Per-player advanced stats (xG, xA, progressive passes, xGA, minutes) | **2024-25 + 2025-26**, recency-weighted | Judge players on what they just did, stabilized over 2 seasons |
| Transfermarkt (`soccerdata`) | Market value, age, position, squad lists | **Current (Jun 2026)** | Most up-to-date quality measure |
| Official 26-man WC 2026 squads (Wikipedia/Transfermarkt) | Tournament player pool | **2026** | Defines who we aggregate over |

**Caching:** every raw pull is cached to disk / Google Drive so the notebook doesn't
re-scrape on every run. Scraping (Transfermarkt/FBref) is the most fragile part of the
build — caching + graceful fallback (Section 6) are mandatory, not optional.

**Elo is the single source of strength truth** — World Football Elo, with FIFA ranking only a
secondary feature (not a parallel truth). **Decide this in the first hour of the build:**
verify whether `soccerdata`'s ELO reader actually exposes *pre-match, per-date, historical*
international ratings. If it only returns the *current* table, do **not** backfill today's
rating onto past fixtures (that is leakage) — instead **reconstruct Elo forward** from the
Kaggle results CSV with a fixed K-factor and home-advantage constant. The chosen path changes
the whole data layer, so resolve it before building features.

**Recency weighting is an explicit exponential decay**, not a vague gesture: weight =
`0.5 ** (age_in_months / H)` with a default **half-life H = 12–18 months**, and H is **tuned
on validation RPS** as a first-class hyperparameter.

---

## 4. Features

Every feature is a **Team-A-minus-Team-B differential** (except shared match context).
Target: **W / D / L** from Team A's perspective.

### A. Team-strength features (from match history + ratings)
1. Elo difference
2. FIFA ranking difference (and points difference)
3. Recent form — points won in last 5 and last 10 matches
4. Recent goal difference — last 5 and last 10
5. Rolling goals scored / conceded per match
6. Days of rest before the match
7. Head-to-head record — **capped to the last ~8 years** and **neutral unless ≥3 prior
   meetings** (international H2H is sparse and mostly noise; prune if feature importance is
   net-negative)
8. Match-importance weight (friendly < qualifier < continental < World Cup)
9. Confederation (UEFA, CONMEBOL, …)

> **Leakage discipline (mandatory for items 3–7):** every temporal feature is computed
> *as-of the match date* using only rows with `date < match_date` — sort by date,
> `groupby(team)`, rolling/expanding window with `.shift(1)` so the target match is excluded.
> The **same** `features_as_of(match_date)` code path is used in both backtest and live
> prediction (the only real defence against train/serve skew). See §5.1.

### B. Match-context features (shared, not differentials)
10. Venue status — host nation / home-continent / neutral
11. Tournament stage (group vs knockout)

### C. Squad-aggregate player features — over the **core 15** only
The **core 15** = the 26-man squad ranked by a **playing-likelihood proxy built from
minutes only** (recent international minutes + 2025-26 club minutes). **Market value is
deliberately excluded from selection** so that "who plays" stays independent of "how good
the squad rates" — otherwise high-value players would both drive selection *and* the value
feature (#12, #19), double-counting quality. Market value enters **only** as a downstream
strength feature. Top 15 kept; teams rotate ~15, not 26, so the full squad dilutes the
signal with deep-bench players.
Aggregation is **position-aware** (attack metrics from forwards/attacking mids in the 15,
defensive metrics from defenders + keeper in the 15) so a value-heavy attack doesn't wash
out a thin defense. Player club stats are the **2024-25 + 2025-26** recency-weighted blend.

12. Total & mean squad market value of the 15
13. Attack strength — Σ xG/90 of the forwards/attacking mids in the 15
14. Creation — progressive passes / xA of the 15
15. Defensive solidity — xGA / goals-conceded signal from defenders + keeper in the 15
16. Goalkeeper rating — likely starting keeper's metrics
17. Mean age of the 15
18. % of minutes played in top-5 leagues
19. Elite-player count — number of the 15 above a market-value/rating threshold

---

## 4.5 Monte Carlo layer — an *independent* goals model (not tuned to the classifier)

**The trap we are avoiding (senior-review blocker):** the obvious design — fit λ so the
Poisson-implied W/D/L *matches the classifier*, then blend back with the classifier — is
**circular**. It blends the classifier with a noisy copy of itself, adds nothing to the draw,
and burns compute. So the MC layer here is built as a **genuinely independent signal.**

**Pipeline:** fit a Dixon-Coles goals model on goals data (independent of the W/D/L
classifier) → for a match, get λ_A, λ_B → simulate N games → W/D/L frequencies → blend with
the classifier → final call.

1. **Fit a Dixon-Coles model** directly on the goals in the 4-year results window: per-team
   attack and defense strengths + home advantage + the low-score dependence parameter ρ,
   estimated by maximum likelihood on **observed goals** — **never** back-solved from the
   classifier's probabilities. This is what makes its draw estimate independent information.
2. **Derive λ_A, λ_B** for the fixture from the fitted attack/defense/home parameters
   (refreshed with current-form strengths at prediction time).
3. **Simulate** N = 10,000 games drawing goals from the **bivariate Poisson** with the
   Dixon-Coles low-score (ρ) correction, with ρ calibrated to observed 0-0/1-1 frequencies so
   draws aren't under-counted.
4. **Count outcomes** → simulation-derived P(win)/P(draw)/P(loss).
5. **Blend** the simulation W/D/L with the calibrated classifier W/D/L (blend weight tuned on
   validation RPS). Because the two views are independent, the blend can genuinely improve the
   draw — and it must *earn* its weight: if validation RPS prefers weight 0 on MC, the layer
   is dropped (an honest possibility flagged by review, given the timeline).
6. **Report** W/D/L + called result only. Goals/scorelines are computed internally to resolve
   outcomes but are **not surfaced**.

**Why an independent MC and not just the classifier:** the Dixon-Coles simulation reaches the
draw probability through *goal margins* (how often a fixture lands level), a different
mechanism than asking a 3-class classifier to learn a fuzzy middle class. Independence is the
entire justification — a classifier-tuned MC would be theatre.

---

## 5. Evaluation

### 5.1 Backtest scheme — walk-forward by tournament, three-way split
- **Walk-forward, not random k-fold.** For each held-out tournament *T* (roll across the last
  3–4: 2022 WC + recent Euro/Copa/qualifier windows), train on everything strictly **before**
  *T*. Report **mean ± spread** of RPS across folds — one fold is an anecdote.
- **Three-way temporal split per fold:** **train** (oldest) → **calibration** (the most recent
  ~6–12 months before *T*, used to fit isotonic) → **test** (*T* itself). Isotonic is fit on
  the calibration fold **only** — fitting it on test leaks the test distribution and flatters
  Brier/RPS.
- **Leakage gate:** all temporal features built via the single `features_as_of(match_date)`
  path (§4.A). Ship a **leakage unit test**: pick a known match, assert its feature vector is
  byte-identical whether or not future matches exist in the dataframe.

### 5.2 Baselines to beat (a model is ungraded without them)
- **Baseline 1 — Elo-only multinomial logistic.** The "did all the feature/squad work earn
  its keep" bar. Every metric is reported as a **delta vs Baseline 1**; ship nothing that
  doesn't beat it (a 19-feature pipeline that can't beat Elo-only is overfit dead weight).
- **Baseline 2 — bookmaker-implied probabilities** (where available for past tournaments). The
  sanity ceiling — are we anywhere near the market.

### 5.3 Metrics & calibration diagnostics
- **Metrics:** Ranked Probability Score (RPS — ordinal-aware, the headline), log-loss, Brier,
  accuracy.
- **Per-class reliability:** reliability diagrams for **W, D, and L separately** (not just an
  aggregate plot), plus **expected-vs-observed draw rate**. The draw is the weak spot — if the
  observed draw rate is ~26% but the model predicts a mean ~18%, fix draw calibration/weighting
  *before* anything else.
- **Feature importance:** LR coefficients + XGBoost gain + SHAP.

---

## 6. Robustness / fallback rules

- **Coverage threshold:** require **≥10 of the core 15** with usable club stats. Below that,
  trigger the team-only fallback.
- **Symmetric fallback (critical for the differential framing):** if **either** side falls
  below the coverage threshold, **both** teams drop to the team-only feature set (A + B) for
  that fixture — never compare a full 19-feature team against a truncated one, or the missing
  squad features impute to a biased constant the model learns as "minnow." This matters most
  for exactly the group-stage David-vs-Goliath games we care about.
- Missing club stats for *some* of an otherwise-covered core 15 → impute from positional
  squad averages.
- **Surface a `coverage_flag`** in the predictions table so the user sees which calls rest on
  thin data.
- All scrapes cached; a failed refresh falls back to the last good cache.

---

## 7. Prediction workflow

- `predict_match(team_a, team_b, venue)` → builds the current feature vector via the same
  `features_as_of` path used in backtest → runs the calibrated classifiers + independent MC
  (§4.5) → returns blended W/D/L probabilities + called winner + `coverage_flag`.
- **Group-stage runner** — loops over the real 2026 group fixtures and prints a predictions
  table (incl. `coverage_flag`); re-runnable before each matchday with refreshed data.

---

## 8. Deliverable structure

Primary deliverable is a **Google Colab notebook** that runs end-to-end:
install → pull & cache data to Drive → build features → train → evaluate → predict.

**All logic lives in `src/` modules; the notebook is a thin top-to-bottom driver** — Colab's
out-of-order cell execution is itself a leakage vector, so business logic must not live in
cells. Include a single "run-all" smoke check plus the §5.1 leakage unit test in CI-style form.

```
wordcup2026/
  notebook/worldcup2026.ipynb      # Colab-first, THIN driver — imports from src/, runs top-to-bottom
  src/
    data/        # ingestion + caching (results, elo, fifa, fbref, transfermarkt, squads)
    features/    # features_as_of(match_date) — team features, core-15 aggregation, differentials
    models/      # train LR + XGBoost, class weights, isotonic calibration, blend, persist
    simulate/    # INDEPENDENT Dixon-Coles fit + bivariate-Poisson Monte Carlo (§4.5)
    baselines/   # Elo-only logistic + bookmaker-implied loader (§5.2)
    evaluate/    # walk-forward backtest, RPS/Brier/log-loss, per-class reliability (§5)
    predict/     # predict_match + group-stage runner (ML + MC blend -> final call, coverage_flag)
  tests/         # leakage unit test (§5.1) + run-all smoke test
  data/cache/    # cached raw pulls (gitignored)
  models/        # persisted trained models
  DESIGN.md      # this file
```

---

## 9. Out of scope (YAGNI)

- Full Monte-Carlo bracket simulation of the whole tournament (the workflow is per-match
  before each game, not a one-shot tournament forecast). The per-game MC layer (Section 4.5)
  is the building block, so a bracket sim can be added later on top of `predict_match`.
- Surfaced scorelines (goals are simulated internally only; W/D/L is the reported output).
- Per-game advancement / group-qualification odds (MC resolves the single game's W/D/L,
  not knockout extra-time/penalties or group tables).
- Web dashboard (Colab notebook is the surface).
- Live in-match data / minute-by-minute updates.
