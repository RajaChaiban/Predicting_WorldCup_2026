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
from wc2026.config import (DEFAULT_HALF_LIFE_MONTHS, TRAIN_SINCE,
                           DEFAULT_DRAW_MARGIN, DEFAULT_DRAW_RISK_BAND)


class Predictor:
    def __init__(self, half_life=DEFAULT_HALF_LIFE_MONTHS, use_mc=True, mc_n=10000,
                 train_since=TRAIN_SINCE, draw_margin=DEFAULT_DRAW_MARGIN,
                 draw_risk_band=DEFAULT_DRAW_RISK_BAND):
        self.half_life = half_life
        self.use_mc = use_mc
        self.mc_n = mc_n
        self.train_since = train_since
        self.draw_margin = draw_margin
        self.draw_risk_band = draw_risk_band

    def fit(self, results):
        # Reconstruct Elo over FULL history (accurate current ratings), then train on a
        # recent slice so ancient matches don't dilute the model (DESIGN.md 3).
        elo_full = reconstruct_elo(results)
        self.ratings_ = current_ratings(results)
        if self.train_since is not None:
            self.results_ = elo_full[elo_full["date"] >= self.train_since].reset_index(drop=True)
        else:
            self.results_ = elo_full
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
        neutral = 0.0 if venue == a else 1.0  # host plays "home", else neutral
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
            la, lb = team_lambdas(self.dc_, r["home_team"], r["away_team"],
                                  home=not bool(r.get("neutral", True)))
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
        p_win, p_draw, p_loss = float(p[0]), float(p[1]), float(p[2])
        # Draw-aware call: name the favourite, but upgrade to a draw when it only trails
        # by <= draw_margin (genuinely even game). gap is how far the draw sits behind the
        # leading win outcome; a small/negative gap means the draw is competitive.
        top_win = team_a if p_win >= p_loss else team_b
        gap = max(p_win, p_loss) - p_draw
        called = "Draw" if gap <= self.draw_margin else top_win
        draw_risk = bool(gap <= self.draw_risk_band)
        return {"p_win": p_win, "p_draw": p_draw, "p_loss": p_loss,
                "called": called, "draw_risk": draw_risk, "coverage_flag": coverage}
