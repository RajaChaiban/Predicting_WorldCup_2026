import numpy as np
import pandas as pd
from wc2026.models.recency import recency_weight
from wc2026.models.classifiers import train_logreg, train_xgb
from wc2026.models.calibrate import IsotonicThreeClass
from wc2026.models.blend import rps_optimal_blend, apply_blend
from wc2026.baselines.elo_only import train_baseline1
from wc2026.evaluate.metrics import rps, accuracy
from wc2026.simulate.dixon_coles import fit_dixon_coles, team_lambdas
from wc2026.simulate.montecarlo import simulate_wdl
from wc2026.config import DEFAULT_HALF_LIFE_MONTHS


def _mc_probs_for(dc, meta_slice):
    """Dixon-Coles Monte-Carlo W/D/L for a slice of matches.

    Mirrors Predictor._mc_probs exactly: meta carries no 'neutral' column, so production
    falls back to home=False (neutral) for these training/calibration rows. We replicate
    that here so the holdout measures the SAME estimator that serves predictions.
    """
    out = np.zeros((len(meta_slice), 3))
    for i, (_, r) in enumerate(meta_slice.iterrows()):
        la, lb = team_lambdas(dc, r["home_team"], r["away_team"], home=False)
        out[i] = simulate_wdl(la, lb, dc["tau_rho"], n=2000, seed=i)
    return out


def holdout_eval(X, y, meta, test_since, train_years=4, cal_months=6,
                 half_life=DEFAULT_HALF_LIFE_MONTHS, results=None, use_mc=True):
    """Train on the `train_years` before `test_since`, score on everything >= test_since.

    Split (all leakage-safe, purely by date):
      train      : [test_since - train_years, test_since - cal_months)
      calibration: [test_since - cal_months, test_since)        (fits isotonic + blend)
      test       : [test_since, end]                            (never seen in training)

    When `use_mc=True` AND `results` (the raw frame with scores + neutral) is supplied, a
    Dixon-Coles model is fit on the pre-test window [train_start, test_start) and added as a
    third blend source — making this evaluation match the production Predictor (LR+XGB+MC).
    Test matches are excluded from the DC fit, so the holdout stays leakage-free. With
    `use_mc=False` the legacy LR+XGB-only estimator is evaluated instead.

    Returns metrics for the whole test period and broken out per calendar year, each
    compared against the Elo-only baseline.
    """
    y = np.asarray(y)
    dates = meta["date"]
    test_start = pd.Timestamp(test_since)
    train_start = test_start - pd.DateOffset(years=train_years)
    cal_start = test_start - pd.DateOffset(months=cal_months)

    tr = np.where(((dates >= train_start) & (dates < cal_start)).values)[0]
    cal = np.where(((dates >= cal_start) & (dates < test_start)).values)[0]
    te = np.where((dates >= test_start).values)[0]
    if len(tr) == 0 or len(cal) == 0 or len(te) == 0:
        raise ValueError(f"empty split: train={len(tr)} cal={len(cal)} test={len(te)}")

    ref = meta.iloc[tr]["date"].max()
    w = recency_weight((ref - meta.iloc[tr]["date"]).dt.days.values / 30.4375, half_life)

    lr = train_logreg(X.iloc[tr], y[tr], sample_weight=w)
    xgb = train_xgb(X.iloc[tr], y[tr], sample_weight=w)
    base = train_baseline1(X.iloc[tr], y[tr], sample_weight=w)

    cal_lr = IsotonicThreeClass().fit(lr.predict_proba(X.iloc[cal]), y[cal])
    cal_xgb = IsotonicThreeClass().fit(xgb.predict_proba(X.iloc[cal]), y[cal])

    src_cal = [cal_lr.transform(lr.predict_proba(X.iloc[cal])),
               cal_xgb.transform(xgb.predict_proba(X.iloc[cal]))]
    src_te = [cal_lr.transform(lr.predict_proba(X.iloc[te])),
              cal_xgb.transform(xgb.predict_proba(X.iloc[te]))]

    mc_used = False
    if use_mc and results is not None:
        dc_train = results[(results["date"] >= train_start) & (results["date"] < test_start)]
        dc = fit_dixon_coles(dc_train)
        src_cal.append(_mc_probs_for(dc, meta.iloc[cal]))
        src_te.append(_mc_probs_for(dc, meta.iloc[te]))
        mc_used = True

    weights = rps_optimal_blend(src_cal, y[cal])
    p_te = apply_blend(src_te, weights)              # blended test probs, aligned to `te`
    pb_te = base.predict_proba(X.iloc[te][["elo_diff"]])
    y_te = y[te]

    def metrics_pos(pos):
        if len(pos) == 0:
            return None
        p, yy, pb = p_te[pos], y_te[pos], pb_te[pos]
        return {
            "n": int(len(pos)),
            "acc": accuracy(p, yy),
            "acc_baseline": accuracy(pb, yy),
            "rps": rps(p, yy),
            "rps_baseline": rps(pb, yy),
            "pred_draw": float(p[:, 1].mean()),
            "obs_draw": float((yy == 1).mean()),
        }

    out = {"all": metrics_pos(np.arange(len(te))), "by_year": {}}
    test_years = meta.iloc[te]["date"].dt.year.values
    for yr in sorted(set(test_years)):
        out["by_year"][int(yr)] = metrics_pos(np.where(test_years == yr)[0])

    out["counts"] = {"train": int(len(tr)), "cal": int(len(cal)), "test": int(len(te))}
    out["mc_used"] = mc_used
    out["windows"] = {
        "train": (str(train_start.date()), str(cal_start.date())),
        "cal": (str(cal_start.date()), str(test_start.date())),
        "test": (str(test_start.date()), str(dates.max().date())),
        "sources": ["LR", "XGB"] + (["MC"] if mc_used else []),
        "blend_weights": [round(float(x), 2) for x in weights],
    }
    return out
