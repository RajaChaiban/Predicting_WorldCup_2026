import numpy as np
import pandas as pd
from wc2026.models.recency import recency_weight
from wc2026.models.classifiers import train_logreg, train_xgb
from wc2026.models.calibrate import IsotonicThreeClass
from wc2026.models.blend import rps_optimal_blend, apply_blend
from wc2026.baselines.elo_only import train_baseline1
from wc2026.evaluate.metrics import rps, accuracy
from wc2026.config import DEFAULT_HALF_LIFE_MONTHS


def holdout_eval(X, y, meta, test_since, train_years=4, cal_months=6,
                 half_life=DEFAULT_HALF_LIFE_MONTHS):
    """Train on the `train_years` before `test_since`, score on everything >= test_since.

    Split (all leakage-safe, purely by date):
      train      : [test_since - train_years, test_since - cal_months)
      calibration: [test_since - cal_months, test_since)        (fits isotonic + blend)
      test       : [test_since, end]                            (never seen in training)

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
    weights = rps_optimal_blend(
        [cal_lr.transform(lr.predict_proba(X.iloc[cal])),
         cal_xgb.transform(xgb.predict_proba(X.iloc[cal]))], y[cal])

    def model_probs(idx):
        p_lr = cal_lr.transform(lr.predict_proba(X.iloc[idx]))
        p_xgb = cal_xgb.transform(xgb.predict_proba(X.iloc[idx]))
        return apply_blend([p_lr, p_xgb], weights)

    def metrics_for(idx):
        if len(idx) == 0:
            return None
        p = model_probs(idx)
        pb = base.predict_proba(X.iloc[idx][["elo_diff"]])
        return {
            "n": int(len(idx)),
            "acc": accuracy(p, y[idx]),
            "acc_baseline": accuracy(pb, y[idx]),
            "rps": rps(p, y[idx]),
            "rps_baseline": rps(pb, y[idx]),
            "pred_draw": float(p[:, 1].mean()),
            "obs_draw": float((y[idx] == 1).mean()),
        }

    out = {"all": metrics_for(te), "by_year": {}}
    test_years = meta.iloc[te]["date"].dt.year.values
    for yr in sorted(set(test_years)):
        idx = te[test_years == yr]
        out["by_year"][int(yr)] = metrics_for(idx)

    out["counts"] = {"train": int(len(tr)), "cal": int(len(cal)), "test": int(len(te))}
    out["windows"] = {
        "train": (str(train_start.date()), str(cal_start.date())),
        "cal": (str(cal_start.date()), str(test_start.date())),
        "test": (str(test_start.date()), str(dates.max().date())),
        "blend_weights": [round(float(x), 2) for x in weights],
    }
    return out
