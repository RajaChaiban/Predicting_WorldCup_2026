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
            "pred_draw_rate": float(p_model[:, 1].mean()),
            "obs_draw_rate": float((y[te] == 1).mean()),
            "blend_weights": weights.tolist(),
        })
    mean_delta = float(np.mean([f["rps_delta"] for f in folds])) if folds else float("nan")
    return {"folds": folds, "mean_rps_delta": mean_delta,
            "mean_rps_model": float(np.mean([f["rps_model"] for f in folds]))}
