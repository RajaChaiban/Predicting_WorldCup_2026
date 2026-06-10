# -*- coding: utf-8 -*-
"""Tune DRAW_MARGIN for maximum W/D/L accuracy on the true holdout.

Methodology (leakage-safe):
  - Replicates the exact holdout split used by evaluate_holdout.py
    (train 4yr -> calibration 6mo -> test = 2025+2026, unseen).
  - The draw margin is a post-hoc decision threshold, so it is TUNED ON THE
    CALIBRATION SLICE and then evaluated once on the test slice.
  - Reports test accuracy at margin=0 (plain argmax baseline) vs the tuned margin.

A draw-margin call: pred = draw when gap = max(P_win,P_loss) - P_draw <= margin,
otherwise the stronger win side. margin=0 reproduces plain argmax.

Run: python notebook/tune_draw_margin.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

from wc2026.data.load import load_results
from wc2026.data.elo import reconstruct_elo
from wc2026.features.asof import build_training_matrix
from wc2026.models.recency import recency_weight
from wc2026.models.classifiers import train_logreg, train_xgb
from wc2026.models.calibrate import IsotonicThreeClass
from wc2026.models.blend import rps_optimal_blend, apply_blend
from wc2026.config import DEFAULT_HALF_LIFE_MONTHS

TEST_SINCE = "2025-01-01"
TRAIN_YEARS = 4
CAL_MONTHS = 6


def margin_pred(p, margin):
    p = np.asarray(p, float)
    win, draw, loss = p[:, 0], p[:, 1], p[:, 2]
    gap = np.maximum(win, loss) - draw
    pred = np.where(win >= loss, 0, 2)        # argmax over the two win sides
    return np.where(gap <= margin, 1, pred)   # upgrade to draw when competitive


def acc_at(p, y, margin):
    return float(np.mean(margin_pred(p, margin) == np.asarray(y)))


def draw_rate(p, margin):
    return float(np.mean(margin_pred(p, margin) == 1))


def main():
    df = load_results(_ROOT / "data" / "raw" / "results.csv")
    elo = reconstruct_elo(df)
    elo = elo[elo["date"] >= "2020-06-01"].reset_index(drop=True)
    X, y, meta = build_training_matrix(elo)
    y = np.asarray(y)

    dates = meta["date"]
    test_start = pd.Timestamp(TEST_SINCE)
    train_start = test_start - pd.DateOffset(years=TRAIN_YEARS)
    cal_start = test_start - pd.DateOffset(months=CAL_MONTHS)

    tr = np.where(((dates >= train_start) & (dates < cal_start)).values)[0]
    cal = np.where(((dates >= cal_start) & (dates < test_start)).values)[0]
    te = np.where((dates >= test_start).values)[0]

    ref = meta.iloc[tr]["date"].max()
    w = recency_weight((ref - meta.iloc[tr]["date"]).dt.days.values / 30.4375,
                       DEFAULT_HALF_LIFE_MONTHS)

    lr = train_logreg(X.iloc[tr], y[tr], sample_weight=w)
    xgb = train_xgb(X.iloc[tr], y[tr], sample_weight=w)
    cal_lr = IsotonicThreeClass().fit(lr.predict_proba(X.iloc[cal]), y[cal])
    cal_xgb = IsotonicThreeClass().fit(xgb.predict_proba(X.iloc[cal]), y[cal])
    weights = rps_optimal_blend(
        [cal_lr.transform(lr.predict_proba(X.iloc[cal])),
         cal_xgb.transform(xgb.predict_proba(X.iloc[cal]))], y[cal])

    def probs(idx):
        return apply_blend([cal_lr.transform(lr.predict_proba(X.iloc[idx])),
                            cal_xgb.transform(xgb.predict_proba(X.iloc[idx]))], weights)

    p_cal, y_cal = probs(cal), y[cal]
    p_te, y_te = probs(te), y[te]

    obs_draw_cal = float(np.mean(y_cal == 1))
    obs_draw_te = float(np.mean(y_te == 1))

    grid = [round(m, 3) for m in np.arange(0.0, 0.301, 0.01)]
    # Tune on calibration slice
    cal_scores = [(m, acc_at(p_cal, y_cal, m)) for m in grid]
    best_cal_acc = max(s for _, s in cal_scores)
    # smallest margin achieving (near) best cal accuracy
    best_margin = min(m for m, s in cal_scores if s >= best_cal_acc - 1e-9)

    print("=== Draw-margin tuning (holdout) ===")
    print(f"Train {train_start.date()}->{cal_start.date()} ({len(tr)})  "
          f"Cal {cal_start.date()}->{test_start.date()} ({len(cal)})  "
          f"Test {test_start.date()}->{dates.max().date()} ({len(te)})")
    print(f"Observed draw rate: cal={obs_draw_cal:.3f}  test={obs_draw_te:.3f}\n")

    print(f"{'margin':>7} | {'CAL acc':>8} {'CAL draws':>10} | {'TEST acc':>9} {'TEST draws':>11}")
    for m in grid:
        if (round(m * 100) % 2 == 0) or m == best_margin:  # print every 0.02 + the winner
            star = "  <-- best on CAL" if m == best_margin else ""
            print(f"{m:>7.2f} | {acc_at(p_cal,y_cal,m):>8.3f} {draw_rate(p_cal,m):>10.3f} | "
                  f"{acc_at(p_te,y_te,m):>9.3f} {draw_rate(p_te,m):>11.3f}{star}")

    base_te = acc_at(p_te, y_te, 0.0)
    tuned_te = acc_at(p_te, y_te, best_margin)
    # margin that would maximize TEST acc directly (for reference / upper bound only)
    oracle_margin, oracle_acc = max(((m, acc_at(p_te, y_te, m)) for m in grid),
                                    key=lambda t: t[1])
    print("\n--- Result ---")
    print(f"Plain argmax (margin 0.00):   TEST acc = {base_te:.3f}  "
          f"draws called = {draw_rate(p_te,0.0)*100:.1f}%")
    print(f"Tuned on CAL  (margin {best_margin:.2f}):   TEST acc = {tuned_te:.3f}  "
          f"draws called = {draw_rate(p_te,best_margin)*100:.1f}%")
    print(f"(oracle margin {oracle_margin:.2f} would give TEST acc {oracle_acc:.3f} "
          f"- shown only as an upper bound, NOT used: it peeks at test)")
    print(f"\nRecommended DEFAULT_DRAW_MARGIN = {best_margin:.2f}")


if __name__ == "__main__":
    main()
