# -*- coding: utf-8 -*-
"""Compare model setups on the same unseen 2025+2026 holdout.

Sweeps training-window length and recency half-life; ranks by RPS (headline) and shows
accuracy + the delta vs the Elo-only baseline.

Run from the project root:
    python notebook/compare_setups.py
"""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

from wc2026.data.load import load_results
from wc2026.data.elo import reconstruct_elo
from wc2026.features.asof import build_training_matrix
from wc2026.evaluate.holdout import holdout_eval

TEST_SINCE = "2025-01-01"
TRAIN_YEARS = [2, 3, 4, 6, 8]
HALF_LIVES = [9.0, 15.0, 24.0]


def main():
    df = load_results(_ROOT / "data" / "raw" / "results.csv")
    elo = reconstruct_elo(df)
    # Warm buffer before the longest train window (8y back from 2025 = 2017).
    elo = elo[elo["date"] >= "2016-06-01"].reset_index(drop=True)
    X, y, meta = build_training_matrix(elo)

    rows = []
    for ty in TRAIN_YEARS:
        for hl in HALF_LIVES:
            out = holdout_eval(X, y, meta, test_since=TEST_SINCE,
                               train_years=ty, half_life=hl)
            m = out["all"]
            rows.append({
                "train_yrs": ty, "half_life": hl, "train_n": out["counts"]["train"],
                "acc": m["acc"], "rps": m["rps"],
                "acc_delta": m["acc"] - m["acc_baseline"],
                "rps_delta": m["rps"] - m["rps_baseline"],
                "draw_gap": abs(m["pred_draw"] - m["obs_draw"]),
            })

    rows.sort(key=lambda r: r["rps"])  # best (lowest) RPS first
    base_acc = m["acc_baseline"]
    base_rps = m["rps_baseline"]

    print(f"Holdout = {TEST_SINCE} -> present  |  Elo-only baseline: "
          f"ACC={base_acc:.3f}  RPS={base_rps:.4f}\n")
    print(f"{'rank':<5}{'train_yrs':<10}{'half_life':<11}{'train_n':<9}"
          f"{'ACC':<8}{'RPS':<9}{'ACC_vs_base':<13}{'RPS_vs_base':<13}{'draw_gap':<9}")
    for i, r in enumerate(rows, 1):
        print(f"{i:<5}{r['train_yrs']:<10}{r['half_life']:<11}{r['train_n']:<9}"
              f"{r['acc']:.3f}   {r['rps']:.4f}   "
              f"{r['acc_delta']:+.3f}   {r['rps_delta']:+.4f}   {r['draw_gap']:.3f}")

    best = rows[0]
    print(f"\nBest by RPS: train_yrs={best['train_yrs']}, half_life={best['half_life']} "
          f"-> ACC={best['acc']:.3f}, RPS={best['rps']:.4f}")
    print("NOTE: picking the top row on this single holdout slightly flatters it "
          "(model selection on the test set). Treat small RPS gaps as ties.")


if __name__ == "__main__":
    main()
