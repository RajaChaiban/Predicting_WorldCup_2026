# -*- coding: utf-8 -*-
"""Holdout evaluation: train on the 4 years up to end-2024, then measure accuracy on a
true holdout of 2025 + 2026 matches the model never saw.

Run from the project root:
    python notebook/evaluate_holdout.py
"""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

from wc2026.data.load import load_results
from wc2026.data.elo import reconstruct_elo
from wc2026.features.asof import build_training_matrix
from wc2026.evaluate.holdout import holdout_eval

TEST_SINCE = "2025-01-01"   # "last year and this year" = 2025 + 2026
TRAIN_YEARS = 4


def _line(name, m):
    if m is None:
        print(f"  {name:<8} (no matches)")
        return
    print(f"  {name:<8} n={m['n']:<5} ACC={m['acc']:.3f} (baseline {m['acc_baseline']:.3f})"
          f"  RPS={m['rps']:.4f} (baseline {m['rps_baseline']:.4f})"
          f"  draw pred/obs={m['pred_draw']:.2f}/{m['obs_draw']:.2f}")


def main():
    df = load_results(_ROOT / "data" / "raw" / "results.csv")
    # Elo over full history; build features from a warm buffer before the train window.
    elo = reconstruct_elo(df)
    elo = elo[elo["date"] >= "2020-06-01"].reset_index(drop=True)
    X, y, meta = build_training_matrix(elo)

    out = holdout_eval(X, y, meta, test_since=TEST_SINCE, train_years=TRAIN_YEARS)

    w = out["windows"]
    c = out["counts"]
    print("=== Holdout evaluation ===")
    print(f"Train window : {w['train'][0]} -> {w['train'][1]}   ({c['train']} matches)")
    print(f"Calibration  : {w['cal'][0]} -> {w['cal'][1]}   ({c['cal']} matches)")
    print(f"Test (holdout): {w['test'][0]} -> {w['test'][1]}   ({c['test']} matches)")
    print(f"Blend weights [LR, XGB]: {w['blend_weights']}\n")

    _line("OVERALL", out["all"])
    for yr, m in out["by_year"].items():
        _line(str(yr), m)
    print("\nACC = share of matches whose W/D/L outcome the model's top pick got right.")


if __name__ == "__main__":
    main()
