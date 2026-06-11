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

    # Production-aligned: same LR+XGB+Dixon-Coles MC blend the Predictor serves.
    out = holdout_eval(X, y, meta, test_since=TEST_SINCE, train_years=TRAIN_YEARS,
                       results=elo, use_mc=True)

    w = out["windows"]
    c = out["counts"]
    print("=== Holdout evaluation (production-aligned: LR + XGB + Dixon-Coles MC) ===")
    print(f"Train window : {w['train'][0]} -> {w['train'][1]}   ({c['train']} matches)")
    print(f"Calibration  : {w['cal'][0]} -> {w['cal'][1]}   ({c['cal']} matches)")
    print(f"Test (holdout): {w['test'][0]} -> {w['test'][1]}   ({c['test']} matches)")
    print(f"Blend sources {w['sources']}  weights {w['blend_weights']}\n")

    _line("OVERALL", out["all"])
    for yr, m in out["by_year"].items():
        _line(str(yr), m)

    # Legacy LR+XGB-only number, for an apples-to-apples comparison with the old report.
    legacy = holdout_eval(X, y, meta, test_since=TEST_SINCE, train_years=TRAIN_YEARS,
                          use_mc=False)
    print("\n--- For comparison: legacy LR+XGB-only (the pre-fix holdout) ---")
    _line("OVERALL", legacy["all"])

    a_new, a_old = out["all"]["acc"], legacy["all"]["acc"]
    r_new, r_old = out["all"]["rps"], legacy["all"]["rps"]
    print(f"\nProduction-aligned vs legacy:  ACC {a_new:.3f} vs {a_old:.3f}   "
          f"RPS {r_new:.4f} vs {r_old:.4f}")
    print("ACC = share of matches whose W/D/L outcome the model's top pick got right.")


if __name__ == "__main__":
    main()
