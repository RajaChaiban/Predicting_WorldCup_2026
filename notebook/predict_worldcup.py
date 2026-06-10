# -*- coding: utf-8 -*-
"""Deliverable: fit the model on real data and export 2026 World Cup group-stage
W/D/L predictions to a CSV (UTF-8 with BOM so Excel renders accents like Curaçao).

Run from the project root:
    python notebook/predict_worldcup.py
"""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_ROOT))

from wc2026.data.load import load_results
from wc2026.predict.predictor import Predictor
from wc2026.predict.group_runner import run_group_stage_labelled
from data.fixtures_2026 import GROUPS, GROUP_FIXTURES_WITH_GROUP


def main():
    csv_in = _ROOT / "data" / "raw" / "results.csv"
    if not csv_in.exists():
        raise SystemExit(f"Missing {csv_in} - drop the Kaggle results.csv there first.")

    df = load_results(csv_in)
    print(f"Training on {len(df)} played matches (through {df.date.max().date()})...")
    predictor = Predictor(use_mc=True).fit(df)

    # Coverage sanity check.
    known = set(predictor.known_teams())
    missing = [t for g in GROUPS.values() for t in g if t not in known]
    print("Coverage:", "FULL" if not missing else f"MISSING {missing}")

    table = run_group_stage_labelled(predictor, GROUP_FIXTURES_WITH_GROUP)

    out_dir = _ROOT / "predictions"
    out_dir.mkdir(exist_ok=True)
    out_csv = out_dir / "group_stage_predictions.csv"
    table.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"\nWrote {len(table)} predictions to {out_csv}\n")

    # Pretty print grouped.
    for letter in GROUPS:
        sub = table[table["group"] == letter]
        print(f"=== GROUP {letter} ===")
        for _, r in sub.iterrows():
            print(f"  {r['team_a']:<22} vs {r['team_b']:<22} "
                  f"W{r['P(A win)']:.2f} D{r['P(draw)']:.2f} L{r['P(B win)']:.2f}"
                  f"  -> {r['called']}")


if __name__ == "__main__":
    main()
