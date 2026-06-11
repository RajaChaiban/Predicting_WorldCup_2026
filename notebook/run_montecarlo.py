# -*- coding: utf-8 -*-
"""Monte-Carlo tournament simulation -> WC2026 championship odds.

Replaces the single deterministic "chalk" bracket with N sampled tournaments and
reports a championship probability distribution + per-round survival odds.

Run from the project root:
    python notebook/run_montecarlo.py [n_sims]
"""
import sys
import json
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_ROOT))

from wc2026.data.load import load_results
from wc2026.predict.predictor import Predictor
from wc2026.simulate.tournament import simulate_tournament_mc

N_SIMS = int(sys.argv[1]) if len(sys.argv) > 1 else 10000


def main():
    df_results = load_results(_ROOT / "data" / "raw" / "results.csv")
    print(f"Training on {len(df_results):,} matches through {df_results.date.max().date()} ...")
    predictor = Predictor(use_mc=True).fit(df_results)

    print(f"Precomputing probabilities + running {N_SIMS:,} tournament simulations ...")
    odds = simulate_tournament_mc(predictor, n_sims=N_SIMS)

    # --- sanity checks (verification before reporting) ---
    assert abs(odds["champion"].sum() - 1.0) < 1e-9, "champion probs must sum to 1"
    assert (odds["champion"] <= odds["final"] + 1e-9).all(), "champion <= final violated"
    assert (odds["final"] <= odds["semi"] + 1e-9).all(), "final <= semi violated"
    assert (odds["semi"] <= odds["quarter"] + 1e-9).all(), "semi <= quarter violated"
    assert abs(odds["reach_ko"].sum() - 32.0) < 0.5, "≈32 teams should reach the KO stage"
    print("Sanity checks passed (monotonic survival, probabilities sum correctly).\n")

    pct = lambda c: (odds[c] * 100).round(1)
    show = odds.assign(**{c: pct(c) for c in
                          ["champion", "final", "semi", "quarter", "r16", "reach_ko", "win_group"]})

    print(f"=== WC2026 championship odds  ({N_SIMS:,} simulations) ===")
    print(f"{'team':<16}{'grp':>4}{'CHAMP%':>8}{'FINAL%':>8}{'SEMI%':>7}{'QF%':>7}"
          f"{'R16%':>7}{'KO%':>7}{'WINGRP%':>9}")
    for _, r in show.head(24).iterrows():
        print(f"{r.team:<16}{r.group:>4}{r.champion:>8}{r.final:>8}{r.semi:>7}"
              f"{r.quarter:>7}{r.r16:>7}{r.reach_ko:>7}{r.win_group:>9}")

    out_dir = _ROOT / "predictions"
    out_dir.mkdir(exist_ok=True)
    csv_path = out_dir / "championship_odds.csv"
    odds.round(4).to_csv(csv_path, index=False, encoding="utf-8-sig")

    top = odds.iloc[0]
    summary = {
        "n_sims": N_SIMS,
        "favorite": top["team"],
        "favorite_champ_pct": round(float(top["champion"]) * 100, 1),
        "top5": [{"team": r["team"], "champion_pct": round(float(r["champion"]) * 100, 1)}
                 for _, r in odds.head(5).iterrows()],
    }
    (out_dir / "championship_odds_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nWrote {csv_path}")
    print(f"Favorite: {summary['favorite']} ({summary['favorite_champ_pct']}%) "
          f"- contrast with the single chalk bracket that implied 100%.")


if __name__ == "__main__":
    main()
