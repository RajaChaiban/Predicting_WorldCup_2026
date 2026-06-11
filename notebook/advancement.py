# -*- coding: utf-8 -*-
"""Who advances out of the group stage? — per-group qualification odds.

Reshapes the Monte-Carlo simulation output (predictions/championship_odds.csv, where
`reach_ko` = P(team reaches the Round of 32)) into a per-group advancement board, names
the most-likely two qualifiers per group, and saves predictions/advancement_odds.csv.

Advancement is far more stable than single-game calls: it averages over each team's 3
group games plus all the cross-group results, so single-match coin-flips wash out.

Run: python notebook/advancement.py   (run notebook/run_montecarlo.py first)
"""
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")  # Windows console: allow ✅ / accents

_ROOT = Path(__file__).resolve().parents[1]
ODDS = _ROOT / "predictions" / "championship_odds.csv"
OUT = _ROOT / "predictions" / "advancement_odds.csv"

if not ODDS.exists():
    sys.exit("Missing predictions/championship_odds.csv — run notebook/run_montecarlo.py first.")

df = pd.read_csv(ODDS)

rows = []
for L, g in df.groupby("group"):
    ranked = g.sort_values("reach_ko", ascending=False).reset_index(drop=True)
    for rank, r in ranked.iterrows():
        rows.append({
            "group": L,
            "group_rank": rank + 1,
            "team": r["team"],
            "p_advance": round(float(r["reach_ko"]), 3),
            "p_win_group": round(float(r["win_group"]), 3),
            "projected": "QUALIFY" if rank < 2 else ("bubble" if rank == 2 else "out"),
        })
adv = pd.DataFrame(rows)
adv.to_csv(OUT, index=False, encoding="utf-8-sig")

# ---- pretty per-group board ----
print("=== WC2026 — who advances out of the group? (P = reach Round of 32, 10k sims) ===\n")
for L in sorted(adv["group"].unique()):
    sub = adv[adv["group"] == L]
    print(f"GROUP {L}")
    for _, r in sub.iterrows():
        tag = {"QUALIFY": " ✅", "bubble": " ·", "out": "  "}[r["projected"]]
        print(f"   {r.p_advance*100:5.1f}%  {r.team:<22}{tag}")
    print()

# ---- best-third race: the 3rd-ranked team in each group ----
thirds = adv[adv["group_rank"] == 3].sort_values("p_advance", ascending=False)
print("Best-third bubble (3rd-place teams, ranked by advance odds):")
for _, r in thirds.iterrows():
    print(f"   {r.p_advance*100:5.1f}%  {r.team:<22} (Grp {r.group})")

avg_per_group = (adv.groupby("group")["p_advance"].sum()).round(2)
print(f"\nLocks (>=95% to advance): "
      + ", ".join(adv[adv.p_advance >= 0.95].sort_values('p_advance', ascending=False)['team']))
print(f"Wrote {OUT}")
