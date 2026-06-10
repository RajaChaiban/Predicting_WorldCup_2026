# -*- coding: utf-8 -*-
"""Build the projected 2026 World Cup knockout bracket and export it to JSON.

Run from the project root:
    python notebook/build_bracket.py
"""
import sys
import json
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_ROOT))

from wc2026.data.load import load_results
from wc2026.predict.predictor import Predictor
from wc2026.predict.bracket import simulate_bracket, ROUND_NAME

ROUND_OF = {  # match_no -> round size
    **{m: 32 for m in range(73, 89)},
    **{m: 16 for m in range(89, 97)},
    **{m: 8 for m in range(97, 101)},
    101: 4, 102: 4, 104: 2,
}


def main():
    df = load_results(_ROOT / "data" / "raw" / "results.csv")
    print(f"Training on {len(df)} matches...")
    predictor = Predictor(use_mc=True).fit(df)

    b = simulate_bracket(predictor)

    print("\n=== Predicted group winners / runners-up ===")
    for L in b["firsts"]:
        print(f"  {L}: 1st {b['firsts'][L]:<22} 2nd {b['seconds'][L]}")
    print("\n=== 8 best third-placed (qualify) ===")
    for g, t, e in b["best_thirds"]:
        print(f"  {t:<22} (Group {g}, E[pts]={e})")

    for size in (32, 16, 8, 4, 2):
        print(f"\n=== {ROUND_NAME[size]} ===")
        for mn in sorted(m for m, s in ROUND_OF.items() if s == size):
            r = b["results"][mn]
            print(f"  M{mn}: {r['team_a']:<22} vs {r['team_b']:<22} "
                  f"-> {r['winner']}  ({max(r['p_a_adv'], r['p_b_adv']):.0%})")

    print(f"\n*** PROJECTED CHAMPION: {b['champion']} ***")

    # Export JSON for the diagram step.
    out = _ROOT / "predictions" / "bracket.json"
    out.parent.mkdir(exist_ok=True)
    export = {
        "champion": b["champion"],
        "firsts": b["firsts"], "seconds": b["seconds"],
        "best_thirds": [{"group": g, "team": t, "epts": e} for g, t, e in b["best_thirds"]],
        "standings": {L: [{"team": t, "epts": e} for t, e in s]
                      for L, s in b["standings"].items()},
        "results": {str(mn): r for mn, r in b["results"].items()},
    }
    out.write_text(json.dumps(export, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nWrote bracket to {out}")


if __name__ == "__main__":
    main()
