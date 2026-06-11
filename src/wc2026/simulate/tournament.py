# -*- coding: utf-8 -*-
"""Monte-Carlo tournament simulation -> championship odds.

Instead of threading the single favourite-wins-everything "chalk" path (see
predict/bracket.py), this samples N full tournaments from the model's match
probabilities and aggregates how often each team wins the cup / reaches each round.

Method per simulated tournament:
  1. Group stage: each of the 72 round-robin matches is sampled W/D/L from the
     model's BLENDED probabilities. Points awarded 3/1/0. A goal-difference proxy
     (winner's margin ~ categorical over 1-4) is accumulated only to break ties.
  2. Ranking: per group by (points, GD, random). Top-2 qualify; the 12 third-placed
     teams are pooled and the best 8 (points, GD, random) advance.
  3. Bracket: best-8 thirds are matched to their R32 slots under FIFA's allowed-group
     constraints (reusing bracket._match_thirds_to_slots); winners/runners-up fill the
     rest via the official R32 template.
  4. Knockouts: each tie is a Bernoulli draw on p_adv = P(win) + 0.5*P(draw) (neutral
     venue), sampled - NOT decided for the favourite. Propagated to the final.

Probabilities are precomputed once (deterministic given the fitted predictor): the 72
group fixtures plus the full pairwise advancement matrix over all 48 teams. The sampling
loop is then pure table lookups, so 10k+ tournaments run quickly.

GD/GF caveat: the goal-difference proxy is a tiebreak heuristic, not a scoreline model;
it has only second-order effect on championship odds (which are driven by who advances).
"""
from collections import defaultdict
from itertools import combinations

import numpy as np
import pandas as pd

from wc2026.predict.bracket import R32, LATER, _match_thirds_to_slots
from data.fixtures_2026 import GROUPS, _venue_order

# Third-place R32 slots (match_no), in template order.
_THIRD_SLOTS = [mn for (mn, a, b) in R32 for slot in (a, b) if slot[0] == "3"]


def _margin(rng):
    """Sampled winning margin for GD tiebreak only (rough intl distribution)."""
    u = rng.random()
    if u < 0.46:
        return 1
    if u < 0.75:
        return 2
    if u < 0.91:
        return 3
    return 4


def _precompute(predictor):
    """Return (group_probs, padv).

    group_probs[L] = list of (team_a, team_b, p_win, p_draw, p_loss) for the 6 fixtures.
    padv[(x, y)]   = P(x advances vs y) at a neutral venue, for x < y (name order).
    """
    group_probs = {}
    for L, teams in GROUPS.items():
        ms = []
        for a, b in combinations(teams, 2):
            ta, tb, venue = _venue_order(a, b)
            r = predictor.predict_match(ta, tb, venue=venue)
            ms.append((ta, tb, r["p_win"], r["p_draw"], r["p_loss"]))
        group_probs[L] = ms

    all_teams = sorted(t for ts in GROUPS.values() for t in ts)
    padv = {}
    for x, y in combinations(all_teams, 2):
        r = predictor.predict_match(x, y, venue="neutral")
        padv[(x, y)] = r["p_win"] + 0.5 * r["p_draw"]
    return group_probs, padv


def _adv_prob(padv, a, b):
    """P(a advances vs b), using the stored value for the name-ordered pair."""
    if a == b:
        return 0.5
    return padv[(a, b)] if a < b else 1.0 - padv[(b, a)]


def _sim_group(teams, matches, rng):
    pts = {t: 0 for t in teams}
    gd = {t: 0 for t in teams}
    for ta, tb, pw, pd, _pl in matches:
        u = rng.random()
        if u < pw:                       # team_a win
            m = _margin(rng)
            pts[ta] += 3; gd[ta] += m; gd[tb] -= m
        elif u < pw + pd:                # draw
            pts[ta] += 1; pts[tb] += 1
        else:                            # team_b win
            m = _margin(rng)
            pts[tb] += 3; gd[tb] += m; gd[ta] -= m
    ranked = sorted(teams, key=lambda t: (pts[t], gd[t], rng.random()), reverse=True)
    return ranked, pts, gd


def _assign_thirds(best8, rng):
    try:
        return _match_thirds_to_slots([(g, t, s) for (g, t, s, _d) in best8])
    except ValueError:
        # Rare: this particular 8-of-12 group subset has no constraint-valid matching.
        # Fall back to an order-based fill so the simulation never crashes.
        return {mn: best8[i][1] for i, mn in enumerate(_THIRD_SLOTS)}


def _sim_once(group_probs, padv, rng):
    firsts, seconds, thirds = {}, {}, []
    for L, teams in GROUPS.items():
        ranked, pts, gd = _sim_group(teams, group_probs[L], rng)
        firsts[L] = ranked[0]
        seconds[L] = ranked[1]
        thirds.append((L, ranked[2], pts[ranked[2]], gd[ranked[2]]))

    best8 = sorted(thirds, key=lambda x: (x[2], x[3], rng.random()), reverse=True)[:8]
    third_slot = _assign_thirds(best8, rng)

    def resolve(slot, mn):
        if slot[0] == "W":
            return firsts[slot[1]]
        if slot[0] == "RU":
            return seconds[slot[1]]
        return third_slot[mn]

    winners = {}
    for mn, sa, sb in R32:
        a, b = resolve(sa, mn), resolve(sb, mn)
        winners[mn] = a if rng.random() < _adv_prob(padv, a, b) else b
    for mn in sorted(LATER):
        a, b = winners[LATER[mn][0]], winners[LATER[mn][1]]
        winners[mn] = a if rng.random() < _adv_prob(padv, a, b) else b

    qualified = set(firsts.values()) | set(seconds.values()) | {t for (_g, t, _s, _d) in best8}
    return {
        "group_winners": set(firsts.values()),
        "qualified": qualified,                                   # reach R32 (32)
        "r16": {winners[mn] for mn in range(73, 89)},             # reach R16 (16)
        "qf": {winners[mn] for mn in range(89, 97)},              # reach QF (8)
        "sf": {winners[mn] for mn in range(97, 101)},             # reach SF (4)
        "final": {winners[101], winners[102]},                    # reach Final (2)
        "champion": winners[104],
    }


def simulate_tournament_mc(predictor, n_sims=10000, seed=42):
    """Run n_sims tournaments. Returns a DataFrame of per-team round-reach probabilities,
    sorted by championship probability (descending)."""
    group_probs, padv = _precompute(predictor)
    rng = np.random.default_rng(seed)
    team_group = {t: L for L, ts in GROUPS.items() for t in ts}

    cnt = {k: defaultdict(int) for k in
           ("group_winners", "qualified", "r16", "qf", "sf", "final")}
    champ = defaultdict(int)

    for _ in range(n_sims):
        s = _sim_once(group_probs, padv, rng)
        champ[s["champion"]] += 1
        for k in cnt:
            for t in s[k]:
                cnt[k][t] += 1

    rows = []
    for t in sorted(team_group):
        rows.append({
            "team": t, "group": team_group[t],
            "champion": champ[t] / n_sims,
            "final": cnt["final"][t] / n_sims,
            "semi": cnt["sf"][t] / n_sims,
            "quarter": cnt["qf"][t] / n_sims,
            "r16": cnt["r16"][t] / n_sims,
            "reach_ko": cnt["qualified"][t] / n_sims,   # escape the group
            "win_group": cnt["group_winners"][t] / n_sims,
        })
    return pd.DataFrame(rows).sort_values("champion", ascending=False).reset_index(drop=True)
