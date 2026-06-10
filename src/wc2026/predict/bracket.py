# -*- coding: utf-8 -*-
"""Knockout-bracket projection on top of the per-match model.

Advancement is derived from the group W/D/L probabilities via expected points
(E[pts] = 3*P(win) + 1*P(draw)); the official 2026 bracket template (Wikipedia) then
threads winners/runners-up/best-thirds through the rounds. Each knockout tie is resolved
by the model, with the higher (P(win) + 0.5*P(draw)) advancing (draws -> coin-flip share).

This is a model PROJECTION: the third-place slotting respects FIFA's allowed-group
constraints per slot, but picks one valid assignment rather than replicating Annex C's
exact 495-scenario table.
"""
from itertools import combinations
import sys
from pathlib import Path

# Allow importing the top-level data/ package regardless of caller cwd.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from data.fixtures_2026 import GROUPS, _venue_order

# Round of 32 template: (match_no, slotA, slotB).
# Slot = ("W", group) winner | ("RU", group) runner-up | ("3", {allowed groups}) best third.
R32 = [
    (73, ("RU", "A"), ("RU", "B")),
    (74, ("W", "E"), ("3", {"A", "B", "C", "D", "F"})),
    (75, ("W", "F"), ("RU", "C")),
    (76, ("W", "C"), ("RU", "F")),
    (77, ("W", "I"), ("3", {"C", "D", "F", "G", "H"})),
    (78, ("RU", "E"), ("RU", "I")),
    (79, ("W", "A"), ("3", {"C", "E", "F", "H", "I"})),
    (80, ("W", "L"), ("3", {"E", "H", "I", "J", "K"})),
    (81, ("W", "D"), ("3", {"B", "E", "F", "I", "J"})),
    (82, ("W", "G"), ("3", {"A", "E", "H", "I", "J"})),
    (83, ("RU", "K"), ("RU", "L")),
    (84, ("W", "H"), ("RU", "J")),
    (85, ("W", "B"), ("3", {"E", "F", "G", "I", "J"})),
    (86, ("W", "J"), ("RU", "H")),
    (87, ("W", "K"), ("3", {"D", "E", "I", "J", "L"})),
    (88, ("RU", "D"), ("RU", "G")),
]

# Later rounds: match_no -> (feeder_match_a, feeder_match_b).
LATER = {
    89: (74, 77), 90: (73, 75), 91: (76, 78), 92: (79, 80),
    93: (83, 84), 94: (81, 82), 95: (86, 88), 96: (85, 87),
    97: (89, 90), 98: (93, 94), 99: (91, 92), 100: (95, 96),
    101: (97, 98), 102: (99, 100),
    104: (101, 102),  # Final
}
ROUND_NAME = {32: "Round of 32", 16: "Round of 16", 8: "Quarter-final",
              4: "Semi-final", 2: "Final"}


def group_standings(predictor, groups=GROUPS):
    """Return {group: [(team, expected_points), ...]} ranked best-first."""
    standings = {}
    for letter, teams in groups.items():
        epts = {t: 0.0 for t in teams}
        for a, b in combinations(teams, 2):
            ta, tb, venue = _venue_order(a, b)
            r = predictor.predict_match(ta, tb, venue=venue)
            epts[ta] += 3 * r["p_win"] + r["p_draw"]
            epts[tb] += 3 * r["p_loss"] + r["p_draw"]
        ranked = sorted(teams, key=lambda t: -epts[t])
        standings[letter] = [(t, round(epts[t], 3)) for t in ranked]
    return standings


def qualifiers(standings):
    firsts = {L: s[0][0] for L, s in standings.items()}
    seconds = {L: s[1][0] for L, s in standings.items()}
    thirds = [(L, s[2][0], s[2][1]) for L, s in standings.items()]  # (group, team, epts)
    best_thirds = sorted(thirds, key=lambda x: -x[2])[:8]
    return firsts, seconds, best_thirds


def _match_thirds_to_slots(best_thirds):
    """Bipartite-match the 8 best thirds to the 8 third-place slots (constraint: each
    third's group must be in its slot's allowed set). Returns {match_no: team}."""
    slots = [(mn, slot[1]) for (mn, a, b) in R32
             for slot in (a, b) if slot[0] == "3"]
    third_by_group = {g: t for (g, t, _e) in best_thirds}
    groups_avail = list(third_by_group.keys())

    assignment = {}

    def backtrack(i, used_groups):
        if i == len(slots):
            return True
        mn, allowed = slots[i]
        for g in groups_avail:
            if g in used_groups or g not in allowed:
                continue
            assignment[mn] = third_by_group[g]
            if backtrack(i + 1, used_groups | {g}):
                return True
            del assignment[mn]
        return False

    if not backtrack(0, set()):
        raise ValueError("no valid third-place slot assignment (allowed-group constraints)")
    return assignment


def _winner(predictor, a, b):
    """Resolve a knockout tie; return (winner, record dict)."""
    r = predictor.predict_match(a, b, venue="neutral")
    pa = r["p_win"] + 0.5 * r["p_draw"]
    pb = r["p_loss"] + 0.5 * r["p_draw"]
    win = a if pa >= pb else b
    return win, {"team_a": a, "team_b": b,
                 "p_a_adv": round(pa, 3), "p_b_adv": round(pb, 3), "winner": win}


def simulate_bracket(predictor):
    """Run the full knockout tree. Returns a dict with standings, qualifiers, every
    knockout match record keyed by match number, and the projected champion."""
    standings = group_standings(predictor)
    firsts, seconds, best_thirds = qualifiers(standings)
    third_slot = _match_thirds_to_slots(best_thirds)

    def resolve_slot(slot, match_no):
        kind = slot[0]
        if kind == "W":
            return firsts[slot[1]]
        if kind == "RU":
            return seconds[slot[1]]
        return third_slot[match_no]  # "3"

    results = {}   # match_no -> record
    winners = {}   # match_no -> winning team

    # Round of 32
    for mn, sa, sb in R32:
        a = resolve_slot(sa, mn)
        b = resolve_slot(sb, mn)
        win, rec = _winner(predictor, a, b)
        rec["match"] = mn
        results[mn] = rec
        winners[mn] = win

    # Later rounds in order
    for mn in sorted(LATER.keys()):
        fa, fb = LATER[mn]
        a, b = winners[fa], winners[fb]
        win, rec = _winner(predictor, a, b)
        rec["match"] = mn
        results[mn] = rec
        winners[mn] = win

    champion = winners[104]
    return {
        "standings": standings,
        "firsts": firsts,
        "seconds": seconds,
        "best_thirds": best_thirds,
        "third_slots": third_slot,
        "results": results,
        "winners": winners,
        "champion": champion,
    }
