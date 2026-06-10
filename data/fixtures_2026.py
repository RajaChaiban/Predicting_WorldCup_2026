# -*- coding: utf-8 -*-
"""2026 FIFA World Cup group-stage fixtures.

Source: official final draw (5 Dec 2025). Team spellings reconciled to the Kaggle
international-results dataset (e.g. "Curaçao" carries the cedilla; "Czech Republic",
"DR Congo", "Cape Verde", "Turkey" match the dataset verbatim).

GROUPS maps each group letter to its four teams. GROUP_FIXTURES is the full
round-robin (6 matches per group, 72 total) generated from GROUPS, with host nations
(Mexico, Canada, United States) placed as the home side with venue = host country.
Every other match is played at a neutral site.
"""
from itertools import combinations

HOSTS = {"Mexico", "Canada", "United States"}

GROUPS = {
    "A": ["Mexico", "South Africa", "South Korea", "Czech Republic"],
    "B": ["Canada", "Bosnia and Herzegovina", "Qatar", "Switzerland"],
    "C": ["Brazil", "Morocco", "Haiti", "Scotland"],
    "D": ["United States", "Paraguay", "Australia", "Turkey"],
    "E": ["Germany", "Curaçao", "Ivory Coast", "Ecuador"],
    "F": ["Netherlands", "Japan", "Sweden", "Tunisia"],
    "G": ["Belgium", "Egypt", "Iran", "New Zealand"],
    "H": ["Spain", "Cape Verde", "Saudi Arabia", "Uruguay"],
    "I": ["France", "Senegal", "Iraq", "Norway"],
    "J": ["Argentina", "Algeria", "Austria", "Jordan"],
    "K": ["Portugal", "DR Congo", "Uzbekistan", "Colombia"],
    "L": ["England", "Croatia", "Ghana", "Panama"],
}


def _venue_order(a, b):
    """Return (team_a, team_b, venue). Host plays at home; otherwise neutral."""
    if a in HOSTS and b not in HOSTS:
        return a, b, a
    if b in HOSTS and a not in HOSTS:
        return b, a, b
    return a, b, "neutral"


def build_group_fixtures():
    fixtures = []
    for letter, teams in GROUPS.items():
        for a, b in combinations(teams, 2):
            ta, tb, venue = _venue_order(a, b)
            fixtures.append((ta, tb, venue, letter))
    return fixtures


# (team_a, team_b, venue, group) — group runner ignores the 4th element if unused.
GROUP_FIXTURES_WITH_GROUP = build_group_fixtures()
# (team_a, team_b, venue) — the shape the group runner consumes.
GROUP_FIXTURES = [(a, b, v) for (a, b, v, _g) in GROUP_FIXTURES_WITH_GROUP]
