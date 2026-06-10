from wc2026.config import IMPORTANCE

# Confederation map; extend with real team names in Task 13. Unknown -> "OTHER".
CONFED = {}


def importance_weight(tournament: str) -> float:
    return IMPORTANCE.get(tournament, 1.0)


def confederation(team: str) -> str:
    return CONFED.get(team, "OTHER")
