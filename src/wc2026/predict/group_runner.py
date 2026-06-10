import pandas as pd


def run_group_stage(predictor, fixtures):
    """fixtures: list of (team_a, team_b, venue). Returns a tidy predictions DataFrame."""
    rows = []
    for a, b, venue in fixtures:
        r = predictor.predict_match(a, b, venue=venue)
        rows.append({
            "team_a": a, "team_b": b, "venue": venue,
            "P(A win)": round(r["p_win"], 3),
            "P(draw)": round(r["p_draw"], 3),
            "P(B win)": round(r["p_loss"], 3),
            "called": r["called"], "coverage": r["coverage_flag"],
        })
    return pd.DataFrame(rows)


def print_group_stage(predictor, fixtures):
    df = run_group_stage(predictor, fixtures)
    print(df.to_string(index=False))
    return df
