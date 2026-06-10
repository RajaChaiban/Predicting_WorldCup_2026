from wc2026.models.recency import recency_weight


def test_zero_age_is_one():
    assert recency_weight(0.0, half_life=15.0) == 1.0


def test_half_life_halves_weight():
    assert abs(recency_weight(15.0, half_life=15.0) - 0.5) < 1e-9


def test_older_matches_weigh_less():
    assert recency_weight(30.0, 15.0) < recency_weight(10.0, 15.0)
