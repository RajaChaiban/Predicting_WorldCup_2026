import numpy as np


def recency_weight(age_months, half_life=15.0):
    """Exponential decay: weight = 0.5 ** (age / half_life). Vectorized-safe."""
    return np.power(0.5, np.asarray(age_months, dtype=float) / half_life)
