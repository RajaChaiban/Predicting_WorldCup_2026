import numpy as np


def draw_rate_gap(probs, y):
    probs = np.asarray(probs, dtype=float)
    y = np.asarray(y, dtype=int)
    return {
        "predicted_draw_rate": float(probs[:, 1].mean()),
        "observed_draw_rate": float((y == 1).mean()),
    }
