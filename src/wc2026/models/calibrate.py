import numpy as np
from sklearn.isotonic import IsotonicRegression


class IsotonicThreeClass:
    """Per-class isotonic calibration + renormalization. Fit on a dedicated cal fold."""

    def __init__(self):
        self.cals = [IsotonicRegression(out_of_bounds="clip") for _ in range(3)]

    def fit(self, probs, y):
        probs = np.asarray(probs, dtype=float)
        y = np.asarray(y, dtype=int)
        for c in range(3):
            self.cals[c].fit(probs[:, c], (y == c).astype(float))
        return self

    def transform(self, probs):
        probs = np.asarray(probs, dtype=float)
        out = np.column_stack([self.cals[c].transform(probs[:, c]) for c in range(3)])
        out = np.clip(out, 1e-9, None)
        return out / out.sum(axis=1, keepdims=True)
