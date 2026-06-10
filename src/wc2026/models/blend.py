import numpy as np
from scipy.optimize import minimize
from wc2026.evaluate.metrics import rps


def apply_blend(prob_list, weights):
    weights = np.asarray(weights, dtype=float)
    stack = np.stack(prob_list, axis=0)  # (S, N, 3)
    out = np.tensordot(weights, stack, axes=(0, 0))
    return out / out.sum(axis=1, keepdims=True)


def rps_optimal_blend(prob_list, y):
    """Find convex weights over sources minimizing RPS. Sources that don't help -> ~0."""
    s = len(prob_list)

    def obj(raw):
        w = np.exp(raw)
        w /= w.sum()  # softmax -> simplex
        return rps(apply_blend(prob_list, w), y)

    res = minimize(obj, np.zeros(s), method="Nelder-Mead",
                   options={"maxiter": 2000, "xatol": 1e-4, "fatol": 1e-6})
    w = np.exp(res.x)
    w /= w.sum()
    return w
