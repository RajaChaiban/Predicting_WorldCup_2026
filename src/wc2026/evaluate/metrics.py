import numpy as np
from sklearn.metrics import log_loss as _sk_log_loss


def rps(probs, y_true):
    """Ranked Probability Score (lower is better). Ordinal over [win, draw, loss]."""
    probs = np.asarray(probs, dtype=float)
    y_true = np.asarray(y_true, dtype=int)
    n, k = probs.shape
    cum_pred = np.cumsum(probs, axis=1)
    onehot = np.zeros_like(probs)
    onehot[np.arange(n), y_true] = 1.0
    cum_true = np.cumsum(onehot, axis=1)
    per_match = np.sum((cum_pred - cum_true) ** 2, axis=1) / (k - 1)
    return float(np.mean(per_match))


def multiclass_brier(probs, y_true):
    probs = np.asarray(probs, dtype=float)
    y_true = np.asarray(y_true, dtype=int)
    n, k = probs.shape
    onehot = np.zeros_like(probs)
    onehot[np.arange(n), y_true] = 1.0
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def log_loss_wrap(probs, y_true):
    return float(_sk_log_loss(y_true, probs, labels=[0, 1, 2]))


def accuracy(probs, y_true):
    probs = np.asarray(probs, dtype=float)
    y_true = np.asarray(y_true, dtype=int)
    return float(np.mean(np.argmax(probs, axis=1) == y_true))
