import numpy as np


def simulate_wdl(lambda_a, lambda_b, tau_rho=-0.05, n=10000, seed=0):
    """Simulate n matches via independent Poisson + DC low-score reweighting on (0,0),(1,1).

    Returns (p_win, p_draw, p_loss) from team A's perspective.
    """
    rng = np.random.default_rng(seed)
    ga = rng.poisson(lambda_a, n)
    gb = rng.poisson(lambda_b, n)
    # DC adjusts the dependence in low scores; approximate by acceptance reweighting.
    w = np.ones(n)
    w[(ga == 0) & (gb == 0)] = max(1 - lambda_a * lambda_b * tau_rho, 1e-6)
    w[(ga == 1) & (gb == 1)] = max(1 - tau_rho, 1e-6)
    w /= w.sum()
    win = np.sum(w[ga > gb])
    draw = np.sum(w[ga == gb])
    loss = np.sum(w[ga < gb])
    total = win + draw + loss
    return float(win / total), float(draw / total), float(loss / total)
