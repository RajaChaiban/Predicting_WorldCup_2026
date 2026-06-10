import numpy as np
from wc2026.models.blend import rps_optimal_blend, apply_blend


def test_blend_weights_sum_to_one():
    # Two probability sources; truth strongly matches source A.
    pa = np.array([[0.8, 0.1, 0.1], [0.7, 0.2, 0.1]])
    pb = np.array([[0.34, 0.33, 0.33], [0.34, 0.33, 0.33]])
    y = np.array([0, 0])
    w = rps_optimal_blend([pa, pb], y)
    assert abs(sum(w) - 1.0) < 1e-6
    assert w[0] > w[1]  # source A is better -> more weight


def test_apply_blend_shape():
    pa = np.full((3, 3), 1 / 3)
    pb = np.full((3, 3), 1 / 3)
    out = apply_blend([pa, pb], [0.5, 0.5])
    assert out.shape == (3, 3)
    assert np.allclose(out.sum(axis=1), 1.0)
