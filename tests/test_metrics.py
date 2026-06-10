import numpy as np
from wc2026.evaluate.metrics import rps, multiclass_brier, accuracy


def test_rps_perfect_prediction_is_zero():
    probs = np.array([[1.0, 0.0, 0.0]])
    y = np.array([0])  # win
    assert rps(probs, y) == 0.0


def test_rps_penalizes_distance_ordinally():
    # truth = win (0). Predicting loss (far) must score worse than predicting draw (near).
    probs_draw = np.array([[0.0, 1.0, 0.0]])
    probs_loss = np.array([[0.0, 0.0, 1.0]])
    y = np.array([0])
    assert rps(probs_loss, y) > rps(probs_draw, y)


def test_rps_known_value():
    # probs [0.5,0.3,0.2], truth win(0). cum=[0.5,0.8,1.0], target cum=[1,1,1]
    # squared diffs=[0.25,0.04,0] sum=0.29, /(3-1)=0.145
    probs = np.array([[0.5, 0.3, 0.2]])
    y = np.array([0])
    assert abs(rps(probs, y) - 0.145) < 1e-9


def test_brier_perfect_is_zero():
    probs = np.array([[1.0, 0.0, 0.0]])
    y = np.array([0])
    assert multiclass_brier(probs, y) == 0.0


def test_accuracy_argmax():
    probs = np.array([[0.5, 0.3, 0.2], [0.1, 0.1, 0.8]])
    y = np.array([0, 2])
    assert accuracy(probs, y) == 1.0
