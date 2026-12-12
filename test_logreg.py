import numpy as np
from logreg import sigmoid, logloss, grad, num_grad, make_data

def test_sigmoid_at_zero():
    X,y=make_data()
    assert sigmoid(0) == 0.5

def test_initial_loss_is_ln2():
    X,y=make_data()
    assert abs(logloss(X, np.zeros(3), y) - np.log(2)) < 1e-9

def test_gradient_matches_numerical():
    X,y=make_data()
    w = np.array([0.3, -0.5, 0.8])
    a, b = grad(X, w, y), num_grad(X, w, y)
    rel = np.linalg.norm(a - b) / (np.linalg.norm(a) + np.linalg.norm(b))
    assert rel < 1e-5

def test_loss_is_finite_with_huge_weights():
    X, y = make_data()
    val = logloss(X, np.array([0.0, 1000.0, 1000.0]), y)
    assert np.isfinite(val)