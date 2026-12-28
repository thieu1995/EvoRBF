import numpy as np
import pytest
from scipy.optimize import check_grad
from sklearn.base import clone
from sklearn.datasets import make_moons
from sklearn.model_selection import cross_val_score

from evorbf import GradientRbfClassifier, GradientRbfRegressor
from evorbf.core.gradient_rbf import _loss_gradient


@pytest.mark.parametrize("outputs", [1, 3])
@pytest.mark.parametrize("penalty", [0.0, 0.1])
def test_gradient_matches_finite_differences(outputs, penalty):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(25, 3))
    targets = rng.normal(size=(25, outputs))
    params = rng.normal(scale=0.5, size=16)
    error = check_grad(lambda p: _loss_gradient(p, X, targets, penalty)[0],
                       lambda p: _loss_gradient(p, X, targets, penalty)[1], params)
    assert error < 1e-4


def test_supervised_refinement_and_refit():
    X = np.linspace(-2, 2, 70)[:, None]
    y = np.hstack((np.sin(X * 3), X ** 2))
    reg = GradientRbfRegressor(size_hidden=5, center_finder="random", seed=0, max_iter=25)
    prediction = reg.fit(X, y).predict(X)
    assert prediction.shape == y.shape
    assert reg.loss_train_[-1] < reg.loss_train_[0]
    assert 0 < reg.n_iter_ <= reg.max_iter
    assert (reg.network.sigmas > 0).all()
    np.testing.assert_allclose(prediction, clone(reg).fit(X, y).predict(X))
    assert reg.fit(X, y[:, 0]).predict(X).shape == (len(y),)


def test_gradient_classifier():
    X, y = make_moons(90, noise=0.1, random_state=1)
    clf = GradientRbfClassifier(size_hidden=5, seed=3, max_iter=20)
    assert cross_val_score(clf, X, y, cv=3, error_score="raise").mean() > 0.85
    with pytest.raises(ValueError):
        clf.set_params(max_iter=0).fit(X, y)
