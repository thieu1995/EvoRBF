import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import load_iris
from sklearn.model_selection import cross_val_score

from evorbf import OlsRbfClassifier, OlsRbfRegressor


def test_exact_basis_recovery():
    X = np.linspace(-3, 3, 41)[:, None]
    y = np.exp(-0.5 * (X[:, 0] - X[12, 0]) ** 2)
    model = OlsRbfRegressor(reg_lambda=0, tol=1e-10).fit(X, y)
    np.testing.assert_array_equal(model.center_indices_, [12])
    np.testing.assert_allclose(model.error_reduction_ratios_, [1.0])
    np.testing.assert_allclose(model.predict(X), y, atol=1e-12)


def test_gains_match_least_squares_and_no_duplicate_centers():
    X = np.repeat(np.linspace(-2, 2, 20), 2)[:, None]
    y = np.column_stack((np.sin(X), np.cos(X)))
    model = OlsRbfRegressor(max_centers=6, reg_lambda=0, tol=0).fit(X, y)
    assert len(np.unique(model.network.centers)) == model.n_centers_ == 6
    residual = np.sum((y - model.predict(X)) ** 2)
    assert 1 - residual / np.sum(y ** 2) == pytest.approx(model.error_reduction_ratios_.sum())
    model.fit(X, np.zeros(len(X)))
    assert model.n_centers_ == 0
    np.testing.assert_array_equal(model.predict(X), 0.0)


def test_ols_seed_and_classification():
    X, y = load_iris(return_X_y=True)
    y = np.asarray(["one", "two", "three"])[y]
    model = OlsRbfClassifier(max_centers=10, candidate_pool_size=20, seed=0).fit(X, y)
    np.testing.assert_array_equal(model.center_indices_, clone(model).fit(X, y).center_indices_)
    assert not np.array_equal(model.center_indices_, clone(model).set_params(seed=1).fit(X, y).center_indices_)
    assert cross_val_score(model, X, y, cv=3, error_score="raise").mean() > 0.85
    assert model.n_centers_ <= 10
    np.testing.assert_allclose(model.predict_proba(X).sum(axis=1), 1)


@pytest.mark.parametrize("options", [{"sigma": -0.5}, {"tol": 1.1}, {"candidate_pool_size": 0}, {"max_centers": 2.5}])
def test_invalid_ols(options):
    with pytest.raises(ValueError):
        OlsRbfRegressor(**options).fit([[1], [2]], [1, 2])
