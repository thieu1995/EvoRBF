import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import make_regression

from evorbf import NiaRbfRegressor


@pytest.mark.parametrize("regularization", [False, True])
def test_joint_search_bounds_refit_and_parallelism(regularization):
    X, y = make_regression(n_samples=80, n_features=3, random_state=42)
    X[:, -1] = -1.0
    model = NiaRbfRegressor(size_hidden=4, regularization=regularization, center_search_radius=0.1,
                            optim="OriginalWOA", optim_params={"epoch": 3, "pop_size": 6}, seed=42,
                            mode="swarm", verbose=False).fit(X, y)
    train = X[model.train_indices_]
    best = model.optimizer_.g_best.solution
    n_params = 4 + int(regularization)
    assert len(best) == n_params + 12
    expected = model.initial_centers_ + best[n_params:].reshape(4, 3) * np.ptp(train, axis=0)
    np.testing.assert_allclose(model.network.centers, np.clip(expected, train.min(axis=0), train.max(axis=0)))
    np.testing.assert_allclose(model.network.sigmas, best[:4])
    assert model.network.reg_lambda == (best[4] if regularization else 0.0)
    assert model.objective_function(best) == pytest.approx(model.best_score_)
    threaded = clone(model).set_params(mode="thread", n_workers=2).fit(X, y)
    np.testing.assert_allclose(threaded.loss_train_, model.loss_train_)
    np.testing.assert_allclose(threaded.predict(X), model.predict(X))


def test_validation_does_not_influence_center_bounds():
    X, y = make_regression(n_samples=60, n_features=4, random_state=1)
    model = NiaRbfRegressor(size_hidden=4, center_search_radius=0.2, seed=3, verbose=False,
                            optim="OriginalWOA", optim_params={"epoch": 1, "pop_size": 5}).fit(X, y)
    X[model.validation_indices_] = 1e4
    other = clone(model).fit(X, y)
    np.testing.assert_allclose(other.initial_centers_, model.initial_centers_)
    np.testing.assert_allclose(other.optimizer.problem.ub, model.optimizer.problem.ub)
    assert other.network.centers.max() <= X[model.train_indices_].max()
    with pytest.raises(ValueError, match="center_search_radius"):
        model.set_params(center_search_radius=-0.1).fit(X, y)
