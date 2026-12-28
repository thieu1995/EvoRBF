import numpy as np
import pytest
from scipy.spatial.distance import cdist
from sklearn.base import clone
from sklearn.datasets import load_iris
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.utils.estimator_checks import check_estimator

from evorbf import (DataTransformer, DeepRbfClassifier, DeepRbfRegressor,
                    NiaRbfTuner, RbfTransformer, RbfRegressor, SequenceVar)


@pytest.mark.parametrize("include_all", [True, False])
def test_layer_composition(include_all):
    X, y = load_iris(return_X_y=True)
    transform = RbfTransformer((7, 4), "random", (2.0, 0.4), include_all, seed=0)
    features = transform.fit_transform(X)
    a, b = transform.centers_
    assert b.shape == (4, 7)
    hidden = np.exp(-cdist(X, a, "sqeuclidean") / 8)
    last = np.exp(-cdist(hidden, b, "sqeuclidean") / (2 * 0.4 ** 2))
    np.testing.assert_allclose(features, np.hstack([hidden, last]) if include_all else last)
    pipe = make_pipeline(clone(transform), Ridge(alpha=0.1, fit_intercept=False))
    reg = DeepRbfRegressor((7, 4), "random", (2.0, 0.4), include_all_layers=include_all, seed=0)
    np.testing.assert_allclose(reg.fit(X, y).predict(X), pipe.fit(X, y).predict(X))


def test_deep_classification_and_tuning():
    X, y = load_iris(return_X_y=True)
    y = np.array(["a", "b", "c"])[y]
    pipe = make_pipeline(DataTransformer(), DeepRbfClassifier(center_finder="random", seed=3))
    grid = GridSearchCV(pipe, {"deeprbfclassifier__hidden_layer_sizes": [(8,), (12, 6)]}, cv=3, error_score="raise")
    assert grid.fit(X, y).score(X, y) > 0.85
    tuner = NiaRbfTuner("classification", [SequenceVar([(8,), (12, 6)], name="deeprbfclassifier__hidden_layer_sizes")],
                        estimator=pipe, seed=0, cv=2, verbose=False, optim_params={"epoch": 1, "pop_size": 5})
    tuner.fit(X, y)
    assert tuner.best_estimator_[-1].hidden_layer_sizes in [(8,), (12, 6)]
    assert tuner.predict(X[:1])[0] in y


def test_single_layer_and_degenerate_data():
    X, y = load_iris(return_X_y=True)
    deep = DeepRbfRegressor((8,), sigmas=2.0, seed=0).fit(X, y)
    shallow = RbfRegressor(8, seed=0)
    shallow.seed = int(np.random.default_rng(0).integers(0, 2 ** 32))
    np.testing.assert_allclose(deep.predict(X), shallow.fit(X, y).predict(X))
    data = np.ones((30, 2))
    t = RbfTransformer((6, 3), "random", seed=42)
    np.testing.assert_array_equal(t.fit_transform(data), np.ones((30, 9)))
    for params in ({"hidden_layer_sizes": ()}, {"sigmas": [1]}, {"sigmas": 0}):
        with pytest.raises(ValueError):
            clone(t).set_params(**params).fit(data)


def test_transformer_contract():
    check_estimator(RbfTransformer((6, 3), seed=42))
