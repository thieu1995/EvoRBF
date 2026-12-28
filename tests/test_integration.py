"""Public estimator contracts and regression tests across Python versions."""

import numpy as np
import pandas as pd
import pytest
from mealpy import WOA
from sklearn.base import clone, is_classifier, is_regressor
from sklearn.datasets import load_iris
from sklearn.exceptions import NotFittedError
from sklearn.metrics import accuracy_score, log_loss, r2_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, KFold, cross_validate
from sklearn.pipeline import Pipeline

from evorbf import (RbfClassifier, RbfRegressor, AdvancedRbfClassifier, AdvancedRbfNet, AdvancedRbfRegressor,
                    DeepRbfRegressor, DeepRbfClassifier, OlsRbfRegressor, OlsRbfClassifier,
                    GradientRbfRegressor, GradientRbfClassifier,
                    DataTransformer, NiaRbfClassifier, NiaRbfRegressor, NiaRbfTuner, FloatVar, Data)
from evorbf.helpers.center_finder import RandomFinder
from evorbf.helpers.kernel import GaussianKernel
from evorbf.helpers.metrics import get_metric_sklearn

SMALL = dict(optim="OriginalWOA", optim_params={"epoch": 2, "pop_size": 5}, verbose=False, seed=0)


@pytest.fixture
def iris():
    X, y = load_iris(return_X_y=True)
    return X, np.asarray(["red", "green", "blue"])[y]


@pytest.mark.parametrize("model,grid", [
    (RbfClassifier(seed=5), {"size_hidden": [5, 10]}),
    (AdvancedRbfClassifier(seed=5), {"has_bias": [False, True]}),
    (NiaRbfClassifier(**SMALL), {"regularization": [False, True]}),
])
def test_pipeline_grid_search_and_labels(model, grid, iris):
    X, y = iris
    X = pd.DataFrame(X)
    assert is_classifier(model)
    with pytest.raises(NotFittedError):
        model.predict(X)
    pipe = Pipeline([("scale", DataTransformer("standard")), ("rbf", model)])
    param_grid = {"rbf__" + name: values for name, values in grid.items()}
    search = GridSearchCV(pipe, param_grid, cv=3, scoring="neg_log_loss", error_score="raise").fit(X, pd.Series(y))
    best = search.best_estimator_
    predictions = best.predict(X)
    probabilities = best.predict_proba(X)
    np.testing.assert_array_equal(predictions, best.classes_[probabilities.argmax(axis=1)])
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    assert best.predict(X.iloc[:1]).shape == (1,)
    assert best.score(X, y) == accuracy_score(y, predictions)
    metrics = best["rbf"].scores(best["scale"].transform(X), y, ["AS", "F1S", "CEL", "BAS", "ECE", "APS"])
    assert metrics["CEL"] == pytest.approx(log_loss(y, probabilities))
    assert metrics["AS"] == best.score(X, y)
    assert np.isfinite(list(metrics.values())).all()


@pytest.mark.parametrize("model", [RbfRegressor(seed=0), AdvancedRbfRegressor(has_bias=True), NiaRbfRegressor(**SMALL)])
def test_multioutput_regression_and_cv(model, iris):
    X, _ = iris
    y = X[:, :2]
    assert is_regressor(model)
    assert not hasattr(model, "predict_proba")
    result = cross_validate(model, X, y, scoring=get_metric_sklearn("regression", ["MSE", "MedAE", "WAPE"]),
                            cv=2, error_score="raise")
    assert np.all(result["test_MSE"] <= 0)
    prediction = model.fit(X, y).predict(X)
    assert prediction.shape == y.shape
    assert model.score(X, y) == pytest.approx(r2_score(y, prediction))
    assert model.score(X, y + 100) < 0
    with pytest.raises(ValueError, match="features"):
        model.predict(X[:, :-1])


def test_binary_probability_routing(iris):
    X, y = iris
    y = np.where(y == "red", 5, 8)
    model = RbfClassifier(seed=0).fit(X, y)
    prob = model.predict_proba(X)
    scores = model.scores(X, y, ["AUC", "ROC-AUC", "BSL", "CEL", "MCE", "HML"])
    assert scores["AUC"] == scores["ROC-AUC"] == pytest.approx(roc_auc_score(y, prob[:, 1]))
    assert scores["BSL"] == pytest.approx(np.mean((prob[:, 1] - (y == 8)) ** 2))
    scorer = get_metric_sklearn(metric_names=["CEL"])["CEL"]
    assert scorer(model, X, y) == pytest.approx(-log_loss(y, prob))
    with pytest.raises(ValueError, match="Unknown"):
        model.scores(X, y, ["XYZ"])


@pytest.mark.parametrize("finder", ["random", "kmeans", RandomFinder()])
def test_advanced_seed_refit_and_clone(finder, iris):
    X, y = iris
    model = AdvancedRbfClassifier(center_finder=finder, rbf_kernel=GaussianKernel(), seed=0)
    p = model.fit(X, y).predict_proba(X)
    np.testing.assert_allclose(p, model.fit(X, y).predict_proba(X))
    np.testing.assert_allclose(p, clone(model).fit(X, y).predict_proba(X))
    assert not np.allclose(p, clone(model).set_params(seed=1).fit(X, y).predict_proba(X))


@pytest.mark.parametrize("lmbda", [None, 0, 2, 0.5])
def test_transform_roundtrip_and_refit(lmbda):
    X = np.arange(-8, 8).reshape(8, 2)
    scaler = DataTransformer(("yeo-johnson", "standard"), [{"lmbda": lmbda}, {}])
    transformed = clone(scaler)
    np.testing.assert_allclose(transformed.inverse_transform(transformed.fit_transform(X)), X, atol=1e-10)
    with pytest.raises(ValueError):
        DataTransformer(["minmax", "standard"], [{}]).fit(X)


def test_disjoint_data_splits():
    data = Data(np.arange(100)[:, None], np.arange(100) % 2)
    data.split_train_validation_test(stratify=True, random_state=0)
    assert [len(x) for x in (data.X_train, data.X_valid, data.X_test)] == [60, 20, 20]
    assert len(np.unique(np.vstack((data.X_train, data.X_valid, data.X_test)))) == 100
    assert data.y_valid.mean() == 0.5
    split = data.split_train_test(inplace=False)
    assert len(split[0]) == 80 and len(data.X_train) == 60


@pytest.mark.parametrize("mode", ["single", "swarm", "thread", "process"])
def test_repeatable_optimization_and_validation(mode, iris):
    X, _ = iris
    X = -X
    y = X[:, 0]
    model = NiaRbfRegressor(**SMALL, mode=mode, n_workers=2 if mode == "thread" else None,
                            regularization=True, center_finder="random", lb=np.array([0.001]))
    model.fit(X, y)
    assert model.optimizer.mode == mode
    assert not set(model.train_indices_).intersection(model.validation_indices_)
    assert all(any(np.array_equal(c, row) for row in X[model.train_indices_]) for c in model.network.centers)
    best = model.optimizer.g_best.solution.copy()
    assert model.network.reg_lambda == best[-1]
    assert model.objective_function(best) == pytest.approx(model.best_score_)
    pred = model.predict(X)
    model.fit(X, y)
    np.testing.assert_allclose(best, model.optimizer.g_best.solution)
    np.testing.assert_allclose(pred, model.predict(X))


def test_optimizer_inputs_not_mutated(iris):
    X, y = iris
    optimizer = WOA.OriginalWOA(epoch=3, pop_size=5)
    options = dict(name="test", epoch=1)
    model = NiaRbfClassifier(optim=optimizer, optim_params=options, obj_name="CEL", seed=0, verbose=False)
    model.fit(X, y)
    assert optimizer.epoch == 3 and options == {"name": "test", "epoch": 1}
    assert model.optimizer.epoch == 1
    assert model.best_score_ == pytest.approx(model.objective_function(model.optimizer.g_best.solution))
    with pytest.raises(ValueError, match="objective"):
        model.set_params(obj_name="MSE").fit(X, y)


def test_tuner_pipeline_and_cv(iris):
    X, y = iris
    pipe = Pipeline([("scale", DataTransformer("standard")), ("model", RbfClassifier(center_finder="random"))])
    bounds = [FloatVar(lb=0.1, ub=2., name="model__sigmas")]
    tuner = NiaRbfTuner("classification", estimator=pipe, bounds=bounds, cv=3, scoring="CEL", **SMALL)
    assert is_classifier(tuner)
    tuner.fit(X, y)
    assert tuner.best_estimator_["model"].seed == 0 and not hasattr(pipe["scale"], "scalers_")
    scores = []
    for train, valid in tuner.problem.splits:
        assert not set(train).intersection(valid)
        assert len(np.unique(y[valid])) == 3
        winner = clone(tuner.best_estimator_).fit(X[train], y[train])
        scores.append(log_loss(y[valid], winner.predict_proba(X[valid])))
    assert tuner.best_score == pytest.approx(np.mean(scores))
    threaded = clone(tuner).set_params(mode="thread", n_workers=2).fit(X, y)
    np.testing.assert_allclose(threaded.predict_proba(X), tuner.predict_proba(X))
    assert threaded.best_params == tuner.best_params
    assert tuner.score(X, y) == accuracy_score(y, tuner.predict(X))


@pytest.mark.parametrize("kwargs", [{"lb": [0.1, 0.2]}, {"lb": 2, "ub": 1}, {"lb": -1},
                                    {"validation_fraction": 1}, {"optim": "invalid"}])
def test_invalid_search_inputs(kwargs, iris):
    X, _ = iris
    with pytest.raises(ValueError):
        NiaRbfRegressor(**kwargs).fit(X, X[:, 0])


@pytest.mark.parametrize("estimator", [
    RbfRegressor(sigmas=3.0, seed=5),
    RbfClassifier(seed=0),
    AdvancedRbfRegressor(center_finder="kmeans", kernel_params={"sigma": 3.0}, seed=5),
    AdvancedRbfClassifier(),
    AdvancedRbfNet(center_finder="kmeans", kernel_params={"sigma": 3.0}, seed=5),
    DataTransformer(),
    DeepRbfRegressor((10, 6), seed=42),
    DeepRbfClassifier((8, 4), seed=5),
    OlsRbfRegressor(seed=0),
    OlsRbfClassifier(seed=0),
    GradientRbfRegressor(seed=5, max_iter=10),
    GradientRbfClassifier(seed=5, max_iter=10),
    NiaRbfRegressor(validation_fraction=None, lb=2.5, ub=4.0, **SMALL),
    NiaRbfClassifier(size_hidden=8, **SMALL),
    NiaRbfTuner("classification", cv=2, **SMALL),
    NiaRbfTuner("regression", cv=2, **SMALL),
])
def test_sklearn_estimator_checks(estimator):
    from sklearn.utils.estimator_checks import check_estimator
    check_estimator(estimator)


def test_registered_permetrics(iris):
    X, y = iris
    reg = RbfRegressor(seed=0).fit(X, X[:, 0])
    cls = RbfClassifier(seed=0).fit(X, y)
    for model, target, names in [(reg, X[:, 0], reg.SUPPORTED_REG_METRICS),
                                 (cls, y, cls.SUPPORTED_CLS_METRICS)]:
        results = model.scores(X, target, list(names))
        assert set(results) == set(names)
        assert np.isfinite(list(results.values())).all()
    assert reg.scores(X, X[:, 0], ["AR2"])["AR2"] == pytest.approx(
        1 - (1 - reg.score(X, X[:, 0])) * (len(X) - 1) / (len(X) - X.shape[1] - 1))


def test_internal_scaler_excludes_validation(iris):
    X, _ = iris
    scaler = DataTransformer("standard")
    model = NiaRbfRegressor(**SMALL, obj_name="AR2", transformer=scaler).fit(X, X[:, 0])
    assert not hasattr(scaler, "scalers_")
    np.testing.assert_allclose(model.transformer_.scalers_[0].mean_, X[model.train_indices_].mean(axis=0))
    assert np.isfinite(model.best_score_)
    np.testing.assert_allclose(model.predict(X), model.network.predict(model.transformer_.transform(X)))


def test_custom_splits_seed_and_overlap(iris):
    X, _ = iris
    splitter = KFold(3, shuffle=True)
    model = NiaRbfTuner(cv=splitter, **SMALL).fit(X, X[:, 0])
    assert splitter.random_state is None
    again = clone(model).fit(X, X[:, 0])
    for first, second in zip(model.problem.splits, again.problem.splits):
        np.testing.assert_array_equal(first[1], second[1])
    assert model.best_params_ == again.best_params_
    with pytest.raises(ValueError, match="disjoint"):
        clone(model).set_params(cv=[([0, 1, 2], [2, 3])]).fit(X, X[:, 0])


def test_small_fold_implicit_centers_and_one_class():
    X = np.arange(12, dtype=float)[:, None]
    y = np.full(12, "single")
    tuner = NiaRbfTuner("classification", cv=2, **SMALL).fit(X, y)
    assert tuner.best_estimator_.size_hidden == 6
    model = NiaRbfClassifier(size_hidden=4, **SMALL).fit(X, y)
    np.testing.assert_array_equal(model.predict(X), y)
    with pytest.raises(ValueError, match="classes"):
        clone(model).set_params(obj_name="CEL").fit(X, y)


def test_process_tuner_matches_generation_updates(iris):
    X, y = iris
    options = dict(optim_params={"epoch": 1, "pop_size": 5}, seed=42, verbose=False, cv=2)
    sequential = NiaRbfTuner("classification", mode="swarm", **options).fit(X, y)
    parallel = clone(sequential).set_params(mode="process").fit(X, y)
    assert parallel.optimizer.mode == "process"
    assert sequential.best_params_ == parallel.best_params_
    np.testing.assert_allclose(sequential.predict_proba(X), parallel.predict_proba(X))
