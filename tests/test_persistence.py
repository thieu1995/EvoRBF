"""Model and metric exports should survive a fresh fit and a round trip."""

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_iris

from evorbf import (RbfRegressor, AdvancedRbfRegressor, DeepRbfRegressor, GradientRbfRegressor,
                    OlsRbfRegressor, NiaRbfRegressor, NiaRbfTuner, DataTransformer)


@pytest.mark.parametrize("model", [
    RbfRegressor(seed=10),
    AdvancedRbfRegressor(has_bias=True),
    DeepRbfRegressor(seed=10),
    GradientRbfRegressor(seed=10, max_iter=5),
    OlsRbfRegressor(seed=10),
    NiaRbfRegressor(seed=10, optim="OriginalWOA", optim_params={"epoch": 2, "pop_size": 5},
                    verbose=False, transformer=DataTransformer()),
])
def test_model_and_exports(model, tmp_path):
    X, _ = load_iris(return_X_y=True)
    y = X[:, :2]
    model.fit(X, y)
    model.save_model(tmp_path, "model")
    loaded = model.load_model(tmp_path, "model.pkl")
    predicted = model.predict(X)
    np.testing.assert_allclose(loaded.predict(X), predicted)
    loaded.save_y_predicted(X, y, tmp_path)
    table = pd.read_csv(tmp_path / "y_predicted.csv")
    assert table.columns.tolist() == ["y_true_0", "y_true_1", "y_pred_0", "y_pred_1"]
    np.testing.assert_allclose(table.to_numpy(), np.column_stack((y, predicted)))
    loaded.save_metrics(y, predicted, ["MAE", "MSE"], save_path=tmp_path)
    scores = pd.read_csv(tmp_path / "metrics.csv")
    np.testing.assert_allclose(scores["MSE"], ((y - predicted) ** 2).mean(axis=0))
    if model.loss_train is not None:
        loaded.save_loss_train(tmp_path)
        np.testing.assert_allclose(pd.read_csv(tmp_path / "loss.csv")["loss"], model.loss_train)


def test_tuner_round_trip(tmp_path):
    X, y = load_iris(return_X_y=True)
    tuner = NiaRbfTuner("classification", cv=2, seed=2, verbose=False, optim_params={"epoch": 2, "pop_size": 5})
    tuner.fit(X, y).save_model(tmp_path)
    loaded = NiaRbfTuner.load_model(tmp_path)
    np.testing.assert_array_equal(loaded.predict(X), tuner.predict(X))
    loaded.save_convergence(tmp_path)
    loaded.save_performance_metrics(y, loaded.predict(X), save_path=tmp_path)
    assert pd.read_csv(tmp_path / "metrics.csv")["AS"].iloc[0] == pytest.approx(tuner.score(X, y))
    np.testing.assert_allclose(pd.read_csv(tmp_path / "convergence.csv")["loss"], tuner.loss_train_)
