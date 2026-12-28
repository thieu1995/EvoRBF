"""Shared Gaussian basis, readout and scikit-learn interface."""

import numbers
import pickle
from pathlib import Path

from operator import attrgetter

import numpy as np
import pandas as pd
from mealpy import FloatVar, get_all_optimizers
from sklearn.model_selection import train_test_split
from scipy.spatial.distance import cdist
from scipy.special import softmax
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.cluster import KMeans
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted

from evorbf.core.optimization import seeded_clone, solve
from evorbf.helpers.metrics import (PROBABILITY_METRICS, evaluate_metrics, metric_direction,
                                    get_all_classification_metrics, get_all_regression_metrics)
from evorbf.helpers.scaler import ObjectiveScaler, OneHotEncoder
from evorbf.helpers.validation import validate_data


def _positive_integer(value, name):
    if not isinstance(value, numbers.Integral) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _penalty(value):
    if value is None:
        return 0.0
    if not isinstance(value, numbers.Real) or not np.isfinite(value) or value < 0:
        raise ValueError("reg_lambda must be finite and non-negative")
    return float(value)


def _widths(sigmas, size):
    widths = np.asarray(sigmas, dtype=float)
    if widths.ndim == 0:
        widths = np.full(size, widths)
    if widths.shape != (size,) or not np.all(np.isfinite(widths) & (widths > 0)):
        raise ValueError("sigmas must be positive and finite, with one value per hidden unit or a scalar")
    return widths


def _readout(features, y, reg_lambda):
    """Solve (regularized) least squares without forming the matrix inverse."""
    penalty = _penalty(reg_lambda)
    if penalty:
        n = features.shape[1]
        features = np.vstack((features, np.sqrt(penalty) * np.eye(n)))
        y = np.concatenate((y, np.zeros((n,) + y.shape[1:])))
    return np.linalg.lstsq(features, y, rcond=None)[0]


class CustomRBF:
    """Gaussian basis with fixed centers, one width per unit and a linear readout."""

    def __init__(self, size_hidden=10, center_finder="kmeans", sigmas=2.0, reg_lambda=0.1, seed=None):
        self.size_hidden = size_hidden
        self.center_finder = center_finder
        self.sigmas = sigmas
        self.set_reg_lambda(reg_lambda)
        self.seed = seed
        self.centers = self.weights = None

    def check_reg_lambda(self, reg_lambda):
        penalty = _penalty(reg_lambda)
        return penalty, penalty > 0

    def set_reg_lambda(self, reg_lambda):
        self.reg_lambda, self.regularization = self.check_reg_lambda(reg_lambda)

    @staticmethod
    def calculate_centers(X, method="kmeans", n_clusters=5, seed=42):
        n = _positive_integer(n_clusters, "size_hidden")
        if n > len(X):
            raise ValueError(f"size_hidden={n} exceeds n_samples={len(X)} in the training split")
        if method == "kmeans":
            return KMeans(n_clusters=n, n_init="auto", random_state=seed).fit(X).cluster_centers_
        if method == "random":
            return X[np.random.default_rng(seed).choice(len(X), n, replace=False)]
        raise ValueError("center_finder must be 'kmeans' or 'random'")

    @staticmethod
    def calculate_rbf(X, c, sigma):
        return np.exp(-np.sum((X - c) ** 2, axis=1) / (2 * sigma ** 2))

    def transform_X(self, X):
        if self.centers is None:
            raise ValueError("Centers have not been fitted")
        return np.exp(-0.5 * cdist(X, self.centers, "sqeuclidean") / np.square(self.sigmas))

    def fit(self, X, y):
        self.centers = self.calculate_centers(X, self.center_finder, self.size_hidden, self.seed)
        self.sigmas = _widths(self.sigmas, self.size_hidden)
        self.weights = _readout(self.transform_X(X), y, self.reg_lambda)
        return self

    def predict(self, X):
        return self.transform_X(X) @ self.weights

    def update_weights_from_solution(self, solution, X, y):
        """Apply widths and optional L2 penalty while keeping centers fixed."""
        if self.centers is None:
            self.centers = self.calculate_centers(X, self.center_finder, self.size_hidden, self.seed)
        self.sigmas = _widths(solution[:self.size_hidden], self.size_hidden)
        if self.regularization:
            self.reg_lambda = _penalty(solution[-1])
        self.weights = _readout(self.transform_X(X), y, self.reg_lambda)

    def get_weights(self):
        return self.weights

    def set_weights(self, weights):
        self.weights = weights

    def get_weights_size(self):
        return self.weights.size


class BaseRbf(BaseEstimator):
    """Fit a network and share input validation, evaluation and persistence."""

    # Keep the 2.1 public names as aliases of fitted attributes.
    network = property(attrgetter("network_"))
    obj_scaler = property(attrgetter("obj_scaler_"))
    n_labels = property(attrgetter("n_labels_"))
    size_output = property(attrgetter("size_output_"))
    n_centers = property(attrgetter("n_centers_"))
    loss_train = property(attrgetter("loss_train_"))

    SUPPORTED_CLS_METRICS = get_all_classification_metrics()
    SUPPORTED_REG_METRICS = get_all_regression_metrics()
    CLS_OBJ_LOSSES = sorted(PROBABILITY_METRICS)

    def __init__(self, size_hidden=10, center_finder="kmeans", sigmas=2.0, reg_lambda=0.1, seed=None):
        self.size_hidden = size_hidden
        self.center_finder = center_finder
        self.sigmas = sigmas
        self.reg_lambda = reg_lambda
        self.seed = seed

    def _make_network(self):
        return CustomRBF(self.size_hidden, self.center_finder, self.sigmas, self.reg_lambda, self.seed)

    def create_network(self, X, y):
        """Construct a fresh core and target encoder for this fit."""
        if isinstance(self, ClassifierMixin):
            check_classification_targets(y)
            encoder = OneHotEncoder().fit(y)
            self.classes_ = encoder.categories_
            self.n_labels_ = len(self.classes_)
            scaler = ObjectiveScaler("softmax", encoder)
        else:
            self.size_output_ = 1 if y.ndim == 1 else y.shape[1]
            scaler = ObjectiveScaler("self")
        return self._make_network(), scaler

    def _fit_network(self, network, X, y):
        network.fit(X, y)

    def fit(self, X, y):
        """Learn centers and output weights on dense training data."""
        classifier = isinstance(self, ClassifierMixin)
        if classifier and y is not None:
            self._check_y(y)
        X, y = validate_data(self, X, y, dtype=np.float64, multi_output=not classifier, y_numeric=not classifier)
        network, scaler = self.create_network(X, y)
        self._fit_network(network, X, scaler.transform(y))
        self.training_shape_ = X.shape
        self.network_ = network
        self.obj_scaler_ = scaler
        self.n_centers_ = len(network.centers)
        self.loss_train_ = getattr(network, "loss_train", None)
        return self

    def _raw_predictions(self, X):
        check_is_fitted(self, "network_")
        return self.network_.predict(validate_data(self, X, reset=False, dtype=np.float64))

    def predict(self, X):
        """Return regression values or labels in the original class space."""
        raw = self._raw_predictions(X)
        return self.obj_scaler.inverse_transform(raw)

    def evaluate(self, y_true, y_pred, list_metrics=None):
        """Compute PerMetrics from predictions. Pass probabilities for probability losses."""
        return evaluate_metrics(self._task, y_true, y_pred, list_metrics, getattr(self, "classes_", None),
                                getattr(self, "training_shape_", None))

    def scores(self, X, y, list_metrics=None):
        """Compute metrics by name, routing classification scores to probability metrics."""
        if self._task == "classification" and list_metrics and PROBABILITY_METRICS.intersection(list_metrics):
            predictions = self.predict_proba(X)
        else:
            predictions = self.predict(X)
        return self.evaluate(y, predictions, list_metrics)

    def save_loss_train(self, save_path="history", filename="loss.csv"):
        if self.loss_train is not None:
            Path(save_path).mkdir(parents=True, exist_ok=True)
            data = {"epoch": np.arange(1, len(self.loss_train) + 1), "loss": self.loss_train}
            pd.DataFrame(data).to_csv(Path(save_path) / filename, index=False)

    def save_metrics(self, y_true, y_pred, list_metrics=None, save_path="history", filename="metrics.csv"):
        Path(save_path).mkdir(parents=True, exist_ok=True)
        results = self.evaluate(y_true, y_pred, list_metrics)
        pd.DataFrame.from_dict(results, orient="index").T.to_csv(Path(save_path) / filename, index=False)

    def save_y_predicted(self, X, y_true, save_path="history", filename="y_predicted.csv"):
        Path(save_path).mkdir(parents=True, exist_ok=True)
        data = {}
        for key, values in (("y_true", y_true), ("y_pred", self.predict(X))):
            columns = np.asarray(values).reshape(len(values), -1)
            for i, column in enumerate(columns.T):
                data[key if columns.shape[1] == 1 else f"{key}_{i}"] = column
        pd.DataFrame(data).to_csv(Path(save_path) / filename, index=False)

    def save_model(self, save_path="history", filename="core.pkl"):
        Path(save_path).mkdir(parents=True, exist_ok=True)
        if not filename.endswith(".pkl"):
            filename += ".pkl"
        with (Path(save_path) / filename).open("wb") as stream:
            pickle.dump(self, stream)

    @staticmethod
    def load_model(load_path="history", filename="core.pkl"):
        """Only load pickle files from a trusted source."""
        if not filename.endswith(".pkl"):
            filename += ".pkl"
        with (Path(load_path) / filename).open("rb") as stream:
            return pickle.load(stream)


class _ClassifierMixin(ClassifierMixin):
    _task = "classification"

    @staticmethod
    def _check_y(y):
        if isinstance(y, str):
            raise TypeError("Invalid y array type, it should be list, tuple or np.ndarray")
        y = np.asarray(y)
        if y.ndim == 2 and y.shape[1] == 1:
            y = y.ravel()
        if y.ndim != 1:
            raise TypeError("Invalid y array shape, it should be 1D vector containing labels 0, 1, 2,.. and so on.")
        classes = np.unique(y)
        return len(classes), classes

    def predict_proba(self, X):
        """Return uncalibrated softmax probabilities in ``classes_`` order."""
        return softmax(self._raw_predictions(X), axis=1)


class _RegressorMixin(RegressorMixin):
    _task = "regression"

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.target_tags.multi_output = True
        return tags

    def _more_tags(self):
        return {"multioutput": True}


class _RbfObjective:
    """Evaluate an isolated candidate with no writes to the shared network."""

    def __init__(self, X_train, X_valid, y_train, y_valid, task, name, regularization, centers, move):
        self.training_shape = X_train.shape
        self.y_train, self.y_valid = y_train, y_valid
        self.task, self.name = task, name
        self.regularization = regularization
        self.centers, self.move = centers, move
        self.n_params = len(centers) + int(regularization)
        if move:
            self.X_train, self.X_valid = X_train, X_valid
            self.low, self.high = X_train.min(axis=0), X_train.max(axis=0)
        else:
            self.distances = self._distances(X_train, X_valid, centers)

    @staticmethod
    def _distances(train, valid, centers):
        return cdist(train, centers, "sqeuclidean"), cdist(valid, centers, "sqeuclidean")

    def decode(self, solution):
        params = solution[:self.n_params]
        if not self.move:
            return params, self.centers
        offsets = solution[self.n_params:].reshape(self.centers.shape)
        centers = self.centers + offsets * (self.high - self.low)
        return params, np.clip(centers, self.low, self.high)

    def __call__(self, solution):
        params, centers = self.decode(solution)
        train, valid = self._distances(self.X_train, self.X_valid, centers) if self.move else self.distances
        widths = params[:len(centers)]
        penalty = params[-1] if self.regularization else 0
        scale = -0.5 / np.square(widths)
        weights = _readout(np.exp(train * scale), self.y_train, penalty)
        predictions = np.exp(valid * scale) @ weights
        targets, classes = self.y_valid, None
        if self.task == "classification":
            classes = np.arange(predictions.shape[1])
            targets = targets.argmax(axis=1)
            if self.name in PROBABILITY_METRICS:
                if len(classes) < 2:
                    raise ValueError(f"{self.name} requires at least two classes")
                predictions = softmax(predictions, axis=1)
            else:
                predictions = predictions.argmax(axis=1)
        result = evaluate_metrics(self.task, targets, predictions, [self.name], classes, self.training_shape)
        return float(np.mean(result[self.name]))


class BaseNiaRbf(BaseRbf):
    """Optimize Gaussian widths and optionally the L2 penalty with MEALPY.

    Set validation_fraction to a fraction in (0, 1) to select candidates on
    held-out data or None to optimize the training objective. A positive
    center_search_radius also learns center offsets, expressed as fractions
    of the training feature ranges. Final readout weights use all fit rows.
    """

    # Keep the 2.1 public names as aliases of fitted attributes.
    optimizer = property(attrgetter("optimizer_"))

    SUPPORTED_OPTIMIZERS = list(get_all_optimizers(verbose=False))
    SUPPORTED_CLS_OBJECTIVES = BaseRbf.SUPPORTED_CLS_METRICS
    SUPPORTED_REG_OBJECTIVES = BaseRbf.SUPPORTED_REG_METRICS

    def __init__(self, size_hidden=10, center_finder="kmeans", regularization=False,
                 obj_name=None, optim="BaseGA", optim_params=None, verbose=True, seed=None,
                 lb=None, ub=None, mode="single", n_workers=None, termination=None,
                 validation_fraction=0.2, center_search_radius=0.0, transformer=None):
        self.size_hidden = size_hidden
        self.center_finder = center_finder
        self.regularization = regularization
        self.obj_name = obj_name
        self.optim = optim
        self.optim_params = optim_params
        self.verbose = verbose
        self.seed = seed
        self.lb = lb
        self.ub = ub
        self.mode = mode
        self.n_workers = n_workers
        self.termination = termination
        self.validation_fraction = validation_fraction
        self.center_search_radius = center_search_radius
        self.transformer = transformer

    def _make_network(self):
        return CustomRBF(self.size_hidden, self.center_finder,
                         reg_lambda=0.1 if self.regularization else 0.0, seed=self.seed)

    @staticmethod
    def _set_lb_ub(lb, ub, n_dims, lb_default, ub_default):
        def expand(bound, default):
            values = np.asarray(default if bound is None else bound, dtype=float).ravel()
            if values.size not in (1, n_dims) or not np.isfinite(values).all():
                raise ValueError(f"Bounds must have length 1 or {n_dims} and be finite")
            return np.broadcast_to(values, (n_dims,)).copy()

        lower, upper = expand(lb, lb_default), expand(ub, ub_default)
        if np.any(lower >= upper):
            raise ValueError("Each lower bound must be smaller than its upper bound")
        return lower, upper

    def _split(self, y):
        indices = np.arange(len(y))
        fraction = self.validation_fraction
        if fraction is None:
            return indices, indices
        if not isinstance(fraction, numbers.Real) or not 0 < fraction < 1:
            raise ValueError("validation_fraction must be between 0 and 1 or None")
        stratify = y.argmax(axis=1) if self._task == "classification" else None
        return train_test_split(indices, test_size=fraction, stratify=stratify, random_state=self.seed)

    def _raw_predictions(self, X):
        check_is_fitted(self, "network_")
        X = validate_data(self, X, reset=False, dtype=float)
        if self.transformer_ is not None:
            X = self.transformer_.transform(X)
        return self.network_.predict(X)

    def objective_function(self, solution):
        """Re-evaluate a candidate on the fitted search split."""
        check_is_fitted(self, "optimizer_")
        return self.optimizer_.problem.obj_func(solution)

    def _fit_network(self, network, X, y):
        name = self.obj_name if self.obj_name is not None else ("AS" if self._task == "classification" else "MSE")
        direction = metric_direction(self._task, name)
        train, valid = self._split(y)
        self.transformer_ = None
        if self.transformer is not None:
            self.transformer_ = seeded_clone(self.transformer, self.seed).fit(X[train])
            X = self.transformer_.transform(X)
        X_train = X[train]
        network.centers = network.calculate_centers(X_train, self.center_finder, self.size_hidden, self.seed)
        n_dims = self.size_hidden + int(self.regularization)
        upper = max(1.0, float(np.linalg.norm(np.ptp(X_train, axis=0))))
        lb, ub = self._set_lb_ub(self.lb, self.ub, n_dims, 1e-6, upper)
        if np.any(lb[:self.size_hidden] <= 0) or np.any(lb < 0):
            raise ValueError("Width bounds must be positive and L2 bounds non-negative")
        radius = self.center_search_radius
        if not isinstance(radius, numbers.Real) or not 0 <= radius <= 1:
            raise ValueError("center_search_radius must be in [0, 1]")
        if radius:
            extent = np.full(network.centers.size, radius)
            lb, ub = np.r_[lb, -extent], np.r_[ub, extent]
        objective = _RbfObjective(X_train, X[valid], y[train], y[valid], self._task, name,
                                  self.regularization, network.centers, bool(radius))
        problem = {"obj_func": objective, "bounds": FloatVar(lb=lb, ub=ub), "minmax": direction,
                   "log_to": "console" if self.verbose else None}
        optimizer = solve(self, problem, {"epoch": 500, "pop_size": 30})
        self.initial_centers_ = network.centers.copy()
        params, network.centers = objective.decode(optimizer.g_best.solution)
        network.update_weights_from_solution(params, X, y)
        network.loss_train = np.asarray(optimizer.history.list_global_best_fit)
        self.optimizer_ = optimizer
        self.best_score_ = optimizer.g_best.target.fitness
        self.train_indices_, self.validation_indices_ = train, valid
        self.obj_name_ = name
