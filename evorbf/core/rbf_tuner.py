"""Cross-validated MEALPY search with a fresh estimator for every fold."""

from copy import deepcopy
from operator import attrgetter

import numpy as np
from mealpy import FloatVar, Problem
from sklearn.base import BaseEstimator, is_classifier
from sklearn.model_selection import KFold, StratifiedKFold, check_cv
from sklearn.utils.metaestimators import available_if
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted

from evorbf.core.base_rbf import BaseRbf
from evorbf.core.optimization import seeded_clone, solve
from evorbf.core.standard_rbf import RbfRegressor, RbfClassifier
from evorbf.helpers.metrics import estimator_metric, evaluate_metrics, metric_direction
from evorbf.helpers.validation import validate_data


class HyperparameterProblem(Problem):
    """Reuse the same folds across candidates. Each fold fits its own pipeline."""

    def __init__(self, bounds=None, minmax="max", X=None, y=None, model_class=None,
                 metric_class=None, obj_name=None, cv=5, seed=None, estimator=None, **kwargs):
        super().__init__(bounds, minmax, seed=seed, **kwargs)
        self.X, self.y = X, y
        self.estimator = model_class() if estimator is None else estimator
        classification = is_classifier(self.estimator)
        self.task = "classification" if classification else "regression"
        self.obj_name = obj_name
        if isinstance(cv, (int, np.integer)):
            splitter = StratifiedKFold if classification else KFold
            self.kf = splitter(n_splits=cv, shuffle=True, random_state=seed)
        else:
            self.kf = deepcopy(check_cv(cv, y, classifier=classification))
            if getattr(self.kf, "random_state", False) is None and getattr(self.kf, "shuffle", True):
                self.kf.random_state = seed
        # Resolve slices and boolean masks to row numbers before checking disjointness.
        rows = np.arange(len(y))
        self.splits = [(rows[train], rows[valid]) for train, valid in self.kf.split(X, y)]
        if not self.splits:
            raise ValueError("cv must yield at least one fold")
        for train, valid in self.splits:
            if not train.size or not valid.size or np.intersect1d(train, valid).size:
                raise ValueError("Each CV fold needs nonempty, disjoint training and validation rows")

    def build_estimator(self, params):
        return seeded_clone(self.estimator, self.seed, params)

    def obj_func(self, x):
        params = self.decode_solution(x)
        scores = []
        for train, valid in self.splits:
            model = self.build_estimator(params)
            model.fit(self.X[train], self.y[train])
            scores.append(estimator_metric(model, self.X[valid], self.y[valid], self.task, self.obj_name))
        return float(np.mean(scores))


class NiaRbfTuner(BaseEstimator):
    """Tune a regression or classification estimator by cross-validation.

    bounds contains named MEALPY variables. Names map to set_params keys,
    including pipeline options such as rbf__size_hidden. When estimator is
    omitted, tune a standard RBF. Pass a Pipeline to fit preprocessing inside
    each fold. cv accepts an integer, a splitter or precomputed splits.
    ``best_score_`` is the unmodified PerMetrics value, including for losses.
    """

    # Keep the 2.1 public names as aliases of fitted attributes.
    problem = property(attrgetter("problem_"))
    optimizer = property(attrgetter("optimizer_"))
    best_estimator = property(attrgetter("best_estimator_"))
    best_score = property(attrgetter("best_score_"))
    best_params = property(attrgetter("best_params_"))
    loss_train = property(attrgetter("loss_train_"))

    SUPPORTED_CLS_METRICS = BaseRbf.SUPPORTED_CLS_METRICS
    SUPPORTED_REG_METRICS = BaseRbf.SUPPORTED_REG_METRICS

    def __init__(self, problem_type="regression", bounds=None, cv=5, scoring=None,
                 optim="OriginalWOA", optim_params=None, verbose=True, seed=None,
                 mode="single", n_workers=None, termination=None, estimator=None):
        self.problem_type = problem_type
        self.bounds = bounds
        self.cv = cv
        self.scoring = scoring
        self.optim = optim
        self.optim_params = optim_params
        self.verbose = verbose
        self.seed = seed
        self.mode = mode
        self.n_workers = n_workers
        self.termination = termination
        self.estimator = estimator

    @property
    def _estimator_type(self):
        return "classifier" if self.problem_type == "classification" else "regressor"

    def __sklearn_tags__(self):
        return self._default_estimator().__sklearn_tags__()

    def _more_tags(self):
        return {"multioutput": self.problem_type == "regression", "requires_y": True}

    def _default_estimator(self):
        return RbfClassifier() if self.problem_type == "classification" else RbfRegressor()

    def fit(self, X, y):
        """Search on training folds, then refit the winner on all supplied data."""
        classifier = self.problem_type == "classification"
        name = self.scoring if self.scoring is not None else ("AS" if classifier else "MSE")
        direction = metric_direction(self.problem_type, name)
        X, y = validate_data(self, X, y, dtype=float, multi_output=not classifier, y_numeric=not classifier)
        if classifier:
            check_classification_targets(y)
        estimator = self._default_estimator() if self.estimator is None else self.estimator
        if is_classifier(estimator) != classifier:
            raise ValueError("estimator must agree with problem_type")
        bounds = self.bounds
        if bounds is None:
            bounds = [FloatVar(lb=0.01, ub=3.0, name="sigmas"), FloatVar(lb=0.0, ub=1.0, name="reg_lambda")]
        problem = HyperparameterProblem(bounds, direction, X, y, estimator=estimator,
                                        obj_name=name, cv=self.cv, seed=self.seed,
                                        log_to="console" if self.verbose else None)
        if self.estimator is None and not any(bound.name == "size_hidden" for bound in problem.bounds):
            # For implicit defaults, respect the smallest fold during both CV and refitting.
            smallest = min(len(train) for train, _ in problem.splits)
            estimator.set_params(size_hidden=min(estimator.size_hidden, smallest))
        optimizer = solve(self, problem, {"epoch": 250, "pop_size": 20})
        params = problem.decode_solution(optimizer.g_best.solution)
        winner = problem.build_estimator(params).fit(X, y)
        self.training_shape_ = X.shape
        self.problem_ = problem
        self.optimizer_ = optimizer
        self.best_params_ = params
        self.best_score_ = optimizer.g_best.target.fitness
        self.best_estimator_ = winner
        self.loss_train_ = optimizer.history.list_global_best_fit
        if classifier:
            self.classes_ = winner.classes_
        elif hasattr(self, "classes_"):
            del self.classes_
        return self

    def _features(self, X):
        check_is_fitted(self, "best_estimator_")
        return validate_data(self, X, reset=False, dtype=float)

    def predict(self, X):
        X = self._features(X)
        return self.best_estimator_.predict(X)

    def _has_proba(self):
        estimator = getattr(self, "best_estimator_", self.estimator)
        return self.problem_type == "classification" and (estimator is None or hasattr(estimator, "predict_proba"))

    @available_if(_has_proba)
    def predict_proba(self, X):
        X = self._features(X)
        return self.best_estimator_.predict_proba(X)

    def score(self, X, y, **kwargs):
        X = self._features(X)
        return self.best_estimator_.score(X, y, **kwargs)

    def evaluate(self, y_true, y_pred, list_metrics=None):
        check_is_fitted(self, "best_estimator_")
        return evaluate_metrics(self.problem_type, y_true, y_pred, list_metrics, getattr(self, "classes_", None), self.training_shape_)

    def save_convergence(self, save_path="history", filename="convergence.csv"):
        BaseRbf.save_loss_train(self, save_path, filename)

    def save_performance_metrics(self, y_true, y_pred, list_metrics=None, save_path="history", filename="metrics.csv"):
        BaseRbf.save_metrics(self, y_true, y_pred, list_metrics, save_path, filename)

    save_y_predicted = BaseRbf.save_y_predicted

    def save_model(self, save_path="history", filename="network.pkl"):
        BaseRbf.save_model(self, save_path, filename)

    @staticmethod
    def load_model(load_path="history", filename="network.pkl"):
        return BaseRbf.load_model(load_path, filename)
