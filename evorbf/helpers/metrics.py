"""PerMetrics evaluation and scikit-learn scoring adapters."""

from functools import partial

import numpy as np
from permetrics import ClassificationMetric, RegressionMetric
from sklearn.preprocessing import LabelEncoder

# PerMetrics also accepts hard predictions for some losses. Prefer the actual
# scores when an estimator is available, even for binary problems.
PROBABILITY_METRICS = frozenset({
    "CEL", "HGL", "KLDL", "BSL", "AUC", "ROC", "ROC-AUC", "GINI",
    "APS", "TKAS", "ECE", "MCE",
})


def _directions(metric_class, excluded=()):
    return {key: info["type"] for key, info in metric_class.SUPPORT.items()
            if key not in excluded and info["type"] in ("min", "max") and hasattr(metric_class, key)}


def get_all_regression_metrics():
    """Return scalar regression objectives with a known optimization direction."""
    return _directions(RegressionMetric, ("RE", "RB", "AE", "SE", "SLE"))


def get_all_classification_metrics():
    """Return classification objectives with a known optimization direction."""
    return _directions(ClassificationMetric)


def metric_direction(task, name):
    """Validate an objective against its task before starting a search."""
    if task == "classification":
        metrics = get_all_classification_metrics()
    elif task == "regression":
        metrics = get_all_regression_metrics()
    else:
        raise ValueError("problem_type must be 'classification' or 'regression'")
    if name not in metrics:
        raise ValueError(f"Unsupported {task} objective {name!r}. Choose from {list(metrics)}")
    return metrics[name]


def _classification_inputs(y_true, y_pred, classes):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    matrix = y_pred.ndim == 2 and y_pred.shape[1] > 1
    if y_true.ndim == 2 and y_true.shape[1] > 1:
        classes = np.arange(y_true.shape[1])
        y_true = y_true.argmax(axis=1)
    encoder = LabelEncoder().fit(y_true.ravel() if classes is None else classes)
    true = encoder.transform(y_true.ravel())
    if matrix:
        if y_pred.shape[1] != len(encoder.classes_):
            raise ValueError("Expected one score column per class")
        return true, y_pred.argmax(axis=1), y_pred, len(encoder.classes_)
    pred = y_pred.ravel()
    if pred.dtype.kind == "f" and len(encoder.classes_) == 2 and not np.isin(pred, encoder.classes_).all():
        return true, (pred >= 0.5).astype(int), pred, 2
    labels = encoder.transform(pred)
    return true, labels, labels, len(encoder.classes_)


def evaluate_metrics(task, y_true, y_pred, metrics=None, classes=None, training_shape=None):
    """Evaluate named metrics or a mapping of names to PerMetrics keyword arguments."""
    if task == "classification":
        true, labels, scores, n_classes = _classification_inputs(y_true, y_pred, classes)
        evaluator = ClassificationMetric(true, labels)
        prob_evaluator = ClassificationMetric(true, scores)
        defaults = ("AS", "RS")
    elif task == "regression":
        evaluator = RegressionMetric(np.asarray(y_true), np.asarray(y_pred))
        defaults = ("MSE", "MAE")
    else:
        raise ValueError("Expected task 'classification' or 'regression'")
    if metrics is None:
        metrics = defaults
    if isinstance(metrics, (list, tuple)):
        metrics = dict.fromkeys(metrics)
    if not isinstance(metrics, dict):
        raise ValueError("metrics must be a sequence of names or a dict")
    results = {}
    for name, options in metrics.items():
        if name not in evaluator.SUPPORT:
            raise ValueError(f"Unknown {task} metric {name!r}")
        kwargs = dict(options or {})
        target = evaluator
        if name in ("AR2", "ACOD", "RSE") and training_shape is not None:
            kwargs.setdefault("X_shape", training_shape)
            rows, columns = kwargs["X_shape"]
            if rows <= columns + 1:
                raise ValueError(f"{name} requires more training rows than features plus one")
        if task == "classification":
            if name in PROBABILITY_METRICS:
                target = prob_evaluator
            elif n_classes > 2:
                kwargs.setdefault("average", "weighted")
        results[name] = getattr(target, name)(**kwargs)
    return results


def get_metrics(problem, y_true, y_pred, metrics=None, testcase="test"):
    """Evaluate metrics, optionally appending a dataset name to each key."""
    if problem == "classification" and isinstance(metrics, (list, tuple)):
        metrics = {name: {"average": "weighted"} for name in metrics}
    results = evaluate_metrics(problem, y_true, y_pred, metrics)
    return {f"{key}_{testcase}" if testcase else key: value for key, value in results.items()}


def estimator_metric(estimator, X, y, task, name, sign=1):
    """Evaluate a single objective, averaging across regression outputs."""
    use_probs = task == "classification" and name in PROBABILITY_METRICS
    pred = estimator.predict_proba(X) if use_probs else estimator.predict(X)
    classes = getattr(estimator, "classes_", None)
    fitted = estimator.steps[-1][1] if hasattr(estimator, "steps") else estimator
    shape = getattr(fitted, "training_shape_", None)
    value = evaluate_metrics(task, y, pred, [name], classes, shape)[name]
    return sign * float(np.mean(value))


def get_metric_sklearn(task="classification", metric_names=None):
    """Build scorers for cross_validate. Losses are negated for maximization."""
    if metric_names is None:
        metric_names = ("AS",) if task == "classification" else ("R2",)
    return {name: partial(estimator_metric, task=task, name=name,
                          sign=-1 if metric_direction(task, name) == "min" else 1)
            for name in metric_names}
