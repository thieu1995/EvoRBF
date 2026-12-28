"""Single-layer Gaussian RBF estimators."""

from evorbf.core.base_rbf import BaseRbf, _ClassifierMixin, _RegressorMixin


class RbfRegressor(_RegressorMixin, BaseRbf):
    """Fit a Gaussian basis followed by a least-squares or ridge readout.

    Set size_hidden to the number of centers and center_finder to "kmeans"
    or "random". Use a positive scalar or one value per center for sigmas.
    reg_lambda controls the L2 penalty (zero disables it). Set seed to an
    integer to reproduce the centers. Supports multiple regression targets.
    """


class RbfClassifier(_ClassifierMixin, BaseRbf):
    """Fit a Gaussian basis to one-hot encoded labels.

    size_hidden, center_finder, sigmas, reg_lambda and seed have the same
    meaning as in RbfRegressor. predict_proba applies softmax to the linear
    outputs and predict restores the original labels.
    """
