"""Nature-inspired training for single-layer RBFs."""

from evorbf.core.base_rbf import BaseNiaRbf, _ClassifierMixin, _RegressorMixin


class NiaRbfRegressor(_RegressorMixin, BaseNiaRbf):
    """Learn one width per center with a MEALPY optimizer.

    The default objective is MSE. Set regularization=True to append an L2
    coefficient to the search vector. lb and ub are scalar or per-coordinate
    bounds. validation_fraction defaults to 0.2. See BaseNiaRbf for refitting.
    """


class NiaRbfClassifier(_ClassifierMixin, BaseNiaRbf):
    """Learn widths with a stratified validation split and accuracy by default.

    Set obj_name to any supported classification objective. Probability metrics
    use the softmax scores. Set validation_fraction=None for in-sample training.
    """
