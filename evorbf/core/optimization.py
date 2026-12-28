"""MEALPY setup shared by network training and cross-validated tuning."""

from copy import deepcopy
import warnings

from mealpy import Optimizer, get_all_optimizers
from sklearn.base import clone


def seeded_clone(estimator, seed, params=None):
    """Clone without changing explicit seeds, including nested pipeline steps."""
    model = clone(estimator).set_params(**(params or {}))
    updates = {key: seed for key, value in model.get_params().items()
               if value is None and key.split("__")[-1] in ("seed", "random_state")}
    return model.set_params(**updates)


def make_optimizer(optim, optim_params, defaults):
    """Use a new optimizer for every fit, leaving constructor arguments unchanged."""
    if optim_params is not None and not isinstance(optim_params, dict):
        raise TypeError("optim_params must be a dict or None")
    options = deepcopy(optim_params)
    if isinstance(optim, str):
        optimizers = get_all_optimizers(verbose=False)
        if optim not in optimizers:
            raise ValueError(f"Unknown MEALPY optimizer {optim!r}")
        return optimizers[optim](**(defaults if options is None else options))
    if not isinstance(optim, Optimizer):
        raise TypeError("optim must be a MEALPY optimizer name or instance")
    optimizer = deepcopy(optim)
    if options:
        if "name" in options:
            optimizer.name = options.pop("name")
        if options:
            optimizer.set_parameters(options)
    return optimizer


def solve(estimator, problem, defaults):
    optimizer = make_optimizer(estimator.optim, estimator.optim_params, defaults)
    if estimator.mode in ("thread", "process") and not optimizer.is_parallelizable:
        warnings.warn(f"{optimizer.get_name()} only supports sequential execution. Using single mode.",
                      UserWarning, stacklevel=2)
    optimizer.solve(problem, mode=estimator.mode, n_workers=estimator.n_workers,
                    termination=deepcopy(estimator.termination), seed=estimator.seed)
    return optimizer
