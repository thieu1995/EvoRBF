"""Supervised forward selection of RBF centers by orthogonal least squares."""

import numbers

import numpy as np
from scipy.spatial.distance import cdist

from evorbf.core.base_rbf import (BaseRbf, CustomRBF, _ClassifierMixin, _RegressorMixin,
                                  _positive_integer, _readout, _widths)


def _select_centers(features, targets, limit, tol):
    """Select the column with the greatest additional explained target energy."""
    residual_basis = features.copy()
    targets = targets.reshape(len(targets), -1).astype(float)
    total = np.sum(targets ** 2)
    selected, gains = [], []
    # Exclude numerically dependent columns, including repeated samples.
    threshold = np.finfo(float).eps * np.max(np.sum(features ** 2, axis=0))
    for _ in range(min(limit, features.shape[1])):
        norms = np.sum(residual_basis ** 2, axis=0)
        projections = np.sum((residual_basis.T @ targets) ** 2, axis=1)
        decrease = np.divide(projections, norms, out=np.zeros_like(norms), where=norms > threshold)
        index = int(np.argmax(decrease))
        if decrease[index] <= tol * total:
            break
        selected.append(index)
        gains.append(decrease[index] / total)
        unit = residual_basis[:, index] / np.sqrt(norms[index])
        residual_basis -= np.outer(unit, unit @ residual_basis)
        residual_basis[:, index] = 0.0
    return np.asarray(selected, dtype=int), np.asarray(gains)


class _BaseOlsRbf(BaseRbf):
    def __init__(self, max_centers=25, sigma=1.0, reg_lambda=0.1, tol=1e-4, candidate_pool_size=256, seed=None):
        self.max_centers = max_centers
        self.sigma = sigma
        self.reg_lambda = reg_lambda
        self.tol = tol
        self.candidate_pool_size = candidate_pool_size
        self.seed = seed

    def _make_network(self):
        return CustomRBF(reg_lambda=self.reg_lambda, seed=self.seed)

    def _fit_network(self, network, X, y):
        limit = _positive_integer(self.max_centers, "max_centers")
        sigma = _widths(self.sigma, 1)[0]
        if not isinstance(self.tol, numbers.Real) or not 0 <= self.tol < 1:
            raise ValueError("tol must be in [0, 1)")
        candidates = np.arange(len(X))
        if self.candidate_pool_size is not None:
            size = _positive_integer(self.candidate_pool_size, "candidate_pool_size")
            if size < len(X):
                candidates = np.random.default_rng(self.seed).choice(len(X), size, replace=False)

        features = np.exp(-0.5 * cdist(X, X[candidates], "sqeuclidean") / sigma ** 2)
        selected, gains = _select_centers(features, y, limit, self.tol)
        self.center_indices_ = candidates[selected]
        self.error_reduction_ratios_ = gains
        network.size_hidden = len(selected)
        network.centers = X[self.center_indices_]
        network.sigmas = np.full(len(selected), sigma)
        network.weights = _readout(features[:, selected], y, self.reg_lambda)


class OlsRbfRegressor(_RegressorMixin, _BaseOlsRbf):
    """Select up to max_centers Gaussian units by orthogonal least squares.

    sigma is shared across centers. Stop when the best extra column explains
    at most tol times the original target energy. candidate_pool_size bounds
    the sampled dictionary (None uses all training rows). seed controls that
    sample. reg_lambda applies only to the final readout. Inspect ``center_indices_``
    and ``error_reduction_ratios_`` for the selected rows and marginal gains.
    """


class OlsRbfClassifier(_ClassifierMixin, _BaseOlsRbf):
    """Select centers by explaining one-hot targets across all classes.

    Parameters and fitted attributes match OlsRbfRegressor. Selection is
    supervised, so fit it separately on each training fold.
    """
