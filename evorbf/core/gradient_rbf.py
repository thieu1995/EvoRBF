"""Variable projection for RBF centers and log bandwidths."""

import numbers

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist

from evorbf.core.base_rbf import (BaseRbf, CustomRBF, _ClassifierMixin, _RegressorMixin,
                                  _positive_integer, _readout, _widths)


def _unpack(params, n_features):
    layer = params.reshape(-1, n_features + 1)
    return layer[:, :-1], np.exp(layer[:, -1])


def _loss_gradient(params, X, targets, penalty):
    """Eliminate optimal linear weights and differentiate the reduced loss."""
    centers, widths = _unpack(params, X.shape[1])
    scaled = cdist(X, centers, "sqeuclidean") / widths ** 2
    features = np.exp(-0.5 * scaled)
    weights = _readout(features, targets, penalty)
    residual = features @ weights - targets
    loss = 0.5 * (np.sum(residual ** 2) + penalty * np.sum(weights ** 2))
    # At the least-squares solution d(loss)/d(weights) vanishes. Computing
    # these products separately avoids an (n_samples, n_centers, n_features) array.
    upstream = (residual @ weights.T) * features
    dc = (upstream.T @ X - upstream.sum(axis=0)[:, None] * centers) / widths[:, None] ** 2
    dlog = (upstream * scaled).sum(axis=0)
    return loss, np.column_stack((dc, dlog)).ravel()


class _BaseGradientRbf(BaseRbf):
    def __init__(self, size_hidden=10, center_finder="kmeans", sigmas=2.0, reg_lambda=0.1,
                 max_iter=100, tol=1e-6, seed=None):
        super().__init__(size_hidden, center_finder, sigmas, reg_lambda, seed)
        self.max_iter = max_iter
        self.tol = tol

    def _fit_network(self, network, X, y):
        iterations = _positive_integer(self.max_iter, "max_iter")
        if not isinstance(self.tol, numbers.Real) or not np.isfinite(self.tol) or self.tol <= 0:
            raise ValueError("tol must be positive and finite")
        centers = CustomRBF.calculate_centers(X, self.center_finder, self.size_hidden, self.seed)
        widths = _widths(self.sigmas, self.size_hidden)
        start = np.column_stack((centers, np.log(widths))).ravel()
        # Restrict centers to the observed feature box. Bound relative changes
        # in log widths to keep exponentiation stable.
        box = list(zip(X.min(axis=0), X.max(axis=0)))
        bounds = []
        for log_width in np.log(widths):
            bounds.extend(box)
            bounds.append((log_width - 5, log_width + 5))
        args = (X, y.reshape(len(y), -1), network.reg_lambda)
        history = []
        last_loss = None

        def objective(params):
            nonlocal last_loss
            last_loss, gradient = _loss_gradient(params, *args)
            if not history:
                history.append(last_loss)
            return last_loss, gradient

        # L-BFGS-B calls back after accepting a step. Reuse that evaluation.
        result = minimize(objective, start, jac=True, method="L-BFGS-B", bounds=bounds,
                          callback=lambda params: history.append(last_loss),
                          options={"maxiter": iterations, "ftol": self.tol})
        network.centers, network.sigmas = _unpack(result.x, X.shape[1])
        network.weights = _readout(network.transform_X(X), y, network.reg_lambda)
        network.loss_train = np.asarray(history)
        self.n_iter_ = result.nit
        self.converged_ = result.success
        self.optimization_message_ = str(result.message)


class GradientRbfRegressor(_RegressorMixin, _BaseGradientRbf):
    """Refine Gaussian centers and widths with L-BFGS-B and a ridge readout.

    size_hidden, center_finder, sigmas and seed specify initialization. The
    loss is half the sum of squared residuals plus half reg_lambda times the
    squared norm of the readout weights. tol sets the relative objective
    tolerance and max_iter limits iterations. Inspect ``loss_train_``, ``n_iter_``,
    ``converged_`` and ``optimization_message_`` after fitting.
    """


class GradientRbfClassifier(_ClassifierMixin, _BaseGradientRbf):
    """Optimize Gaussian units on one-hot targets using variable projection.

    Uses the same squared-error objective and settings as GradientRbfRegressor.
    Softmax is applied at inference for predict_proba.
    """
