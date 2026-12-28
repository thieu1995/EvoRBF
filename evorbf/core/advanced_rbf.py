"""RBFs with configurable centers, kernels and an optional intercept."""

from copy import deepcopy
from operator import attrgetter

import numpy as np
from sklearn.utils.validation import check_is_fitted

from evorbf.core.base_rbf import BaseRbf, _ClassifierMixin, _RegressorMixin, _readout
from evorbf.helpers import center_finder as cfm, kernel as km
from evorbf.helpers.validation import validate_data


class BaseAdvancedRbf(BaseRbf):
    """Select a built-in or custom center finder and radial basis kernel."""

    def __init__(self, center_finder="random", finder_params=None, rbf_kernel="gaussian",
                 kernel_params=None, reg_lambda=0.1, has_bias=False, seed=42):
        self.center_finder = center_finder
        self.finder_params = finder_params
        self.rbf_kernel = rbf_kernel
        self.kernel_params = kernel_params
        self.reg_lambda = reg_lambda
        self.has_bias = has_bias
        self.seed = seed

    def _make_network(self):
        return AdvancedRbfNet(**self.get_params(deep=False))


class AdvancedRbfNet(_RegressorMixin, BaseAdvancedRbf):
    """Fit the advanced network directly on numeric targets or one-hot matrices.

    The fitted finder and kernel are stored as ``center_finder_`` and ``rbf_kernel_``.
    Built-in finders inherit seed unless finder_params supplies its own seed.
    """

    # Keep the 2.1 public names as aliases of fitted attributes.
    weights = property(attrgetter("weights_"))
    centers = property(attrgetter("centers_"))
    bias = property(attrgetter("bias_"))

    SUPPORT_KERNELS = {
        "gaussian": "GaussianKernel", "multiquadric": "MultiquadricKernel",
        "inverse_multiquadric": "InverseMultiquadricKernel", "linear": "LinearKernel",
    }
    SUPPORT_CENTER_FINDERS = {
        "random": "RandomFinder", "kmeans": "KMeansFinder",
        "meanshift": "MeanShiftFinder", "dbscan": "DbscanFinder",
    }

    def _finder(self):
        if isinstance(self.center_finder, cfm.CenterFinder):
            finder = deepcopy(self.center_finder)
            if finder.seed is None:
                finder.seed = self.seed
                finder.generator = np.random.default_rng(self.seed)
            return finder
        if self.center_finder not in self.SUPPORT_CENTER_FINDERS:
            raise ValueError(f"Unsupported center_finder: {self.center_finder}")
        params = dict(self.finder_params or {})
        params.setdefault("seed", self.seed)
        return getattr(cfm, self.SUPPORT_CENTER_FINDERS[self.center_finder])(**params)

    def _kernel(self):
        if isinstance(self.rbf_kernel, km.Kernel):
            kernel = deepcopy(self.rbf_kernel)
            kernel.set_params(**(self.kernel_params or {}))
            return kernel
        if self.rbf_kernel not in self.SUPPORT_KERNELS:
            raise ValueError(f"Unsupported rbf_kernel: {self.rbf_kernel}")
        return getattr(km, self.SUPPORT_KERNELS[self.rbf_kernel])(**(self.kernel_params or {}))

    def transform_X(self, X):
        return np.column_stack([self.rbf_kernel_.compute(X, center) for center in self.centers])

    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=float, multi_output=True, y_numeric=True)
        self.center_finder_ = self._finder()
        self.rbf_kernel_ = self._kernel()
        self.centers_ = self.center_finder_.find_centers(X)
        self.n_centers_ = len(self.centers)
        if not self.n_centers:
            raise ValueError("No centers found. Adjust finder_params or choose another center_finder.")
        features = self.transform_X(X)
        if self.has_bias:
            features = np.column_stack((features, np.ones(len(X))))
        params = _readout(features, y, self.reg_lambda)
        self.weights_ = params[:-1] if self.has_bias else params
        self.bias_ = params[-1] if self.has_bias else None
        self.training_shape_ = X.shape
        self.loss_train_ = None
        return self

    def predict(self, X):
        check_is_fitted(self, "weights_")
        features = self.transform_X(validate_data(self, X, reset=False, dtype=float))
        result = features @ self.weights
        return result + self.bias if self.has_bias else result


class AdvancedRbfRegressor(_RegressorMixin, BaseAdvancedRbf):
    """Regress with a custom finder and kernel. Set has_bias=True to add an intercept."""


class AdvancedRbfClassifier(_ClassifierMixin, BaseAdvancedRbf):
    """Classify with a custom finder and kernel and an optional intercept."""
