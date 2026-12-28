"""Layer-wise RBF feature learning with a supervised linear readout."""

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from evorbf.core.base_rbf import (BaseRbf, CustomRBF, _ClassifierMixin, _RegressorMixin,
                                  _positive_integer, _readout, _widths)
from evorbf.helpers.validation import validate_data


class RbfTransformer(TransformerMixin, BaseEstimator):
    """Learn a stack of Gaussian RBF feature maps without targets.

    Parameters
    ----------
    hidden_layer_sizes : tuple of int
        Number of centers at each layer, in input-to-output order.
    center_finder : {"kmeans", "random"}
        Learn centers from the preceding layer's training activations.
    sigmas : "auto", float or sequence of float
        One width per layer. Auto uses the median non-zero distance between
        training activations and their centers. A scalar is shared across layers.
    include_all_layers : bool
        Concatenate all hidden activations for the output. Otherwise return
        only the final layer. Each layer always consumes the previous layer.
    seed : int or None
        Master seed for independent layer seeds.
    """

    def __init__(self, hidden_layer_sizes=(16, 8), center_finder="kmeans", sigmas="auto",
                 include_all_layers=True, seed=None):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.center_finder = center_finder
        self.sigmas = sigmas
        self.include_all_layers = include_all_layers
        self.seed = seed

    def fit(self, X, y=None):
        """Learn centers and bandwidths on the training set."""
        X = validate_data(self, X, dtype=float)
        if not isinstance(self.hidden_layer_sizes, (list, tuple, np.ndarray)) or not len(self.hidden_layer_sizes):
            raise ValueError("hidden_layer_sizes must be a non-empty sequence")
        sizes = [_positive_integer(n, "hidden_layer_sizes") for n in self.hidden_layer_sizes]
        auto = isinstance(self.sigmas, str) and self.sigmas == "auto"
        widths = np.empty(len(sizes)) if auto else _widths(self.sigmas, len(sizes))
        generator = np.random.default_rng(self.seed)
        layers = []
        for i, size in enumerate(sizes):
            seed = int(generator.integers(0, 2 ** 32))
            centers = CustomRBF.calculate_centers(X, self.center_finder, size, seed)
            layers.append(centers)
            distances = cdist(X, centers, "sqeuclidean")
            if auto:
                positive = distances[distances > 0]
                widths[i] = np.sqrt(np.median(positive)) if positive.size else 1.0
            X = np.exp(-0.5 * distances / widths[i] ** 2)
        self.centers_ = tuple(layers)
        self.sigmas_ = widths.copy()
        self.n_features_out_ = sum(sizes) if self.include_all_layers else sizes[-1]
        return self

    def transform(self, X):
        """Project inputs through the fitted layers in sequence."""
        check_is_fitted(self, "centers_")
        X = validate_data(self, X, reset=False, dtype=float)
        features = []
        for centers, width in zip(self.centers_, self.sigmas_):
            X = np.exp(-0.5 * cdist(X, centers, "sqeuclidean") / width ** 2)
            if self.include_all_layers:
                features.append(X)
        return np.hstack(features) if self.include_all_layers else X


class _DeepNetwork:
    def __init__(self, transformer, reg_lambda):
        self.transformer = transformer
        self.reg_lambda = reg_lambda

    def fit(self, X, y):
        features = self.transformer.fit_transform(X)
        self.centers = self.transformer.centers_[-1]
        self.weights = _readout(features, y, self.reg_lambda)
        return self

    def predict(self, X):
        return self.transformer.transform(X) @ self.weights


class _BaseDeepRbf(BaseRbf):
    def __init__(self, hidden_layer_sizes=(16, 8), center_finder="kmeans", sigmas="auto",
                 reg_lambda=0.1, include_all_layers=True, seed=None):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.center_finder = center_finder
        self.sigmas = sigmas
        self.reg_lambda = reg_lambda
        self.include_all_layers = include_all_layers
        self.seed = seed

    def _make_network(self):
        transformer = RbfTransformer(self.hidden_layer_sizes, self.center_finder, self.sigmas,
                                     self.include_all_layers, self.seed)
        return _DeepNetwork(transformer, self.reg_lambda)

    @property
    def transformer_(self):
        """Fitted RbfTransformer, including ``centers_`` and ``sigmas_`` per layer."""
        return self.network_.transformer


class DeepRbfRegressor(_RegressorMixin, _BaseDeepRbf):
    """Stack RbfTransformer layers, then fit a multi-output ridge readout.

    Set hidden_layer_sizes to configure depth and width. reg_lambda controls
    the L2 penalty. All other parameters are passed to RbfTransformer.
    """


class DeepRbfClassifier(_ClassifierMixin, _BaseDeepRbf):
    """Fit a ridge readout of stacked RBF features to one-hot encoded labels.

    Set hidden_layer_sizes to configure depth and width. reg_lambda controls
    the L2 penalty. All other parameters are passed to RbfTransformer.
    """
