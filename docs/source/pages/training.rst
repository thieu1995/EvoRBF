Training and model selection
============================

Choose a model
--------------

Each family provides a ``Regressor`` and a ``Classifier``. The first five
families below have one hidden layer. ``DeepRbf`` can compose several.

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Family
     - What is learned
     - Parameters worth tuning
   * - Rbf
     - K-means centers or sampled rows and a linear readout
     - size_hidden, sigmas, reg_lambda
   * - AdvancedRbf
     - A configurable kernel, center finder and optional bias
     - finder_params, kernel_params, has_bias
   * - NiaRbf
     - MEALPY searches per-center widths, optionally L2 and center offsets
     - size_hidden, obj_name, lb, ub, center_search_radius
   * - OlsRbf
     - Supervised forward selection of centers from a dictionary
     - sigma, max_centers, candidate_pool_size, tol
   * - GradientRbf
     - L-BFGS-B updates centers and log widths using analytic gradients
     - size_hidden, initial sigmas, reg_lambda, max_iter
   * - DeepRbf
     - Centers and widths fitted layer by layer, followed by a linear readout
     - hidden_layer_sizes, sigmas, include_all_layers

Gaussian units compute :math:`\\exp(-\\lVert x-c_j\\rVert^2/(2\\sigma_j^2))`.
The readout minimizes :math:`\\lVert HW-Y\\rVert_F^2+\\lambda\\lVert W\\rVert_F^2`
where :math:`H` is the feature matrix. A zero penalty gives least squares.
Classification uses one-hot targets and returns the original labels.

**Advanced kernels.** Choose ``gaussian``, ``multiquadric``,
``inverse_multiquadric`` or ``linear``. Use ``random`` or ``kmeans`` with
``finder_params={"n_centers": 12}``. MeanShift and DBSCAN infer the count.
DBSCAN takes the mean of each non-noise cluster and raises an error when
all samples are noise. Custom CenterFinder and Kernel instances are copied for each fit.

Depth and architecture search
-----------------------------

A layer learns its centers in the previous layer's activation space.
With ``sigmas="auto"``, each layer uses the median non-zero training
distance to its centers. Set ``include_all_layers=False`` to send just
the final layer to the readout. The hidden layers are trained without
labels. The supervised step fits the readout. Use ``RbfTransformer``
to pair the same representation with another scikit-learn model.

This example optimizes both depth and the L2 penalty. A ``SequenceVar``
represents complete architectures, so every candidate is valid.

.. literalinclude:: ../../../examples/deep/exam_deep_rbf.py
   :language: python

Learning structure from targets
-------------------------------

Orthogonal least squares selects the next column with the greatest extra
explained target energy after projecting away selected columns. Selection
stops when the next gain is at most ``tol`` times the original target energy,
when the dictionary is exhausted, or at ``max_centers``. The final readout
uses the original Gaussian columns. Inspect ``center_indices_`` and
``error_reduction_ratios_``. Limit ``candidate_pool_size`` on large datasets
to bound the number of columns kept in memory.

.. literalinclude:: ../../../examples/ols/exam_ols_rbf.py
   :language: python

Gradient training
-----------------

Variable projection solves for the best linear weights at each optimizer
step. The gradient updates only centers and log widths. Centers stay inside
the training feature ranges and log widths stay within five units of their
initial values. Inspect ``converged_``, ``n_iter_`` and ``optimization_message_``.
The history starts with the initial objective. The fit can reach ``max_iter``
before convergence.

.. literalinclude:: ../../../examples/gradient/exam_gradient_rbf.py
   :language: python

MEALPY training
---------------

``NiaRbfClassifier`` and ``NiaRbfRegressor`` evaluate candidates on a fixed
validation split. For :math:`m` centers and :math:`d` features, the first
:math:`m` coordinates are widths. Setting ``regularization=True`` adds one
L2 coefficient. Supply ``lb`` and ``ub`` as scalars or one bound per coordinate
in this block. Widths must be positive. The penalty may be zero.

A positive ``center_search_radius`` appends :math:`m d` offsets in row-major
order. A radius of 0.15 allows each coordinate to move by up to 15% of
its training feature range, clipped to that range. The default 0 keeps
centers fixed and reuses precomputed distances. Each candidate gets a
separate least-squares solution. After selection the model keeps the
winning centers and widths and refits the readout on all supplied rows.

.. literalinclude:: ../../../examples/nia_based/exam_joint_rbf.py
   :language: python

Splits, seeds and workers
-------------------------

* Set aside test data once, before fitting or tuning. For three explicit
  partitions, ``Data.split_train_validation_test(validation_size=0.2,
  test_size=0.2, stratify=True, random_state=42)`` produces a 60/20/20
  classification split. Disable stratification for regression.
* The NIA models reserve 20% of the supplied rows by default. Pass
  ``transformer=DataTransformer()`` to learn scaling only from the internal
  training rows. An outer pipeline fits its scaler before this split.
  Use ``validation_fraction=None`` for the older training-set objective.
  Make sure every class can be represented in both partitions and each
  training subset has at least as many rows as the requested center count.
* ``NiaRbfTuner`` accepts scikit-learn estimators and pipelines. The default
  integer CV uses shuffled stratified folds for classification and shuffled
  K-fold splits for regression. All candidates use the same splits. For
  ordered observations pass ``TimeSeriesSplit``, or supply precomputed splits
  for groups. Training and validation indices must be disjoint. With the
  default estimator and no size search, the center count is capped at the
  smallest training fold. The winner is refitted on all supplied data.
* Use an integer seed, including zero, for each split, model and optimizer.
  A tuner fills unset seeds on cloned pipeline steps. Explicit step seeds
  and ``finder_params["seed"]`` take precedence. An integer seed controls
  repeated runs with the same dependencies, optimizer, mode and data.
  Versions, BLAS implementations and time-based termination may change results.
* ``single`` performs sequential updates. ``swarm`` evaluates a generation
  sequentially before the population update. ``thread`` and ``process``
  evaluate candidates concurrently for compatible optimizers. The update
  rules can differ between modes. Inspect ``optimizer_.mode`` for the actual
  mode. Choose ``n_workers`` within MEALPY's CPU limits. Use a main guard
  for processes and avoid nesting parallel CV with parallel optimization.

Changes from 2.1
----------------

Use ``scores(X, y, ["R2S"])`` to reproduce squared Pearson correlation.
Regressors now use scikit-learn R² for ``score``. Classifier probabilities
are softmax-normalized in ``classes_`` order and are uncalibrated.
For raw outputs use ``network_.predict`` on the transformed features.
Retrain models saved by earlier versions before comparing predictions.
Only load trusted pickle files.
