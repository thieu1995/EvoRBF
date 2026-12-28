Installation and quick start
============================

EvoRBF requires Python 3.8 or later. To install the
`published package <https://pypi.org/project/evorbf/>`_, run

.. code-block:: console

   $ python -m pip install evorbf

For the new 2.2 estimators during development, use a checkout of the development branch.

.. code-block:: console

   $ git clone -b dev/2.2.0 https://github.com/thieu1995/EvoRBF.git
   $ cd EvoRBF
   $ python -m pip install -e ".[dev]"
   $ python -c "import evorbf; print(evorbf.__version__)"

The runtime dependencies include NumPy, SciPy, scikit-learn, pandas,
MEALPY 3.1.0 or later and PerMetrics 2.2.0 or later.

Classify with a pipeline
------------------------

Split off test data before selecting a model. The pipeline learns its
scaling parameters separately in each cross-validation fold. Passing a
seed also fixes the choice of centers.

>>> from sklearn.datasets import load_iris
>>> from sklearn.model_selection import GridSearchCV, train_test_split
>>> from sklearn.pipeline import Pipeline
>>> from evorbf import DataTransformer, RbfClassifier
>>> X, y = load_iris(return_X_y=True)
>>> X_train, X_test, y_train, y_test = train_test_split(
...     X, y, test_size=0.2, stratify=y, random_state=42)
>>> pipeline = Pipeline([("scale", DataTransformer()), ("rbf", RbfClassifier(seed=42))])
>>> search = GridSearchCV(pipeline, {"rbf__size_hidden": [8, 16],
...                                  "rbf__sigmas": [0.5, 1.5]}, scoring="balanced_accuracy", cv=3)
>>> _ = search.fit(X_train, y_train)
>>> search.predict_proba(X_test).shape
(30, 3)
>>> 0 <= search.score(X_test, y_test) <= 1
True

Regression
----------

Use a vector for a single output or a matrix for multiple targets.
``score`` reports the coefficient of determination. It can be negative
on unseen data.

>>> from evorbf import RbfRegressor
>>> model = RbfRegressor(size_hidden=12, sigmas=1.5, seed=42)
>>> _ = model.fit(X_train[:, :2], X_train[:, 2:])
>>> model.predict(X_test[:, :2]).shape
(30, 2)

For one input feature, provide a two-dimensional array such as
``X.reshape(-1, 1)``. The convenience method ``Data.scale`` also accepts
a vector and returns both the transformed array and its fitted transformer.
