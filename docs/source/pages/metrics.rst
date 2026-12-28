Metrics and objectives
======================

Use ``score`` for scikit-learn defaults, ``scores`` to choose metrics by
name and ``evaluate`` when predictions are already available. For probability
losses, provide the full ``predict_proba`` matrix in class order.
Multiclass label metrics use weighted averaging unless overridden.

>>> from sklearn.datasets import load_iris
>>> from sklearn.model_selection import cross_validate
>>> from evorbf import RbfClassifier
>>> from evorbf.helpers.metrics import get_metric_sklearn
>>> X, y = load_iris(return_X_y=True)
>>> model = RbfClassifier(seed=42)
>>> scorers = get_metric_sklearn("classification", ["BAS", "CEL", "APS"])
>>> results = cross_validate(model, X, y, scoring=scorers, cv=3, error_score="raise")
>>> bool((results["test_CEL"] <= 0).all())
True
>>> _ = model.fit(X, y)
>>> options = {"F1S": {"average": "macro"}, "TKAS": {"k": 2}, "ECE": {"n_bins": 5}}
>>> sorted(model.scores(X, y, options))
['ECE', 'F1S', 'TKAS']

``get_metric_sklearn`` negates losses so that grid search can maximize
all scores. ``NiaRbfTuner.best_score_`` is the mean validation metric in
its original units. The tuner and network optimizers average regression
outputs to produce one objective. Regression metrics such as ``AR2``,
``ACOD`` and ``RSE`` depend on training shape. Use enough rows for the
degrees of freedom and respect each metric's domain.

PerMetrics 2.2.0 provides 55 regression and 28 classification objective
names including aliases. These dictionaries list the objectives and
directions available with the installed version.

>>> from evorbf import NiaRbfRegressor, NiaRbfClassifier
>>> NiaRbfRegressor.SUPPORTED_REG_OBJECTIVES["WAPE"]
'min'
>>> NiaRbfClassifier.SUPPORTED_CLS_OBJECTIVES["BAS"]
'max'

See the `PerMetrics project <https://github.com/thieu1995/permetrics>`_
for parameter descriptions and formulas.
