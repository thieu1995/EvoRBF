"""Train on diabetes data and score the held-out set."""

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from evorbf import DataTransformer, FloatVar, IntegerVar, NiaRbfTuner, RbfRegressor, StringVar


def main():
    X, y = load_diabetes(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Fit preprocessing independently inside each fold.
    estimator = Pipeline([("scale", DataTransformer()), ("rbf", RbfRegressor())])
    bounds = [
        IntegerVar(lb=5, ub=21, name="rbf__size_hidden"),
        StringVar(valid_sets=("kmeans", "random"), name="rbf__center_finder"),
        FloatVar(lb=0.1, ub=5.0, name="rbf__sigmas"),
        FloatVar(lb=0.0, ub=1.0, name="rbf__reg_lambda"),
    ]
    model = NiaRbfTuner(
        problem_type="regression", estimator=estimator, bounds=bounds, cv=3, scoring="MSE",
        optim="OriginalWOA", optim_params={"epoch": 3, "pop_size": 6}, seed=42)
    model.fit(X_train, y_train)
    print("Selected parameters", model.best_params_)
    print("Mean validation score", model.best_score_)
    print("Test metrics", model.evaluate(y_test, model.predict(X_test), ["MAE", "RMSE", "R2", "WAPE"]))


if __name__ == "__main__":
    main()
