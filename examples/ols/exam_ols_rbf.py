"""Select centers on each training fold, then evaluate on untouched data."""

from sklearn.datasets import load_diabetes
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import make_pipeline

from evorbf import DataTransformer, OlsRbfRegressor


def main():
    X, y = load_diabetes(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
    model = make_pipeline(DataTransformer(), OlsRbfRegressor(max_centers=40, seed=42))
    search = GridSearchCV(model, {"olsrbfregressor__sigma": [2.0, 4.0],
                                  "olsrbfregressor__tol": [0.001, 0.005]}, cv=3)
    search.fit(X_train, y_train)
    print("Selected centers", search.best_estimator_[-1].n_centers_)
    print("Test R²", search.score(X_test, y_test))


if __name__ == "__main__":
    main()
