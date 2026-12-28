"""Choose an RBF architecture on training folds and evaluate once on the test set."""

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from evorbf import DataTransformer, DeepRbfClassifier, FloatVar, NiaRbfTuner, SequenceVar


def main():
    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=42)
    model = Pipeline([("scale", DataTransformer()), ("rbf", DeepRbfClassifier())])
    bounds = [
        SequenceVar([(8,), (16, 8), (24, 12, 6)], name="rbf__hidden_layer_sizes"),
        FloatVar(lb=0.001, ub=0.5, name="rbf__reg_lambda"),
    ]
    tuner = NiaRbfTuner("classification", estimator=model, bounds=bounds, cv=3, scoring="BAS",
                        optim="OriginalWOA", optim_params={"epoch": 3, "pop_size": 6}, seed=42)
    tuner.fit(X_train, y_train)
    print("Selected architecture and regularization", tuner.best_params_)
    print("CV balanced accuracy", tuner.best_score_)
    print("Test accuracy", tuner.score(X_test, y_test))


if __name__ == "__main__":
    main()
