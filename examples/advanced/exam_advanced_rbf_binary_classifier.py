"""Train on breast cancer data and score the held-out set."""

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from evorbf import AdvancedRbfClassifier, DataTransformer


def main():
    X, y = load_breast_cancer(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    scaler = DataTransformer("minmax")
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    model = AdvancedRbfClassifier(
        center_finder="meanshift", finder_params={"bandwidth": 0.8},
        rbf_kernel="inverse_multiquadric", kernel_params={"sigma": 1.5},
        reg_lambda=0.1, has_bias=True, seed=42)
    model.fit(X_train, y_train)
    print("Centers", model.n_centers_)
    print("First predictions", model.predict(X_test[:3]))
    print("Probability columns", model.classes_, model.predict_proba(X_test[:3]))
    print("Test metrics", model.scores(X_test, y_test, ["AS", "BAS", "F1S", "CEL", "AUC"]))


if __name__ == "__main__":
    main()
