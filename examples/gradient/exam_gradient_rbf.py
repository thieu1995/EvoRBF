"""Refine centers and widths with a supervised gradient."""

from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from evorbf import DataTransformer, GradientRbfClassifier


def main():
    X, y = make_moons(n_samples=300, noise=0.2, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=42)
    model = make_pipeline(DataTransformer(), GradientRbfClassifier(size_hidden=8, sigmas=1., max_iter=300, seed=42))
    model.fit(X_train, y_train)
    print("Initial and final training objectives", model[-1].loss_train_[[0, -1]])
    print("Optimizer status", model[-1].optimization_message_)
    print("Test accuracy", model.score(X_test, y_test))


if __name__ == "__main__":
    main()
