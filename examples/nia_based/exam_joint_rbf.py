"""Evolve centers, Gaussian widths and L2 regularization together."""

from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

from evorbf import NiaRbfClassifier


def main():
    X, y = make_moons(n_samples=240, noise=0.15, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42, stratify=y)
    model = NiaRbfClassifier(size_hidden=6, regularization=True, center_search_radius=0.15,
                             obj_name="CEL", validation_fraction=0.25, optim="OriginalWOA",
                             optim_params={"epoch": 5, "pop_size": 8}, seed=42, mode="thread", n_workers=2)
    model.fit(X_train, y_train)
    print("Selected validation cross-entropy", model.best_score_)
    print("Learned centers", model.network_.centers)
    print("Test metrics", model.scores(X_test, y_test, ["AS", "BAS", "CEL", "BSL"]))


if __name__ == "__main__":
    main()
