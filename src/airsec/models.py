"""The four classifiers and the hyperparameters searched for each (paper pp. 89-90).

Paper
    Fuad Mahmud, Badruddowza, Md Shohail Uddin Sarker, Abdullah Al Mamun,
    Md Khorshed Alam, Md Tarek Hasan, Mashaeikh Zaman Md. Eftakhar Choudhury and
    Jannatul Ferdous Shorna, "Advancements in Airline Security: Evaluating Machine
    Learning Models for Threat Detection", The American Journal of Engineering and
    Technology (ISSN 2689-0984), vol. 6, no. 10, pp. 86-99, 2024.
    https://doi.org/10.37547/tajet/Volume06Issue10-10
Paper sections
    Model Selection (pp. 89-90): Decision Tree (Gini impurity), Random Forest,
    SVM with RBF kernel and the neural network, with the hyperparameters the paper
    tunes for each. Result, model descriptions (pp. 91-93).
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .mlp import PaperMLP

GRIDS = {
    # max depth, minimum samples to split; Gini impurity
    "DT": [dict(max_depth=d, min_samples_split=s) for d in (3, 5, 8, 12, None) for s in (2, 10, 30)],
    # number of trees, max depth, minimum samples per leaf, features per split
    "RF": [dict(n_estimators=n, max_depth=d, min_samples_leaf=leaf, max_features=m)
           for n in (200, 500) for d in (None, 12) for leaf in (1, 3) for m in ("sqrt", 0.5)],
    # RBF kernel; C and gamma
    "SVM": [dict(C=c, gamma=g) for c in (0.3, 1, 3, 10, 30) for g in ("scale", 0.1, 0.3, 1.0)],
    # hidden layers and neurons, learning rate, batch size; epochs set by early stopping
    "NN": [dict(hidden=h, lr=lr, batch_size=b)
           for h in ((128, 64), (256, 128), (64, 32)) for lr in (1e-3, 3e-4) for b in (32, 64)],
}
PAPER_ARCHITECTURE = (128, 64)


def build(name: str, params: dict, seed: int):
    if name == "DT":
        return DecisionTreeClassifier(criterion="gini", class_weight="balanced", random_state=seed, **params)
    if name == "RF":
        return RandomForestClassifier(class_weight="balanced_subsample", n_jobs=1, random_state=seed, **params)
    if name == "SVM":
        return SVC(kernel="rbf", class_weight="balanced", cache_size=500, random_state=seed, **params)
    if name == "NN":
        return PaperMLP(random_state=seed, **params)
    raise ValueError(name)


def fit(name: str, estimator, X, y, groups=None):
    if name == "NN":
        return estimator.fit(X, y, groups=groups)
    return estimator.fit(X, y)


def scores(name: str, estimator, X) -> np.ndarray:
    """Ranking score for ROC: signed margin for SVM, threat probability otherwise."""
    if name == "SVM":
        return estimator.decision_function(X)
    return estimator.predict_proba(X)[:, 1]


def default_predictions(name: str, s: np.ndarray) -> np.ndarray:
    """Each model's own decision rule (margin >= 0, probability >= 0.5)."""
    return (s >= (0.0 if name == "SVM" else 0.5)).astype(int)
