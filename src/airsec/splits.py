"""70/30 train-test split and 5-fold cross-validation on the training part.

Paper
    Fuad Mahmud, Badruddowza, Md Shohail Uddin Sarker, Abdullah Al Mamun,
    Md Khorshed Alam, Md Tarek Hasan, Mashaeikh Zaman Md. Eftakhar Choudhury and
    Jannatul Ferdous Shorna, "Advancements in Airline Security: Evaluating Machine
    Learning Models for Threat Detection", The American Journal of Engineering and
    Technology (ISSN 2689-0984), vol. 6, no. 10, pp. 86-99, 2024.
    https://doi.org/10.37547/tajet/Volume06Issue10-10
Paper sections
    Data Preprocessing (p. 89): 70 % training set and 30 % test set. Model
    Training (p. 90): 5-fold cross-validation on the training set. Keeping each
    object or category on one side of the split is this repository's addition.
"""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split

from .config import INNER_FOLDS, OUTER_FOLDS, TEST_FOLDS


def outer_split(y, groups, seed):
    """Stratified 70/30 split. With groups, no group appears on both sides."""
    idx = np.arange(len(y))
    if groups is None:
        train, test = train_test_split(idx, test_size=TEST_FOLDS / OUTER_FOLDS, stratify=y, random_state=seed)
        return np.sort(train), np.sort(test)
    folds = StratifiedGroupKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=seed)
    test = np.sort(np.concatenate([b for _, b in list(folds.split(idx, y, groups))[:TEST_FOLDS]]))
    return np.setdiff1d(idx, test), test


def inner_folds(y, groups, seed, k=INNER_FOLDS):
    zeros = np.zeros(len(y))
    if groups is None:
        return list(StratifiedKFold(k, shuffle=True, random_state=seed).split(zeros, y))
    return list(StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(zeros, y, groups))


def nested_subsets(y, groups, fractions, seed):
    """Training-row subsets holding a share of the groups of each label (of the rows when groups is None).

    The groups of each label are shuffled once, so every subset contains the smaller ones and both
    labels; rows keep their original order, so the full share is exactly the full training set.
    """
    units = np.arange(len(y)) if groups is None else np.asarray(groups)
    uniq, first = np.unique(units, return_index=True)
    label = np.asarray(y)[first]
    rng = np.random.default_rng([seed, 2024])
    orders = {c: rng.permutation(uniq[label == c]) for c in (0, 1)}
    subsets = []
    for fraction in fractions:
        keep = np.concatenate([o[:max(1, int(np.ceil(fraction * len(o))))] for o in orders.values()])
        subsets.append(np.flatnonzero(np.isin(units, keep)))
    return subsets
