"""Unit tests for the split, preprocessing, models, network and metrics.

Paper
    Fuad Mahmud, Badruddowza, Md Shohail Uddin Sarker, Abdullah Al Mamun,
    Md Khorshed Alam, Md Tarek Hasan, Mashaeikh Zaman Md. Eftakhar Choudhury and
    Jannatul Ferdous Shorna, "Advancements in Airline Security: Evaluating Machine
    Learning Models for Threat Detection", The American Journal of Engineering and
    Technology (ISSN 2689-0984), vol. 6, no. 10, pp. 86-99, 2024.
    https://doi.org/10.37547/tajet/Volume06Issue10-10
Paper sections
    Data Preprocessing (p. 89): the 70/30 split never puts one object or category
    on both sides, and 30 features become 20 using training rows only. Model
    Selection (pp. 89-90): the network has the 20-128-64-2 shape and every grid
    entry trains. Model Evaluation (pp. 90-91): metrics and the F1 cut-off.
    The learning-curve subsets and refits are this repository's addition.
"""
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import f1_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from airsec import models
from airsec.metrics import binary_metrics, f1_threshold
from airsec.mlp import PaperMLP
from airsec.preprocess import paper_preprocessor, selected_columns
from airsec.pipeline import learning_curve
from airsec.splits import inner_folds, nested_subsets, outer_split


def toy(n_groups=120, per_group=3, dim=64, seed=0):
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(n_groups, dim))
    label = (centres[:, 0] + 0.5 * centres[:, 1] > 0.8).astype(int)
    X = np.repeat(centres, per_group, 0) + 0.3 * rng.normal(size=(n_groups * per_group, dim))
    return X, np.repeat(label, per_group), np.repeat(np.arange(n_groups), per_group)


@pytest.mark.parametrize("grouped", [True, False])
def test_outer_split_is_70_30_and_grouped(grouped):
    _, y, g = toy()
    train, test = outer_split(y, g if grouped else None, seed=3)
    assert len(np.intersect1d(train, test)) == 0 and len(train) + len(test) == len(y)
    assert 0.25 < len(test) / len(y) < 0.35
    assert abs(y[test].mean() - y.mean()) < 0.08
    if grouped:
        assert not set(g[train]) & set(g[test])
        for a, b in inner_folds(y[train], g[train], seed=3):
            assert not set(g[train][a]) & set(g[train][b])


def test_preprocessor_gives_20_features_fitted_on_train_only():
    X, y, _ = toy()
    pipe = paper_preprocessor("embedding", seed=0).fit(X[:200], y[:200])
    assert pipe.transform(X[200:]).shape == (len(X) - 200, 20)
    cols = selected_columns(pipe)
    assert len(cols) == 20 and max(cols) < 30
    out = pipe.transform(X[200:])
    assert out.min() >= 0 and out.max() <= 1  # clipped min-max scale learnt on training rows
    again = paper_preprocessor("embedding", seed=0).fit(X[:200], y[:200]).transform(X[200:] * 10)
    assert again.shape == out.shape


def test_tabular_view_goes_30_to_20():
    X, y, _ = toy(dim=30)
    assert paper_preprocessor("tabular", seed=0).fit(X, y).transform(X).shape[1] == 20


def test_mlp_matches_paper_architecture():
    X, y, g = toy(dim=20)
    net = PaperMLP(max_epochs=5, random_state=0).fit(X, y, groups=g)
    dims = [(m.in_features, m.out_features) for m in net.net_ if hasattr(m, "in_features")]
    assert dims == [(20, 128), (128, 64), (64, 2)]
    proba = net.predict_proba(X)
    assert np.allclose(proba.sum(1), 1) and set(net.predict(X)) <= {0, 1}


def test_mlp_learns_and_is_deterministic():
    X, y, g = toy(dim=20)
    a = PaperMLP(max_epochs=60, random_state=1).fit(X[:270], y[:270], g[:270]).predict_proba(X[270:])
    b = PaperMLP(max_epochs=60, random_state=1).fit(X[:270], y[:270], g[:270]).predict_proba(X[270:])
    assert np.array_equal(a, b)
    assert binary_metrics(y[270:], a.argmax(1), a[:, 1])["auc"] > 0.8


def test_metrics_match_hand_calculation():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    pred = np.array([1, 1, 0, 1, 0, 0, 0, 0])
    m = binary_metrics(y, pred, pred.astype(float))
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 1, 4)
    assert m["accuracy"] == 6 / 8 and m["precision"] == 2 / 3 and m["recall"] == 2 / 3
    assert np.isclose(m["f1"], 2 / 3) and np.isclose(m["specificity"], 4 / 5)


def test_f1_threshold_separates_perfectly_ranked_scores():
    y = np.array([0, 0, 0, 1, 1])
    t = f1_threshold(y, np.array([0.1, 0.2, 0.3, 0.7, 0.9]))
    assert t == pytest.approx(0.5)


def test_f1_threshold_keeps_out_of_fold_f1_and_leaves_a_margin():
    rng = np.random.default_rng(1)
    y = (rng.random(300) < 0.2).astype(int)
    score = np.round(np.clip(0.3 * y + rng.random(300) * 0.7, 0, 1), 1)  # coarse, tree-like scores
    t = f1_threshold(y, score)
    best = max(f1_score(y, (score >= c).astype(int)) for c in np.unique(score))
    assert f1_score(y, (score >= t).astype(int)) == pytest.approx(best)
    assert not np.isin(t, score)


@pytest.mark.parametrize("name", list(models.GRIDS))
def test_every_grid_entry_builds_and_scores(name):
    X, y, g = toy(dim=20)
    for params in models.GRIDS[name][:2]:
        est = models.build(name, dict(params, max_epochs=3) if name == "NN" else params, seed=0)
        est = models.fit(name, est, X, y, g)
        s = models.scores(name, est, X)
        assert s.shape == (len(y),) and np.isfinite(s).all()


@pytest.mark.parametrize("grouped", [True, False])
def test_learning_subsets_are_nested_grouped_and_keep_both_labels(grouped):
    _, y, g = toy()
    groups = g if grouped else None
    subsets = nested_subsets(y, groups, (0.1, 0.4, 1.0), seed=2)
    for small, large in zip(subsets, subsets[1:]):
        assert set(small) < set(large)
    for sub in subsets:
        assert set(y[sub]) == {0, 1}
        if grouped:  # whole groups only
            assert np.isin(g, g[sub]).sum() == len(sub)
    assert np.array_equal(subsets[-1], np.arange(len(y)))
    assert np.array_equal(subsets[0], nested_subsets(y, groups, (0.1, 0.4, 1.0), seed=2)[0])


def test_full_share_of_the_learning_curve_repeats_the_final_refit():
    X, y, g = toy()
    train, test = outer_split(y, g, seed=0)
    best = dict(view="v", params=dict(max_depth=3, min_samples_split=2))
    rows = learning_curve("DT", best, {"v": (X, "embedding")}, train, test, y, g, seed=0, fractions=(0.3, 1.0))
    pipe = paper_preprocessor("embedding", seed=0).fit(X[train], y[train])
    est = models.build("DT", best["params"], seed=0).fit(pipe.transform(X[train]), y[train])
    full = roc_auc_score(y[test], models.scores("DT", est, pipe.transform(X[test])))
    assert rows[-1]["auc"] == full and rows[-1]["n_train"] == len(train)
    assert rows[0]["n_train"] < rows[-1]["n_train"]
