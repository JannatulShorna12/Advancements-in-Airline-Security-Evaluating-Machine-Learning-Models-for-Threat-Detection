"""One complete run of the paper protocol for a given split rule and seed.

1. 70/30 stratified split (grouped by object or class where requested).
2. Paper preprocessing (30 features -> chi-square -> RFE -> 20), fitted on
   training rows only, separately inside every cross-validation fold.
3. Grid search with 5-fold cross-validation on the training rows. The
   candidate with the highest mean fold ROC AUC wins. Feature views are
   searched like any other hyperparameter.
4. Decision threshold: the F1-optimal cut-off on pooled out-of-fold scores,
   placed halfway to the next lower score (metrics.f1_threshold).
5. Refit the winner on all training rows and score the untouched test rows.
6. Learning curve: refit the winner's setting on nested shares of the training
   groups and score the same test rows (the full share repeats step 5).

Paper
    Fuad Mahmud, Badruddowza, Md Shohail Uddin Sarker, Abdullah Al Mamun,
    Md Khorshed Alam, Md Tarek Hasan, Mashaeikh Zaman Md. Eftakhar Choudhury and
    Jannatul Ferdous Shorna, "Advancements in Airline Security: Evaluating Machine
    Learning Models for Threat Detection", The American Journal of Engineering and
    Technology (ISSN 2689-0984), vol. 6, no. 10, pp. 86-99, 2024.
    https://doi.org/10.37547/tajet/Volume06Issue10-10
Paper sections
    Data Preprocessing (p. 89), Model Training (p. 90), Model Evaluation
    (pp. 90-91) and Hyperparameter Optimization (p. 91): one 70/30 split, grid
    search with 5-fold cross-validation on the training set, scoring on the test
    set.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from . import models
from .config import LEARNING_FRACTIONS
from .metrics import binary_metrics, f1_threshold
from .preprocess import paper_preprocessor, selected_columns
from .splits import inner_folds, nested_subsets, outer_split


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, tuple):
        return list(value)
    raise TypeError(type(value))


def learning_curve(name, best, views, train, test, y, groups, seed, fractions=LEARNING_FRACTIONS):
    """Test ROC and PR AUC of one chosen setting, refit on nested shares of the training groups."""
    X, kind = views[best["view"]]
    X_train, X_test, y_train = X[train], X[test], y[train]
    g_train = None if groups is None else groups[train]
    rows = []
    for fraction, sub in zip(fractions, nested_subsets(y_train, g_train, fractions, seed)):
        pipe = paper_preprocessor(kind, seed).fit(X_train[sub], y_train[sub])
        est = models.fit(name, models.build(name, best["params"], seed), pipe.transform(X_train[sub]),
                         y_train[sub], None if g_train is None else g_train[sub])
        s = models.scores(name, est, pipe.transform(X_test))
        rows.append(dict(fraction=fraction, n_train=len(sub), positives_train=int(y_train[sub].sum()),
                         groups_train=len(sub) if g_train is None else len(set(g_train[sub])),
                         auc=roc_auc_score(y[test], s), pr_auc=average_precision_score(y[test], s)))
    return rows


def run_job(protocol, seed, views, y, objects, classes, basenames, deep_views, grids, out_dir: Path):
    started = time.time()
    groups = {"object": objects, "class": classes, "view": None}[protocol]
    train, test = outer_split(y, groups, seed)
    y_train, y_test = y[train], y[test]
    g_train = None if groups is None else groups[train]
    folds = inner_folds(y_train, g_train, seed)
    if groups is not None:
        assert not set(groups[train]) & set(groups[test]), "group leakage across the outer split"

    prepared, features = {}, {}
    for view, (X, kind) in views.items():
        X_train, X_test = X[train], X[test]
        for f, (a, b) in enumerate(folds):
            pipe = paper_preprocessor(kind, seed).fit(X_train[a], y_train[a])
            prepared[view, f] = (pipe.transform(X_train[a]), pipe.transform(X_train[b]))
        pipe = paper_preprocessor(kind, seed).fit(X_train, y_train)
        prepared[view, "final"] = (pipe.transform(X_train), pipe.transform(X_test))
        features[view] = selected_columns(pipe)

    candidates = []
    for name, grid in grids.items():
        for view in views:
            for c, params in enumerate(grid):
                oof, aucs = np.zeros(len(train)), []
                for f, (a, b) in enumerate(folds):
                    Xa, Xb = prepared[view, f]
                    est = models.fit(name, models.build(name, params, seed), Xa, y_train[a],
                                     None if g_train is None else g_train[a])
                    s = models.scores(name, est, Xb)
                    oof[b] = s
                    aucs.append(roc_auc_score(y_train[b], s))
                candidates.append(dict(model=name, view=view, candidate=c, params=params,
                                       cv_auc=float(np.mean(aucs)), cv_auc_sd=float(np.std(aucs)), oof=oof))
        print(f"[{protocol} seed {seed}] searched {name} ({time.time() - started:.0f}s)", flush=True)

    view_order = {v: i for i, v in enumerate(views)}
    pools = {"selected": [v for v in deep_views if v in views], **{v: [v] for v in views}}
    keys = list(grids) + (["NN-128-64"] if "NN" in grids else [])
    refits, results, curves, curve_rows = {}, [], {}, []
    predictions = pd.DataFrame(dict(row=test, basename=basenames[test], y=y_test))
    for key in keys:
        name = "NN" if key.startswith("NN") else key
        for pool, pool_views in pools.items():
            pool_candidates = [c for c in candidates if c["model"] == name and c["view"] in pool_views
                               and (key != "NN-128-64" or tuple(c["params"]["hidden"]) == models.PAPER_ARCHITECTURE)]
            if not pool_candidates:
                continue
            best = min(pool_candidates, key=lambda c: (-c["cv_auc"], view_order[c["view"]], c["candidate"]))
            threshold = f1_threshold(y_train, best["oof"])
            cache_key = (name, best["view"], best["candidate"])
            if cache_key not in refits:
                X_train, X_test = prepared[best["view"], "final"]
                t0 = time.time()
                est = models.fit(name, models.build(name, best["params"], seed), X_train, y_train, g_train)
                fit_seconds = time.time() - t0
                t0 = time.time()
                s = models.scores(name, est, X_test)
                refits[cache_key] = (s, fit_seconds, time.time() - t0, getattr(est, "best_epoch_", None))
            s, fit_seconds, predict_seconds, best_epoch = refits[cache_key]
            tuned = (s >= threshold).astype(int)
            default = models.default_predictions(name, s)
            results.append(dict(model=key, pool=pool, view=best["view"], candidate=best["candidate"],
                                params=best["params"], cv_auc=best["cv_auc"], cv_auc_sd=best["cv_auc_sd"],
                                threshold=threshold, fit_seconds=fit_seconds, predict_seconds=predict_seconds,
                                best_epoch=best_epoch, tuned=binary_metrics(y_test, tuned, s),
                                default=binary_metrics(y_test, default, s)))
            predictions[f"{key}|{pool}|score"] = s
            predictions[f"{key}|{pool}|pred"] = tuned
            if pool == "selected":
                if cache_key not in curves:
                    curves[cache_key] = learning_curve(name, best, views, train, test, y, groups, seed)
                curve_rows += [dict(model=key, view=best["view"], **row) for row in curves[cache_key]]

    zeros = np.zeros(len(test))
    record = dict(
        protocol=protocol, seed=seed, code_version=os.environ.get("AIRSEC_CODE_VERSION", "local"),
        n_train=len(train), n_test=len(test), positives_train=int(y_train.sum()), positives_test=int(y_test.sum()),
        test_groups=None if groups is None else int(len(set(groups[test]))),
        baseline_all_negative=binary_metrics(y_test, zeros.astype(int), zeros),
        results=results, selected_features=features,
        candidates=[{k: v for k, v in c.items() if k != "oof"} for c in candidates],
        seconds=round(time.time() - started, 1),
    )
    (out_dir / "runs").mkdir(parents=True, exist_ok=True)
    (out_dir / "predictions").mkdir(parents=True, exist_ok=True)
    (out_dir / "learning_curves").mkdir(parents=True, exist_ok=True)
    tag = f"{protocol}_seed{seed}"
    (out_dir / "runs" / f"{tag}.json").write_text(json.dumps(record, indent=1, default=_json_default))
    predictions.to_csv(out_dir / "predictions" / f"{tag}.csv.gz", index=False,
                       compression={"method": "gzip", "mtime": 0})
    pd.DataFrame(curve_rows).to_csv(out_dir / "learning_curves" / f"{tag}.csv", index=False)
    print(f"[{protocol} seed {seed}] done in {record['seconds']}s", flush=True)
    return tag
