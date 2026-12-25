"""Unit tests for the report statistics.

Paper
    Fuad Mahmud, Badruddowza, Md Shohail Uddin Sarker, Abdullah Al Mamun,
    Md Khorshed Alam, Md Tarek Hasan, Mashaeikh Zaman Md. Eftakhar Choudhury and
    Jannatul Ferdous Shorna, "Advancements in Airline Security: Evaluating Machine
    Learning Models for Threat Detection", The American Journal of Engineering and
    Technology (ISSN 2689-0984), vol. 6, no. 10, pp. 86-99, 2024.
    https://doi.org/10.37547/tajet/Volume06Issue10-10
Paper sections
    Table 1 (p. 94): the threat share implied by the published table and the
    re-weighting to it. Not in the paper: the corrected resampled t-test, the
    Holm adjustment, the cluster bootstrap behind the confidence intervals and
    the learning-curve summary.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from airsec.config import PAPER_TABLE1
from airsec.metrics import binary_metrics
from airsec.report import (at_prevalence, cluster_counts, implied_prevalence, learning_curves, paper_prevalence,
                           weighted_metrics)


def test_reweighting_at_own_prevalence_returns_measured_metrics():
    rng = np.random.default_rng(0)
    y = (rng.random(400) < 0.15).astype(int)
    pred = np.where(rng.random(400) < 0.8, y, 1 - y)
    m = binary_metrics(y, pred, pred.astype(float))
    adjusted = at_prevalence(m["recall"], m["specificity"], y.mean())
    for key in ("accuracy", "precision", "recall", "f1"):
        assert float(adjusted[key]) == pytest.approx(m[key])


def test_implied_prevalence_inverts_reweighting():
    adjusted = at_prevalence(0.7, 0.9, 0.3)
    assert implied_prevalence(float(adjusted["accuracy"]), float(adjusted["precision"]), 0.7) == pytest.approx(0.3)


def test_paper_table_implies_about_44_percent_threats():
    per_model = [implied_prevalence(v["accuracy"], v["precision"], v["recall"]) for v in PAPER_TABLE1.values()]
    assert min(per_model) > 0.40 and max(per_model) < 0.47
    assert paper_prevalence() == pytest.approx(np.mean(per_model))


def test_no_detections_give_zero_precision_and_f1():
    adjusted = at_prevalence(0.0, 1.0, 0.44)
    assert float(adjusted["precision"]) == 0.0 and float(adjusted["f1"]) == 0.0


def test_corrected_ttest_reduces_to_paired_ttest_without_correction():
    from scipy import stats

    from airsec.report import corrected_ttest
    d = np.array([0.01, 0.02, 0.03, 0.02, 0.025])
    t0, p0 = corrected_ttest(d, 0.0)
    ref = stats.ttest_1samp(d, 0.0)
    assert t0 == pytest.approx(ref.statistic) and p0 == pytest.approx(ref.pvalue)
    t1, p1 = corrected_ttest(d, 0.3 / 0.7)
    assert abs(t1) < abs(t0) and p1 > p0


def test_holm_adjustment():
    from airsec.report import holm
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_unit_weights_reproduce_binary_metrics_with_tied_scores():
    rng = np.random.default_rng(3)
    y = (rng.random(300) < 0.2).astype(int)
    score = np.round(np.clip(0.3 * y + rng.random(300) * 0.7, 0, 1), 1)  # many ties, as from a tree
    pred = (score >= 0.5).astype(int)
    got = weighted_metrics(y, pred, score, np.ones(len(y)))
    ref = binary_metrics(y, pred, score)
    for key in ("accuracy", "precision", "recall", "f1", "auc"):
        assert got[key][0] == pytest.approx(ref[key], abs=1e-12)


def test_auc_counts_a_tied_pair_as_one_half():
    got = weighted_metrics([0, 1], [0, 0], [0.4, 0.4], np.ones((1, 2)))
    assert got["auc"][0] == 0.5 and got["precision"][0] == 0.0 and got["f1"][0] == 0.0


def test_integer_weights_equal_repeated_rows():
    y, pred, score = np.array([0, 1, 1, 0, 1]), np.array([0, 1, 0, 1, 1]), np.array([0.1, 0.8, 0.3, 0.6, 0.6])
    w = np.array([2, 1, 3, 0, 1])
    rows = np.repeat(np.arange(5), w)
    ref = binary_metrics(y[rows], pred[rows], score[rows])
    got = weighted_metrics(y, pred, score, w)
    for key in ("accuracy", "precision", "recall", "f1", "auc"):
        assert got[key][0] == pytest.approx(ref[key])


def test_cluster_counts_draw_every_group_count_once_per_replicate_and_repeat():
    a = cluster_counts(7, 50, np.random.default_rng(5))
    b = cluster_counts(7, 50, np.random.default_rng(5))
    assert a.shape == (50, 7) and (a.sum(1) == 7).all() and (a == b).all()


def test_learning_curve_table_averages_over_splits(tmp_path):
    folder = tmp_path / "learning_curves"
    folder.mkdir()
    for seed, auc in [(0, 0.7), (1, 0.8)]:
        pd.DataFrame(dict(model=["SVM", "DT"], view="v", fraction=0.5, n_train=[100, 100], positives_train=10,
                          groups_train=[40, 40], auc=[auc, auc - 0.1], pr_auc=0.3)).to_csv(
            folder / f"object_seed{seed}.csv", index=False)
    out = learning_curves(tmp_path)
    assert out.model.tolist() == ["DT", "SVM"] and out.n_seeds.tolist() == [2, 2]
    assert out.auc_mean.tolist() == pytest.approx([0.65, 0.75])
    assert out.auc_sd.iloc[1] == pytest.approx(np.std([0.7, 0.8], ddof=1))
    assert learning_curves(tmp_path / "empty") is None
