"""Evaluation measures from the paper plus a few that make imbalance visible.

Paper
    Fuad Mahmud, Badruddowza, Md Shohail Uddin Sarker, Abdullah Al Mamun,
    Md Khorshed Alam, Md Tarek Hasan, Mashaeikh Zaman Md. Eftakhar Choudhury and
    Jannatul Ferdous Shorna, "Advancements in Airline Security: Evaluating Machine
    Learning Models for Threat Detection", The American Journal of Engineering and
    Technology (ISSN 2689-0984), vol. 6, no. 10, pp. 86-99, 2024.
    https://doi.org/10.37547/tajet/Volume06Issue10-10
Paper sections
    Model Evaluation (pp. 90-91): accuracy, precision, recall, F1-score and
    AUC-ROC on the 30 % test set, and the confusion matrix (Result, pp. 93-95).
    The F1-optimal cut-off is this repository's choice; the paper states no
    decision threshold.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)


def binary_metrics(y, pred, score) -> dict:
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(
        accuracy=accuracy_score(y, pred),
        precision=precision_score(y, pred, zero_division=0),
        recall=recall_score(y, pred, zero_division=0),
        f1=f1_score(y, pred, zero_division=0),
        auc=roc_auc_score(y, score),
        balanced_accuracy=balanced_accuracy_score(y, pred),
        specificity=tn / max(tn + fp, 1),
        pr_auc=average_precision_score(y, score),
        tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
    )


def f1_threshold(y, score) -> float:
    """Cut-off that maximises F1 on out-of-fold training scores (never test data).

    The cut-off is placed halfway between the lowest score still called a threat and the next lower
    observed score, so out-of-fold F1 is unchanged. The margin matters for models with coarse scores:
    a tree's leaf fractions shift a little when it is refit on all training rows, and a cut-off sitting
    exactly on an out-of-fold leaf value can then exclude every refit leaf.
    """
    score = np.asarray(score, dtype=float)
    precision, recall, thresholds = precision_recall_curve(y, score)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    best = float(thresholds[int(np.argmax(f1[:-1]))])
    below = score[score < best]
    return best if below.size == 0 else (best + float(below.max())) / 2
