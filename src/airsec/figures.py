"""Figures, built only from the stored run files, predictions and tables.

Paper
    Fuad Mahmud, Badruddowza, Md Shohail Uddin Sarker, Abdullah Al Mamun,
    Md Khorshed Alam, Md Tarek Hasan, Mashaeikh Zaman Md. Eftakhar Choudhury and
    Jannatul Ferdous Shorna, "Advancements in Airline Security: Evaluating Machine
    Learning Models for Threat Detection", The American Journal of Engineering and
    Technology (ISSN 2689-0984), vol. 6, no. 10, pp. 86-99, 2024.
    https://doi.org/10.37547/tajet/Volume06Issue10-10
Paper sections
    Chart 1 (p. 95): the published values next to the re-run. Model Evaluation
    (pp. 90-91): confusion matrices and ROC curves. Not in the paper:
    precision-recall curves, the threshold sweep, calibration, score
    distributions, split-to-split stability, bootstrap intervals, the gap
    between split protocols and the learning curves.
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve, roc_auc_score, roc_curve

from .config import METRICS, PAPER_TABLE1
from .report import ORDER, load_predictions, paper_value, protocols_in, seeds_of

# Okabe-Ito colours, distinguishable with the common forms of colour blindness.
COLOURS = {"DT": "#E69F00", "RF": "#009E73", "SVM": "#0072B2", "NN": "#CC79A7", "NN-128-64": "#D55E00"}
PAPER_GREY = "#BBBBBB"
SAFE, THREAT = "#56B4E9", "#D55E00"
LABELS = {"NN": "NN (size searched)", "NN-128-64": "NN 20-128-64-2 (paper's size)"}
SHORT = {"accuracy": "Acc", "precision": "Prec", "recall": "Rec", "f1": "F1", "auc": "AUC"}
PROTOCOL_TITLES = {
    "object": "Unseen physical objects (main result)",
    "class": "Unseen object categories",
    "view": "Random scan split as in the paper (optimistic: poses of one object on both sides)",
}
PROTOCOL_SHORT = {"view": "random scans\n(paper's split)", "object": "unseen\nobjects", "class": "unseen\ncategories"}
FOUR = ["DT", "RF", "SVM", "NN"]


def _save(fig, path: Path):
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _threshold(runs, protocol, seed, model) -> float:
    run = next(r for r in runs if r["protocol"] == protocol and r["seed"] == seed)
    return next(r["threshold"] for r in run["results"] if r["model"] == model and r["pool"] == "selected")


def chart1(summary: pd.DataFrame, path: Path, protocol: str):
    """Counterpart of the paper's Chart 1: five measures per model, paper vs this study."""
    s = summary[(summary.protocol == protocol) & (summary.pool == "selected") & (summary.rule == "tuned")]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), sharey=True, layout="constrained")
    x = np.arange(len(METRICS))
    for ax, model in zip(axes, FOUR):
        paper = [PAPER_TABLE1[model][m] for m in METRICS]
        ours = [s[(s.model == model) & (s.metric == m)]["mean"].iloc[0] for m in METRICS]
        err = [s[(s.model == model) & (s.metric == m)]["std"].iloc[0] for m in METRICS]
        ax.bar(x - 0.2, paper, 0.4, color=PAPER_GREY, label="Paper (passenger data)")
        ax.bar(x + 0.2, ours, 0.4, yerr=err, capsize=3, color=COLOURS[model], label="This study (COMPASS-XP)")
        ax.set_xticks(x, [SHORT[m] for m in METRICS])
        ax.set_title(model)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Score (0-1)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, fontsize=9)
    fig.suptitle(f"{PROTOCOL_TITLES[protocol]}, mean ± sd over {int(s['n_seeds'].max())} splits")
    _save(fig, path)


def roc_and_pr(results: Path, figures: Path, protocol: str, seed: int):
    pred = load_predictions(results, protocol, seed)
    fig, ax = plt.subplots(figsize=(5.5, 5), layout="constrained")
    for model in FOUR:
        score = pred[f"{model}|selected|score"]
        fpr, tpr, _ = roc_curve(pred.y, score)
        ax.plot(fpr, tpr, color=COLOURS[model], label=f"{model} (AUC {roc_auc_score(pred.y, score):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(f"ROC, {protocol} split, seed {seed}")
    ax.legend(loc="lower right")
    _save(fig, figures / f"roc_{protocol}_seed{seed}.png")

    fig, ax = plt.subplots(figsize=(5.5, 5), layout="constrained")
    for model in FOUR:
        score = pred[f"{model}|selected|score"]
        precision, recall, _ = precision_recall_curve(pred.y, score)
        ax.step(recall, precision, where="post", color=COLOURS[model],
                label=f"{model} (AP {average_precision_score(pred.y, score):.3f})")
    ax.axhline(pred.y.mean(), color="k", ls="--", lw=0.8, label=f"threat share {100 * pred.y.mean():.1f} %")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision-recall, {protocol} split, seed {seed}")
    ax.legend(loc="upper right", fontsize=8)
    _save(fig, figures / f"pr_{protocol}_seed{seed}.png")


def confusion(results: Path, figures: Path, protocol: str, seed: int):
    pred = load_predictions(results, protocol, seed)
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), layout="constrained")
    for ax, model in zip(axes, FOUR):
        cm = confusion_matrix(pred.y, pred[f"{model}|selected|pred"], labels=[0, 1])
        ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, str(v), ha="center", va="center", color="white" if v > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], ["safe", "threat"])
        ax.set_yticks([0, 1], ["safe", "threat"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(model)
    fig.suptitle(f"Confusion matrices, {protocol} split, seed {seed}, F1-tuned cut-off")
    _save(fig, figures / f"confusion_{protocol}_seed{seed}.png")


def threshold_sweep(results: Path, runs, path: Path, protocol: str, seed: int):
    """Test precision, recall and F1 at every cut-off; the dashed line is the cut-off chosen on training folds."""
    pred = load_predictions(results, protocol, seed)
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), layout="constrained")
    for ax, model in zip(axes, FOUR):
        precision, recall, cuts = precision_recall_curve(pred.y, pred[f"{model}|selected|score"])
        precision, recall = precision[:-1], recall[:-1]
        f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
        ax.plot(cuts, precision, color="#0072B2", ls="--", label="precision")
        ax.plot(cuts, recall, color="#E69F00", ls=":", lw=2, label="recall")
        ax.plot(cuts, f1, color="black", label="F1")
        ax.axvline(_threshold(runs, protocol, seed, model), color="#555555", ls="-.", lw=1,
                   label="cut-off from training folds")
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("SVM margin" if model == "SVM" else "Threat probability")
        ax.set_title(model)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Test score")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4, fontsize=9)
    fig.suptitle(f"Threshold sweep on the test split, {protocol} split, seed {seed}")
    _save(fig, path)


def _pooled(results: Path, runs, protocol: str) -> pd.DataFrame:
    return pd.concat([load_predictions(results, protocol, s).assign(seed=s) for s in seeds_of(runs, protocol)])


def calibration(results: Path, runs, path: Path, protocol: str, bins: int = 10):
    """Reliability diagram on all test scans of all splits. SVM gives a margin, not a probability."""
    pred = _pooled(results, runs, protocol)
    fig, ax = plt.subplots(figsize=(5.8, 5.2), layout="constrained")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="perfect calibration")
    for model in ["DT", "RF", "NN", "NN-128-64"]:
        p = pred[f"{model}|selected|score"].to_numpy()
        edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
        which = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
        frame = pd.DataFrame(dict(p=p, y=pred.y.to_numpy(), b=which)).groupby("b").mean()
        brier = float(np.mean((p - pred.y.to_numpy()) ** 2))
        ax.plot(frame.p, frame.y, "o-", color=COLOURS[model], ms=4,
                label=f"{LABELS.get(model, model)} (Brier {brier:.3f})")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Predicted threat probability (bin mean)")
    ax.set_ylabel("Observed threat share")
    ax.set_title(f"Calibration, {protocol} split, all {len(seeds_of(runs, protocol))} splits")
    ax.legend(loc="upper left", fontsize=8)
    _save(fig, path)


def score_distributions(results: Path, runs, path: Path, protocol: str):
    pred = _pooled(results, runs, protocol)
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), layout="constrained")
    for ax, model in zip(axes, FOUR):
        s = pred[f"{model}|selected|score"]
        edges = np.linspace(s.min(), s.max(), 31)
        ax.hist(s[pred.y == 0], edges, density=True, color=SAFE, alpha=0.6, label="safe scans")
        ax.hist(s[pred.y == 1], edges, density=True, color=THREAT, alpha=0.6, label="threat scans")
        ax.set_xlabel("SVM margin" if model == "SVM" else "Threat probability")
        ax.set_title(model)
    axes[0].set_ylabel("Density")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Test score distributions, {protocol} split, all {len(seeds_of(runs, protocol))} splits")
    _save(fig, path)


def seed_stability(df: pd.DataFrame, runs, path: Path):
    """Each split's AUC and F1 (dots) and their mean (bar), per model and protocol."""
    d = df[(df.pool == "selected") & (df.rule == "tuned")]
    protocols = protocols_in(runs)
    fig, axes = plt.subplots(2, len(protocols), figsize=(4.6 * len(protocols), 6.5), sharey="row",
                             layout="constrained", squeeze=False)
    for col, protocol in enumerate(protocols):
        for row, metric in enumerate(["auc", "f1"]):
            ax = axes[row, col]
            for i, model in enumerate(ORDER):
                v = d[(d.protocol == protocol) & (d.model == model) & (d.metric == metric)].value.to_numpy()
                jitter = np.linspace(-0.18, 0.18, len(v))
                ax.scatter(i + jitter, v, s=14, color=COLOURS[model], alpha=0.8)
                ax.hlines(v.mean(), i - 0.3, i + 0.3, color="black", lw=1.5)
            ax.set_xticks(range(len(ORDER)), [m.replace("NN-128-64", "NN-128\n-64") for m in ORDER], fontsize=8)
            ax.grid(axis="y", alpha=0.3)
            if row == 0:
                ax.set_title(PROTOCOL_SHORT[protocol].replace("\n", " "))
            if col == 0:
                ax.set_ylabel("ROC AUC" if metric == "auc" else "F1 (tuned cut-off)")
    fig.suptitle("Split-to-split stability: one dot per split, line = mean")
    _save(fig, path)


def bootstrap_forest(ci: pd.DataFrame, path: Path, protocol: str):
    """Mean over splits with its 95 % cluster-bootstrap interval; diamonds are the paper's values."""
    c = ci[ci.protocol == protocol]
    fig, axes = plt.subplots(1, len(METRICS), figsize=(15, 3.6), sharey=True, layout="constrained")
    y = np.arange(len(ORDER))[::-1]
    for ax, metric in zip(axes, METRICS):
        for yi, model in zip(y, ORDER):
            r = c[(c.model == model) & (c.metric == metric)].iloc[0]
            ax.errorbar(r["mean"], yi, xerr=[[r["mean"] - r.ci_low], [r.ci_high - r["mean"]]], fmt="o",
                        color=COLOURS[model], capsize=3)
            ax.plot(paper_value(model, metric), yi + 0.25, "D", color=PAPER_GREY, ms=5, mec="#777777")
        ax.set_title(SHORT[metric])
        ax.set_xlim(0, 1)
        ax.grid(axis="x", alpha=0.3)
    axes[0].set_yticks(y, [LABELS.get(m, m) for m in ORDER], fontsize=8)
    n = int(c.n_seeds.max())
    fig.suptitle(f"{PROTOCOL_TITLES[protocol]}: mean over {n} splits with 95 % bootstrap interval "
                 f"(grey diamond: paper, passenger data)", fontsize=10)
    _save(fig, path)


def protocol_gap(ci: pd.DataFrame, path: Path):
    """AUC and F1 under the three split protocols, with 95 % bootstrap intervals."""
    order = [p for p in ["view", "object", "class"] if p in set(ci.protocol)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    for ax, metric in zip(axes, ["auc", "f1"]):
        for k, model in enumerate(ORDER):
            c = ci[(ci.model == model) & (ci.metric == metric)].set_index("protocol").loc[order]
            x = np.arange(len(order)) + (k - 2) * 0.06
            ax.errorbar(x, c["mean"], yerr=[c["mean"] - c.ci_low, c.ci_high - c["mean"]], fmt="o-",
                        color=COLOURS[model], capsize=3, label=LABELS.get(model, model))
        ax.set_xticks(range(len(order)), [PROTOCOL_SHORT[p] for p in order])
        ax.set_ylabel("ROC AUC" if metric == "auc" else "F1 (tuned cut-off)")
        ax.grid(axis="y", alpha=0.3)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=5, fontsize=9)
    fig.suptitle("Gap between split protocols: mean over splits, 95 % bootstrap interval")
    _save(fig, path)


def learning_curves(curves: pd.DataFrame, path: Path):
    """Test ROC AUC when each model's chosen setting is refit on part of the training set."""
    order = [p for p in ["view", "object", "class"] if p in set(curves.protocol)]
    unit = {"view": "scans", "object": "objects", "class": "categories"}
    fig, axes = plt.subplots(1, len(order), figsize=(5 * len(order), 4.2), sharey=True, layout="constrained",
                             squeeze=False)
    for ax, protocol in zip(axes[0], order):
        c = curves[curves.protocol == protocol]
        for model in ORDER:
            m = c[c.model == model].sort_values("fraction")
            x = 100 * m.fraction
            ax.plot(x, m.auc_mean, "o-", color=COLOURS[model], ms=4, label=LABELS.get(model, model))
            ax.fill_between(x, m.auc_mean - m.auc_sd, m.auc_mean + m.auc_sd, color=COLOURS[model], alpha=0.08)
        full = c[c.fraction == c.fraction.max()]
        size = f"{full.n_train.mean():.0f} scans"
        if protocol != "view":
            size += f", {full.groups_train.mean():.0f} {unit[protocol]}"
        ax.set_title(f"{PROTOCOL_SHORT[protocol].replace(chr(10), ' ')}\n(full training set: {size})", fontsize=10)
        ax.set_xlabel(f"Training {unit[protocol]} used (%)")
        ax.set_xlim(0, 105)
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("Test ROC AUC")
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="outside lower center", ncol=5, fontsize=9)
    n = int(curves.n_seeds.max())
    fig.suptitle(f"Learning curves: chosen setting refit on part of the training set, mean ± sd over {n} splits")
    _save(fig, path)


def build_figures(results: Path, figures: Path, frames: dict) -> list[Path]:
    figures.mkdir(exist_ok=True)
    runs, df, summary, ci = frames["runs"], frames["df"], frames["summary"], frames["ci"]
    for protocol in protocols_in(runs):
        first = seeds_of(runs, protocol)[0]
        chart1(summary, figures / f"chart1_{protocol}.png", protocol)
        roc_and_pr(results, figures, protocol, first)
        confusion(results, figures, protocol, first)
        bootstrap_forest(ci, figures / f"bootstrap_ci_{protocol}.png", protocol)
    main = "object" if "object" in protocols_in(runs) else protocols_in(runs)[0]
    first = seeds_of(runs, main)[0]
    threshold_sweep(results, runs, figures / f"threshold_{main}_seed{first}.png", main, first)
    calibration(results, runs, figures / f"calibration_{main}.png", main)
    score_distributions(results, runs, figures / f"scores_{main}.png", main)
    seed_stability(df, runs, figures / "seed_stability.png")
    protocol_gap(ci, figures / "protocol_gap.png")
    if frames.get("curves") is not None:
        learning_curves(frames["curves"], figures / "learning_curves.png")
    return sorted(figures.glob("*.png"))
