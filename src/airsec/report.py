"""Tables from the stored run files and test predictions.

Paper
    Fuad Mahmud, Badruddowza, Md Shohail Uddin Sarker, Abdullah Al Mamun,
    Md Khorshed Alam, Md Tarek Hasan, Mashaeikh Zaman Md. Eftakhar Choudhury and
    Jannatul Ferdous Shorna, "Advancements in Airline Security: Evaluating Machine
    Learning Models for Threat Detection", The American Journal of Engineering and
    Technology (ISSN 2689-0984), vol. 6, no. 10, pp. 86-99, 2024.
    https://doi.org/10.37547/tajet/Volume06Issue10-10
Paper sections
    Table 1 (p. 94): the published values next to the re-run, for each split
    protocol. Performance Comparison (p. 91). Not in the paper: the bootstrap
    confidence intervals, the default-rule tables, the threat-share
    re-weighting, the paired model tests and the learning curves.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .config import METRICS, PAPER_TABLE1, PROTOCOLS

EXTRA = ("balanced_accuracy", "specificity", "pr_auc")
ORDER = ["DT", "RF", "SVM", "NN", "NN-128-64"]
N_BOOT = 1000
BOOT_SEED = 2024
# Bootstrap unit per protocol: scans of one object (or of one category, when whole categories are
# held out) are not independent, so they are drawn together.
CLUSTER = {"object": "object_id", "class": "class", "view": "object_id"}


def load_runs(results: Path) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted((results / "runs").glob("*.json"))]


def load_predictions(results: Path, protocol: str, seed: int) -> pd.DataFrame:
    return pd.read_csv(results / "predictions" / f"{protocol}_seed{seed}.csv.gz", dtype={"basename": str})


def load_meta(results: Path) -> pd.DataFrame:
    return pd.read_csv(results / "features" / "meta.csv", dtype={"basename": str}).set_index("basename")


def protocols_in(runs: list[dict]) -> list[str]:
    return [p for p in PROTOCOLS if any(r["protocol"] == p for r in runs)]


def seeds_of(runs: list[dict], protocol: str) -> list[int]:
    return sorted(r["seed"] for r in runs if r["protocol"] == protocol)


def tidy(runs: list[dict]) -> pd.DataFrame:
    rows = []
    for run in runs:
        for r in run["results"]:
            for rule in ("tuned", "default"):
                for metric in METRICS + EXTRA:
                    rows.append(dict(protocol=run["protocol"], seed=run["seed"], model=r["model"], pool=r["pool"],
                                     view=r["view"], rule=rule, metric=metric, value=r[rule][metric]))
        for metric in METRICS + EXTRA:
            for rule in ("tuned", "default"):
                rows.append(dict(protocol=run["protocol"], seed=run["seed"], model="All-negative", pool="baseline",
                                 view="-", rule=rule, metric=metric, value=run["baseline_all_negative"][metric]))
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    keys = ["protocol", "model", "pool", "rule", "metric"]
    out = df.groupby(keys).value.agg(["mean", "std", "count"]).reset_index()
    return out.rename(columns={"count": "n_seeds"})


def selection_counts(runs: list[dict]) -> pd.DataFrame:
    rows = [dict(protocol=run["protocol"], seed=run["seed"], model=r["model"], view=r["view"],
                 params=json.dumps(r["params"]), cv_auc=r["cv_auc"], threshold=r["threshold"])
            for run in runs for r in run["results"] if r["pool"] == "selected"]
    return pd.DataFrame(rows)


def cluster_counts(n_groups: int, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """How often each group is drawn in each bootstrap replicate (n_boot x n_groups), drawing with replacement."""
    draws = rng.integers(0, n_groups, size=(n_boot, n_groups))
    counts = np.zeros((n_boot, n_groups))
    np.add.at(counts, (np.repeat(np.arange(n_boot), n_groups), draws.ravel()), 1)
    return counts


def _ratio(a, b, empty=0.0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.where(b > 0, a / np.where(b > 0, b, 1), empty)


def weighted_metrics(y, pred, score, weights) -> dict:
    """Accuracy, precision, recall, F1 and ROC AUC for every row of weights.

    With unit weights these equal metrics.binary_metrics (zero precision, recall or F1 when nothing is
    predicted or present). In the AUC a tied threat/safe pair counts one half.
    """
    y, pred = np.asarray(y).astype(bool), np.asarray(pred).astype(bool)
    score, w = np.asarray(score, float), np.atleast_2d(np.asarray(weights, float))
    tp, fp = w[:, y & pred].sum(1), w[:, ~y & pred].sum(1)
    fn, tn = w[:, y & ~pred].sum(1), w[:, ~y & ~pred].sum(1)
    pos, neg = score[y], score[~y]
    beats = (pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])
    wp, wn = w[:, y], w[:, ~y]
    with np.errstate(all="ignore"):  # some macOS BLAS builds raise spurious warnings in matmul
        pairs = ((wp @ beats) * wn).sum(1)
    auc = _ratio(pairs, wp.sum(1) * wn.sum(1), empty=np.nan)
    return dict(accuracy=_ratio(tp + tn, tp + fp + fn + tn), precision=_ratio(tp, tp + fp),
                recall=_ratio(tp, tp + fn), f1=_ratio(2 * tp, 2 * tp + fp + fn), auc=auc)


def bootstrap(results: Path, runs: list[dict], n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> pd.DataFrame:
    """95 % percentile intervals for the mean over splits (tuned cut-off, feature view chosen by CV).

    Every replicate draws the clusters of the whole dataset with replacement (CLUSTER: objects, or
    categories when whole categories are held out), weights each test scan of every split by how often its
    cluster was drawn, and averages the metric over the splits. One draw serves all splits, because the
    test sets of different splits overlap, and all models, so their intervals are paired. Models are not
    refit: the interval covers which scans happened to be tested; the SD over splits shows how much the
    result moves when the split, and with it the training, changes.
    """
    meta = load_meta(results)
    rows = []
    for protocol in protocols_in(runs):
        codes, uniques = pd.factorize(meta[CLUSTER[protocol]])
        code_of = pd.Series(codes, index=meta.index)
        counts = cluster_counts(len(uniques), n_boot, np.random.default_rng([seed, PROTOCOLS.index(protocol)]))
        seeds = seeds_of(runs, protocol)
        point = {(m, k): [] for m in ORDER for k in METRICS}
        boot = {(m, k): [] for m in ORDER for k in METRICS}
        for s in seeds:
            pred = load_predictions(results, protocol, s)
            w = counts[:, code_of.loc[pred.basename].to_numpy()]
            for model in ORDER:
                args = pred.y, pred[f"{model}|selected|pred"], pred[f"{model}|selected|score"]
                one, many = weighted_metrics(*args, np.ones(len(pred))), weighted_metrics(*args, w)
                for k in METRICS:
                    point[model, k].append(one[k][0])
                    boot[model, k].append(many[k])
        for (model, k), values in boot.items():
            means = np.nanmean(np.vstack(values), axis=0)
            low, high = np.nanpercentile(means, [2.5, 97.5])
            rows.append(dict(protocol=protocol, model=model, metric=k, mean=float(np.mean(point[model, k])),
                             ci_low=float(low), ci_high=float(high), n_seeds=len(seeds), n_boot=n_boot,
                             cluster=CLUSTER[protocol]))
    return pd.DataFrame(rows)


def paper_value(model: str, metric: str) -> float:
    return PAPER_TABLE1["NN" if model.startswith("NN") else model][metric]


def table1(summary: pd.DataFrame, ci: pd.DataFrame | None, protocol: str, rule: str = "tuned") -> pd.DataFrame:
    """Table 1 layout: paper value, mean and SD over splits and, for the tuned rule, the 95 % interval."""
    s = summary[(summary.protocol == protocol) & (summary.rule == rule)]
    rows = []
    for model in ORDER + ["All-negative"]:
        pool = "baseline" if model == "All-negative" else "selected"
        for metric in METRICS:
            row = s[(s.model == model) & (s.pool == pool) & (s.metric == metric)]
            if row.empty:
                continue
            out = dict(model=model, metric=metric, paper=np.nan if model == "All-negative" else paper_value(model, metric),
                       mean=row["mean"].iloc[0], sd=row["std"].iloc[0], n_seeds=int(row["n_seeds"].iloc[0]),
                       ci_low=np.nan, ci_high=np.nan)
            if ci is not None:
                c = ci[(ci.protocol == protocol) & (ci.model == model) & (ci.metric == metric)]
                if len(c):
                    out.update(ci_low=c.ci_low.iloc[0], ci_high=c.ci_high.iloc[0])
            rows.append(out)
    return pd.DataFrame(rows)


def implied_prevalence(accuracy: float, precision: float, recall: float) -> float:
    """Threat share that makes one row of accuracy, precision and recall consistent.

    With prevalence p, accuracy = p * recall + (1 - p) * specificity and
    precision = p * recall / (p * recall + (1 - p) * (1 - specificity)); eliminating specificity gives p.
    """
    return (1 - accuracy) / (recall * (1 / precision - 1) + 1 - recall)


def paper_prevalence() -> float:
    """Mean threat share implied by the four rows of the paper's Table 1."""
    return float(np.mean([implied_prevalence(v["accuracy"], v["precision"], v["recall"])
                          for v in PAPER_TABLE1.values()]))


def at_prevalence(recall, specificity, prevalence: float) -> dict:
    """Accuracy, precision and F1 the same classifier would show at another threat share.

    Recall and specificity do not depend on the threat share; accuracy, precision and F1 do.
    The decision threshold is left as it is (it was tuned for COMPASS-XP's own share).
    """
    recall, specificity = np.asarray(recall, float), np.asarray(specificity, float)
    hits = prevalence * recall
    alarms = (1 - prevalence) * (1 - specificity)
    precision = np.where(hits + alarms > 0, hits / np.maximum(hits + alarms, 1e-12), 0.0)
    f1 = np.where(precision + recall > 0, 2 * precision * recall / np.maximum(precision + recall, 1e-12), 0.0)
    return dict(accuracy=hits + (1 - prevalence) * specificity, precision=precision, recall=recall, f1=f1)


def reweighted(df: pd.DataFrame, protocol: str, prevalence: float) -> pd.DataFrame:
    """Each split's measured recall and specificity, re-weighted to the paper's threat share."""
    d = df[(df.protocol == protocol) & (df.pool == "selected") & (df.rule == "tuned")]
    wide = d.pivot_table(index=["model", "seed"], columns="metric", values="value").reset_index()
    adjusted = wide.assign(**at_prevalence(wide.recall, wide.specificity, prevalence))
    rows = []
    for model in ORDER:
        a = adjusted[adjusted.model == model]
        for metric in ("accuracy", "precision", "recall", "f1"):
            rows.append(dict(model=model, metric=metric, paper=paper_value(model, metric), mean=a[metric].mean(),
                             sd=a[metric].std(), threat_share=prevalence))
    return pd.DataFrame(rows)


def feature_views(summary: pd.DataFrame, protocol: str) -> pd.DataFrame:
    """AUC and F1 of every fixed feature view next to the view chosen by cross-validation."""
    s = summary[(summary.protocol == protocol) & (summary.rule == "tuned") & (summary.pool != "baseline")]
    wide = s[s.metric.isin(["auc", "f1"])].pivot_table(index=["pool", "model"], columns="metric",
                                                         values=["mean", "std"])
    wide.columns = [f"{metric}_{stat.replace('std', 'sd')}" for stat, metric in wide.columns]
    return wide.reset_index()[["pool", "model", "auc_mean", "auc_sd", "f1_mean", "f1_sd"]]


PAIRS = [("NN", "RF"), ("NN", "SVM"), ("SVM", "RF"), ("RF", "DT"), ("SVM", "DT"), ("NN", "DT")]


def corrected_ttest(differences, test_train_ratio: float) -> tuple[float, float]:
    """Corrected resampled t-test for repeated random train/test splits (Nadeau and Bengio, 2003).

    The ordinary paired t-test treats the splits as independent; they share most of their rows, so its
    variance is too small. The correction scales the variance by (1/J + n_test/n_train).
    """
    d = np.asarray(differences, dtype=float)
    se = np.sqrt((1 / len(d) + test_train_ratio) * d.var(ddof=1))
    if se == 0:
        return (0.0, 1.0) if d.mean() == 0 else (float(np.sign(d.mean()) * np.inf), 0.0)
    t = d.mean() / se
    return float(t), float(2 * stats.t.sf(abs(t), len(d) - 1))


def holm(pvalues) -> np.ndarray:
    """Holm step-down adjustment for several comparisons."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]).clip(max=1)
    out = np.empty_like(p)
    out[order] = adjusted
    return out


def model_tests(df: pd.DataFrame, runs: list[dict], protocol: str, metric: str = "auc") -> pd.DataFrame:
    """Paired AUC comparisons across splits, corrected resampled t-test with Holm adjustment."""
    d = df[(df.protocol == protocol) & (df.pool == "selected") & (df.rule == "tuned") & (df.metric == metric)]
    wide = d.pivot_table(index="seed", columns="model", values="value")
    ratio = float(np.mean([r["n_test"] / r["n_train"] for r in runs if r["protocol"] == protocol]))
    rows = []
    for a, b in PAIRS:
        diff = (wide[a] - wide[b]).dropna()
        t, p = corrected_ttest(diff, ratio)
        rows.append(dict(first=a, second=b, metric=metric, diff_mean=diff.mean(), diff_sd=diff.std(),
                         first_higher=int((diff > 0).sum()), n_seeds=len(diff), t=t, p=p))
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out.p)
    return out


def learning_curves(results: Path) -> pd.DataFrame | None:
    """Test ROC and PR AUC against the share of training groups: mean and SD over splits."""
    files = sorted((results / "learning_curves").glob("*_seed*.csv"))
    if not files:
        return None
    parts = []
    for path in files:
        protocol, seed = path.stem.rsplit("_seed", 1)
        parts.append(pd.read_csv(path).assign(protocol=protocol, seed=int(seed)))
    df = pd.concat(parts, ignore_index=True)
    df["model"] = pd.Categorical(df.model, ORDER, ordered=True)
    out = df.groupby(["protocol", "model", "fraction"], observed=True).agg(
        n_train=("n_train", "mean"), groups_train=("groups_train", "mean"), auc_mean=("auc", "mean"),
        auc_sd=("auc", "std"), pr_auc_mean=("pr_auc", "mean"), pr_auc_sd=("pr_auc", "std"),
        n_seeds=("seed", "nunique")).reset_index()
    return out.assign(model=out.model.astype(str))


def build_tables(results: Path) -> dict:
    """Write every table to results/tables/ and return the frames the figures need."""
    runs = load_runs(results)
    if not runs:
        raise RuntimeError(f"no run files in {results / 'runs'}")
    tables = results / "tables"
    tables.mkdir(exist_ok=True)
    df = tidy(runs)
    summary = summarise(df)
    ci = bootstrap(results, runs)
    prevalence = paper_prevalence()
    df.to_csv(tables / "all_metrics.csv", index=False)
    summary.to_csv(tables / "summary.csv", index=False)
    selection_counts(runs).to_csv(tables / "selected_models.csv", index=False)
    ci.to_csv(tables / "bootstrap_ci.csv", index=False)
    for protocol in protocols_in(runs):
        table1(summary, ci, protocol).to_csv(tables / f"table1_{protocol}.csv", index=False)
        table1(summary, None, protocol, rule="default").to_csv(tables / f"table1_{protocol}_default_rule.csv",
                                                               index=False)
        reweighted(df, protocol, prevalence).to_csv(tables / f"reweighted_{protocol}.csv", index=False)
        feature_views(summary, protocol).to_csv(tables / f"feature_views_{protocol}.csv", index=False)
        if len(seeds_of(runs, protocol)) >= 3:
            model_tests(df, runs, protocol).to_csv(tables / f"model_tests_{protocol}.csv", index=False)
    curves = learning_curves(results)
    if curves is not None:
        curves.to_csv(tables / "learning_curves.csv", index=False)
    return dict(runs=runs, df=df, summary=summary, ci=ci, curves=curves)
