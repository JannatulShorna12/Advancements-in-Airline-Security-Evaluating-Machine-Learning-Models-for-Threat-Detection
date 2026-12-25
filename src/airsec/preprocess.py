"""Preprocessing exactly as listed in the paper's methodology (p. 89).

Paper step                         -> here
missing values: mean / mode        -> mean imputation (COMPASS-XP has no gaps)
encoding: one-hot / label          -> not needed (all inputs are numeric)
Min-Max normalisation              -> MinMaxScaler, fitted on training rows
chi-square + RFE, 30 -> 20         -> SelectKBest(chi2, 25) then RFE to 20
For CNN embeddings the 30 input features are their first 30 principal
components. Everything is fitted on training rows only.

Paper
    Fuad Mahmud, Badruddowza, Md Shohail Uddin Sarker, Abdullah Al Mamun,
    Md Khorshed Alam, Md Tarek Hasan, Mashaeikh Zaman Md. Eftakhar Choudhury and
    Jannatul Ferdous Shorna, "Advancements in Airline Security: Evaluating Machine
    Learning Models for Threat Detection", The American Journal of Engineering and
    Technology (ISSN 2689-0984), vol. 6, no. 10, pp. 86-99, 2024.
    https://doi.org/10.37547/tajet/Volume06Issue10-10
Paper sections
    Data Preprocessing (p. 89): missing values, feature encoding, Min-Max
    normalisation, chi-square tests and Recursive Feature Elimination.
"""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.feature_selection import RFE, SelectKBest, chi2
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from .config import K_CHI2, N_FEATURES, N_SELECTED


def paper_preprocessor(kind: str, seed: int) -> Pipeline:
    if kind == "embedding":
        head = [StandardScaler(), PCA(n_components=N_FEATURES, random_state=seed)]
    elif kind == "tabular":
        head = [SimpleImputer(strategy="mean")]
    else:
        raise ValueError(kind)
    rfe = RFE(LogisticRegression(max_iter=5000, class_weight="balanced"), n_features_to_select=N_SELECTED)
    return make_pipeline(*head, MinMaxScaler(clip=True), SelectKBest(chi2, k=K_CHI2), rfe)


def selected_columns(pipeline: Pipeline) -> list[int]:
    """Indices (into the 30 input features) that survive chi-square and RFE."""
    kbest = pipeline.named_steps["selectkbest"].get_support(indices=True)
    return [int(i) for i in kbest[pipeline.named_steps["rfe"].support_]]


def build_views(embeddings: dict[str, np.ndarray], summary30: np.ndarray | None,
                channels: tuple[str, ...]) -> dict[str, tuple[np.ndarray, str]]:
    """Feature views: per backbone, the Colour scan alone and all five X-ray channels."""
    views = {}
    backbones = sorted({key.split("/")[0] for key in embeddings})
    for backbone in backbones:
        views[f"{backbone}_colour"] = (embeddings[f"{backbone}/Colour"].astype(np.float32), "embedding")
        views[f"{backbone}_xray5"] = (
            np.hstack([embeddings[f"{backbone}/{c}"] for c in channels]).astype(np.float32), "embedding")
    if summary30 is not None:
        views["summary30"] = (summary30.astype(np.float32), "tabular")
    return views
