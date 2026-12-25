"""Thirty hand-crafted intensity descriptors per Density scan.

These are the 30 features used by the first version of this project. They form
the most literal analogue of the paper's 30-column table and serve as a
baseline for the CNN features.

Paper
    Fuad Mahmud, Badruddowza, Md Shohail Uddin Sarker, Abdullah Al Mamun,
    Md Khorshed Alam, Md Tarek Hasan, Mashaeikh Zaman Md. Eftakhar Choudhury and
    Jannatul Ferdous Shorna, "Advancements in Airline Security: Evaluating Machine
    Learning Models for Threat Detection", The American Journal of Engineering and
    Technology (ISSN 2689-0984), vol. 6, no. 10, pp. 86-99, 2024.
    https://doi.org/10.37547/tajet/Volume06Issue10-10
Paper sections
    Data Collection (pp. 88-89): a 30-column tabular stand-in for the paper's 30
    features, reported as a baseline feature view.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def describe(img: Image.Image) -> dict:
    a = np.asarray(img.convert("L"))
    hist = np.bincount(a.ravel(), minlength=256) / a.size
    feats = {f"bin{i:02}": float(v) for i, v in enumerate(hist.reshape(16, 16).sum(1))}
    x = a.astype(np.float32) / 255
    positive = hist[hist > 0]
    feats.update(mean=float(x.mean()), sd=float(x.std()), nonzero=float(1 - hist[0]),
                 entropy=float(-np.dot(positive, np.log2(positive))))
    cdf = hist.cumsum()
    for p in (10, 25, 50, 75, 90, 99):
        feats[f"q{p}"] = float(np.searchsorted(cdf, p / 100) / 255)
    for axis in (0, 1):
        grad = np.abs(np.diff(x, axis=axis))
        feats[f"grad_mean_{axis}"] = float(grad.mean())
        feats[f"grad_sd_{axis}"] = float(grad.std())
    return feats


def table(paths: list[Path]) -> pd.DataFrame:
    rows = []
    for path in paths:
        with Image.open(path) as img:
            rows.append(describe(img))
    frame = pd.DataFrame(rows)
    assert frame.shape[1] == 30 and np.isfinite(frame.to_numpy()).all()
    return frame
