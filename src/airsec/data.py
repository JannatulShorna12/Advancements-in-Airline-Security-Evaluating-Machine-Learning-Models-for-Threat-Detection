"""COMPASS-XP v1.0.0 labels and file checks (Griffin, Caldwell and Andrews, 2019; CC BY 4.0).

The data is not part of this repository. README.md (Data availability) gives the
download: meta.txt and the five X-ray folders of COMPASS-XP.zip on Zenodo,
unpacked to data/compass-xp/. Before any feature is computed, the counts and the
SHA-256 of every file are checked against the copy behind the stored results.

Paper
    Fuad Mahmud, Badruddowza, Md Shohail Uddin Sarker, Abdullah Al Mamun,
    Md Khorshed Alam, Md Tarek Hasan, Mashaeikh Zaman Md. Eftakhar Choudhury and
    Jannatul Ferdous Shorna, "Advancements in Airline Security: Evaluating Machine
    Learning Models for Threat Detection", The American Journal of Engineering and
    Technology (ISSN 2689-0984), vol. 6, no. 10, pp. 86-99, 2024.
    https://doi.org/10.37547/tajet/Volume06Issue10-10
Paper sections
    Data Collection (pp. 88-89): the paper's 100,000 passenger records with 30
    features are not public. COMPASS-XP scans of real objects, each labelled
    dangerous or safe for aviation, take their place.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from .config import CHANNELS

DOI = "10.5281/zenodo.2654887"
VERSION = "1.0.0"
# SHA-256 of meta.txt and of the 1,901 labelled scans in five channels, as recorded by the feature
# extraction behind the stored results (results/features/extract_features.json).
META_SHA256 = "50ee364fe4e1250da5eb59e60356c12bd407e5a184d9cf8be551c7794ef00187"
IMAGES_SHA256 = "95f6b2e28d73ae08cdf179b1399cea15b7931196373789d504f9ac0e1e06b6e6"


def load_meta(path: Path) -> pd.DataFrame:
    """Labelled scans only. The 27 empty-tray scans carry no danger label."""
    meta = pd.read_csv(path, sep="\t", index_col=0, dtype={"basename": str, "dangerous": "string"})
    meta = meta[meta["dangerous"].notna()].copy()
    meta["y"] = (meta["dangerous"] == "True").astype(int)
    meta["object_id"] = meta["class"] + "#" + meta["instance"].astype(str)
    columns = ["basename", "class", "instance", "pose", "scan_tray", "object_id", "y"]
    return meta.sort_values("basename").reset_index(drop=True)[columns]


def check_counts(meta: pd.DataFrame) -> None:
    expected = dict(rows=1901, positive=258, objects=501, classes=369)
    found = dict(rows=len(meta), positive=int(meta.y.sum()), objects=meta.object_id.nunique(),
                 classes=meta["class"].nunique())
    if found != expected:
        raise RuntimeError(f"unexpected COMPASS-XP counts {found}, expected {expected}")
    if meta.groupby("object_id").y.nunique().max() != 1:
        raise RuntimeError("an object has mixed danger labels")


def sha256_of(data_dir: Path, names) -> tuple[str, str]:
    """SHA-256 of meta.txt, and one SHA-256 over every channel image of the given scans, in order."""
    digest = hashlib.sha256()
    for channel in CHANNELS:
        for name in names:
            digest.update(f"{channel}/{name}:".encode())
            digest.update(hashlib.sha256((data_dir / channel / f"{name}.png").read_bytes()).digest())
    return hashlib.sha256((data_dir / "meta.txt").read_bytes()).hexdigest(), digest.hexdigest()


def check_sha256(meta_sha256: str, images_sha256: str, expected=(META_SHA256, IMAGES_SHA256)) -> None:
    if (meta_sha256, images_sha256) != tuple(expected):
        raise RuntimeError("COMPASS-XP files differ from the ones behind the stored results "
                           f"(meta {meta_sha256[:12]}, images {images_sha256[:12]})")
