"""Stage 2: the paper's DT / RF / SVM / NN protocol on the extracted features (CPU).

Paper
    Fuad Mahmud, Badruddowza, Md Shohail Uddin Sarker, Abdullah Al Mamun,
    Md Khorshed Alam, Md Tarek Hasan, Mashaeikh Zaman Md. Eftakhar Choudhury and
    Jannatul Ferdous Shorna, "Advancements in Airline Security: Evaluating Machine
    Learning Models for Threat Detection", The American Journal of Engineering and
    Technology (ISSN 2689-0984), vol. 6, no. 10, pp. 86-99, 2024.
    https://doi.org/10.37547/tajet/Volume06Issue10-10
Paper sections
    Methodology (pp. 88-91): Data Preprocessing, Model Selection, Model Training,
    Model Evaluation and Hyperparameter Optimization for every split protocol and
    seed. Writes the runs behind Table 1 (p. 94); scripts/make_report.py turns
    them into the tables and figures.
"""
import os

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT / "src"), os.environ.get("PYTHONPATH")]))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from airsec import models
from airsec.config import CHANNELS, PROTOCOLS, SEEDS
from airsec.pipeline import run_job
from airsec.preprocess import build_views

KAGGLE = Path("/kaggle/working").exists()


def find_features(given):
    if given:
        return Path(given)
    hits = sorted(Path("/kaggle/input").rglob("embeddings.npz")) if KAGGLE else []
    if not hits:
        raise SystemExit("features not found; pass --features")
    return hits[0].parent


def library_versions():
    from importlib.metadata import PackageNotFoundError, version
    found = {}
    for name in ("numpy", "pandas", "scikit-learn", "scipy", "joblib", "torch", "matplotlib"):
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            found[name] = None
    return found


def run_tests(out):
    result = subprocess.run([sys.executable, "-m", "pytest", "-q", str(ROOT / "tests")],
                            capture_output=True, text=True, cwd=ROOT)
    (out / "tests.log").write_text(result.stdout + result.stderr)
    print(result.stdout[-1500:], flush=True)
    if result.returncode != 0:
        raise SystemExit("unit tests failed; see tests.log")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features")
    ap.add_argument("--out", type=Path, default=Path("/kaggle/working/results" if KAGGLE else "results"))
    ap.add_argument("--protocols", nargs="+", default=list(PROTOCOLS), choices=list(PROTOCOLS))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--models", nargs="+", default=list(models.GRIDS), choices=list(models.GRIDS))
    ap.add_argument("--views", nargs="+", help="restrict feature views")
    ap.add_argument("--quick", action="store_true", help="two candidates per model (probe runs)")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--skip-tests", action="store_true")
    args = ap.parse_args()
    started = time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.skip_tests:
        run_tests(args.out)

    feat_dir = find_features(args.features)
    meta = pd.read_csv(feat_dir / "meta.csv", dtype={"basename": str})
    with np.load(feat_dir / "embeddings.npz") as npz:
        embeddings = {k: npz[k] for k in npz.files}
    summary30 = pd.read_csv(feat_dir / "summary30.csv").to_numpy()
    views = build_views(embeddings, summary30, CHANNELS)
    if args.views:
        views = {k: v for k, v in views.items() if k in args.views}
    deep_views = [v for v in views if v != "summary30"]
    grids = {m: models.GRIDS[m] for m in args.models}
    if args.quick:
        grids = {m: g[::max(1, len(g) // 2)][:2] for m, g in grids.items()}
    y = meta.y.to_numpy()
    objects = meta.object_id.to_numpy()
    classes = meta["class"].to_numpy()
    basenames = meta.basename.to_numpy()
    print(f"{len(y)} scans, {y.sum()} threats, views {list(views)}", flush=True)

    jobs = [(p, s) for p in args.protocols for s in args.seeds]
    tags = Parallel(n_jobs=min(args.jobs, len(jobs)), verbose=0)(
        delayed(run_job)(p, s, views, y, objects, classes, basenames, deep_views, grids, args.out) for p, s in jobs)
    record = dict(stage="paper_pipeline", code_version=os.environ.get("AIRSEC_CODE_VERSION", "local"),
                  config=dict(vars(args), out=str(args.out), features=str(feat_dir)),
                  grids={m: g for m, g in grids.items()}, views={k: list(v[0].shape) for k, v in views.items()},
                  runs=tags, python=platform.python_version(), cpus=os.cpu_count(), libraries=library_versions(),
                  total_seconds=round(time.time() - started, 1))
    (args.out / "paper_pipeline.json").write_text(json.dumps(record, indent=2, default=str))


if __name__ == "__main__":
    main()
