"""Stage 1: frozen CNN features of the COMPASS-XP X-rays in data/compass-xp/ (GPU recommended).

Paper
    Fuad Mahmud, Badruddowza, Md Shohail Uddin Sarker, Abdullah Al Mamun,
    Md Khorshed Alam, Md Tarek Hasan, Mashaeikh Zaman Md. Eftakhar Choudhury and
    Jannatul Ferdous Shorna, "Advancements in Airline Security: Evaluating Machine
    Learning Models for Threat Detection", The American Journal of Engineering and
    Technology (ISSN 2689-0984), vol. 6, no. 10, pp. 86-99, 2024.
    https://doi.org/10.37547/tajet/Volume06Issue10-10
Paper sections
    Data Collection (pp. 88-89): builds the 30-feature inputs from COMPASS-XP
    (src/airsec/data.py, embed.py, handcrafted.py).
"""
import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from airsec import data, embed, handcrafted
from airsec.config import CHANNELS, FEATURE_SETS

KAGGLE = Path("/kaggle/working").exists()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/compass-xp"),
                    help="folder with meta.txt and the five X-ray folders (README.md, Data availability)")
    ap.add_argument("--out", type=Path, default=Path("/kaggle/working/features" if KAGGLE else "features"))
    ap.add_argument("--limit", type=int, help="first N labelled scans only (probe runs)")
    ap.add_argument("--feature-sets", nargs="+", default=list(FEATURE_SETS), choices=list(FEATURE_SETS))
    ap.add_argument("--workers", type=int, default=4, help="image decoding workers")
    args = ap.parse_args()
    import torch
    started = time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device {device} {torch.cuda.get_device_name(0) if device == 'cuda' else ''}", flush=True)

    meta = data.load_meta(args.data / "meta.txt")
    if args.limit:
        meta = meta.iloc[:args.limit].reset_index(drop=True)
    else:
        data.check_counts(meta)
    meta_sha256, images_sha256 = data.sha256_of(args.data, meta.basename)
    if not args.limit:
        data.check_sha256(meta_sha256, images_sha256)
    dataset = dict(doi=data.DOI, version=data.VERSION, licence="CC BY 4.0", labelled_scans=len(meta),
                   meta_sha256=meta_sha256, images_sha256=images_sha256)
    print(json.dumps(dataset), flush=True)
    meta.to_csv(args.out / "meta.csv", index=False)

    info = {c: embed.image_info([args.data / c / f"{b}.png" for b in meta.basename]) for c in CHANNELS}
    print(json.dumps(info), flush=True)

    timings, arrays = {}, {}
    for name in args.feature_sets:
        arch, height, width, pool, flips, batch = FEATURE_SETS[name]
        try:
            backbone = embed.Backbone(arch, device, height, width, pool)
        except Exception as exc:
            print(f"skipping {name}: {exc}", flush=True)
            continue
        for channel in CHANNELS:
            t0 = time.time()
            paths = [args.data / channel / f"{b}.png" for b in meta.basename]
            arrays[f"{name}/{channel}"] = embed.embed_paths(paths, backbone, batch, args.workers, flips)
            timings[f"{name}/{channel}"] = round(time.time() - t0, 1)
            print(f"{name}/{channel} {arrays[f'{name}/{channel}'].shape} {timings[f'{name}/{channel}']}s", flush=True)
        del backbone
        torch.cuda.empty_cache() if device == "cuda" else None
    for key, arr in arrays.items():
        if not np.isfinite(arr).all():
            raise RuntimeError(f"non-finite features in {key}")
    np.savez_compressed(args.out / "embeddings.npz", **{k: v.astype(np.float16) for k, v in arrays.items()})

    t0 = time.time()
    summary = handcrafted.table([args.data / "Density" / f"{b}.png" for b in meta.basename])
    summary.to_csv(args.out / "summary30.csv", index=False)
    timings["summary30"] = round(time.time() - t0, 1)

    record = dict(stage="extract_features", code_version=os.environ.get("AIRSEC_CODE_VERSION", "local"),
                  config=vars(args) | dict(data=str(args.data), out=str(args.out)),
                  device=device, torch=torch.__version__, python=platform.python_version(),
                  dataset=dataset, scans=len(meta), positives=int(meta.y.sum()),
                  objects=int(meta.object_id.nunique()), classes=int(meta["class"].nunique()),
                  image_info=info, shapes={k: list(v.shape) for k, v in arrays.items()},
                  seconds=timings, total_seconds=round(time.time() - started, 1))
    (args.out / "extract_features.json").write_text(json.dumps(record, indent=2, default=str))
    print("done", record["total_seconds"], "s", flush=True)


if __name__ == "__main__":
    main()
