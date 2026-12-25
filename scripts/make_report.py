"""Rebuild every table (results/tables/) and figure (figures/) from the stored runs and predictions.

Paper
    Fuad Mahmud, Badruddowza, Md Shohail Uddin Sarker, Abdullah Al Mamun,
    Md Khorshed Alam, Md Tarek Hasan, Mashaeikh Zaman Md. Eftakhar Choudhury and
    Jannatul Ferdous Shorna, "Advancements in Airline Security: Evaluating Machine
    Learning Models for Threat Detection", The American Journal of Engineering and
    Technology (ISSN 2689-0984), vol. 6, no. 10, pp. 86-99, 2024.
    https://doi.org/10.37547/tajet/Volume06Issue10-10
Paper sections
    Table 1 (p. 94) and Chart 1 (p. 95): rebuilds their re-run counterparts.
    Needs no dataset and no model training.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from airsec.figures import build_figures
from airsec.report import build_tables

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--figures", type=Path, default=Path("figures"))
    args = ap.parse_args()
    frames = build_tables(args.results)
    paths = build_figures(args.results, args.figures, frames)
    print(f"{len(list((args.results / 'tables').glob('*.csv')))} tables in {args.results / 'tables'}, "
          f"{len(paths)} figures in {args.figures}")
