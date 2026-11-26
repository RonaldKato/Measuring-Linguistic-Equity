#!/usr/bin/env python3
"""Run the full linguistic-equity audit.

    python run_audit.py --data Maternal_Multlingual_Dataset_Uganda_2026.xls --out outputs
"""
import argparse
from equity_audit.config import Config
from equity_audit.pipeline import run

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="row-aligned master sheet (.xls, .xlsx or .csv)")
    ap.add_argument("--out", default="outputs", help="output directory")
    ap.add_argument("--seeds", type=int, default=5, help="number of random splits")
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args()
    run(a.data, a.out, Config(seeds=list(range(a.seeds))), make_figures=not a.no_figures)
