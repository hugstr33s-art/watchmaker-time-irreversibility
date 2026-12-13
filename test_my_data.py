#!/usr/bin/env python3
"""
CLI Runner for Watchmaker v5.3 Standalone 26-Gear + Tri-Radar Core + GraphRadar v3.4:
  python3 test_my_data.py your_data.csv --block 180 --skip-header 1

Automatically handles missing NaN/Inf gaps using strictly T-even
symmetric_gap_bridge (never forward-fill), and lifts 1D scalar streams
via the exact T-even 4-scale RG tower.
"""

import argparse
import os
import numpy as np

import gap_clock_tools as gct
import watchmaker_v53_core as core


def main():
    ap = argparse.ArgumentParser(description="Run Watchmaker v5.3 Standalone 26-Gear + Tri-Radar Core on a CSV/TSV/NPY.")
    ap.add_argument("path", help="Path to CSV, TSV, or .npy file (rows=time, cols=T-even observables)")
    ap.add_argument("--block", type=int, default=180, help="Block length T per chunk (default: 180)")
    ap.add_argument("--skip-header", type=int, default=0, help="Header rows to skip in CSV/TSV (default: 0)")
    ap.add_argument("--delimiter", type=str, default=",", help="CSV delimiter (default: ',')")
    ap.add_argument("--control", action="store_true", help="Mark dataset as a reversible control")
    args = ap.parse_args()

    if args.path.endswith(".npy"):
        X = np.load(args.path).astype(np.float64)
    else:
        X = np.genfromtxt(args.path, delimiter=args.delimiter, skip_header=args.skip_header, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]

    X_clean, gh = gct.symmetric_gap_bridge(X)
    if gh["missing_cells"] > 0:
        print(f"  [GapBridge] Bridged {gh['missing_cells']} NaN/Inf cells ({gh['missing_pct']:.2f}%) with exact T-even bridge.")

    n_blocks = len(X_clean) // args.block
    if n_blocks < 4:
        raise ValueError(f"Need at least 4 blocks of length {args.block}; file has {len(X_clean)} rows.")
    blocks = [X_clean[i * args.block : (i + 1) * args.block] for i in range(n_blocks)]
    core.watchmaker_v53_core_audit(os.path.basename(args.path), blocks, is_control=args.control)


if __name__ == "__main__":
    main()
