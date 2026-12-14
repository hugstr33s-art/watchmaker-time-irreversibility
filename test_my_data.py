#!/usr/bin/env python3
"""
CLI Runner for Watchmaker v8.0.0 (Triad Meridian Edition) — Whole-Clock Operation Only:
  # Multi-block full-clock audit (29 Pure Gears / SN_Inv_96 + Quad-Radar + 6-Regime Phase Compass):
  python3 test_my_data.py your_data.csv --block 180 --skip-header 1

  # Single-recording Zero-RNG Blind Event Horizon Scanner (pinpoints WHEN time's arrow ignites):
  python3 test_my_data.py your_data.csv --horizon --win 200 --step 40 --skip-header 1
"""

import argparse
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

try:
    import watchmaker_v80_core as core
except ImportError:
    import watchmaker_v60_core as core
import gap_clock_tools as gct


def main():
    ap = argparse.ArgumentParser(description="Run Watchmaker v8.0.0 (Triad Meridian Edition) whole-clock audit or 6-Face Temporal & Spatial Event Horizon Scanner on a CSV/TSV/NPY.")
    ap.add_argument("path", help="Path to CSV, TSV, or .npy file (rows=time, cols=T-even observables)")
    ap.add_argument("--block", type=int, default=180, help="Block length T per chunk for multi-block audit (default: 180)")
    ap.add_argument("--horizon", action="store_true", help="Run Zero-RNG Blind Event Horizon Scanner on a single recording")
    ap.add_argument("--win", type=int, default=200, help="Sliding window length for --horizon mode (default: 200)")
    ap.add_argument("--step", type=int, default=40, help="Sliding step for --horizon mode (default: 40)")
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

    if args.horizon:
        core.scan_event_horizon(X_clean, win=args.win, step=args.step, verbose=True)
        return

    n_blocks = len(X_clean) // args.block
    if n_blocks < 4:
        raise ValueError(f"Need at least 4 blocks of length {args.block}; file has {len(X_clean)} rows (or use --horizon).")
    blocks = [X_clean[i * args.block : (i + 1) * args.block] for i in range(n_blocks)]
    core.watchmaker_v60_core_audit(os.path.basename(args.path), blocks, is_control=args.control)


if __name__ == "__main__":
    main()
