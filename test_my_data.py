#!/usr/bin/env python3
"""
CLI Runner for Watchmaker v9.2 (God's Clock Edition) — Whole-Clock Operation Only:
  # Multi-block full-clock audit (29 Pure Gears / SN_Inv_96 + Quad-Radar + 6-Regime Phase Compass + v9.2 Pillars):
  python3 test_my_data.py your_data.csv --block 180 --skip-header 1

  # Single-recording Zero-RNG Blind Event Horizon Scanner + v9.2 Timeline Compass:
  python3 test_my_data.py your_data.csv --horizon --win 200 --step 40 --skip-header 1
"""
# [auto-path-guard]
import os as _os, sys as _sys
_p = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), 'legacy'))
if _p not in _sys.path: _sys.path.insert(0, _p)

import argparse
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

try:
    import watchmaker_v92_core as core
    CORE_VER = "v9.2 (God's Clock Edition)"
except ImportError:
    try:
        import watchmaker_v80_core as core
        CORE_VER = "v8.0.0 (Triad Meridian Edition)"
    except ImportError:
        import watchmaker_v60_core as core
        CORE_VER = "v6.0"
import gap_clock_tools as gct


def _print_v9_summary(blocks: list):
    """Print v9.2 Face 7 & Pillars 8-12 + Timeline Compass summary across blocks."""
    if not hasattr(core, "probe_timeline_compass_v90"):
        return
    tl = [core.probe_timeline_compass_v90(b)["timeline_arrow"] for b in blocks]
    ch = [core.probe_spectral_chirp_v90(b)["spec_chirp"] for b in blocks]
    rl = [core.probe_recurrence_lyapunov_v90(b)["rec_lyap"] for b in blocks]
    bp = [core.probe_resonant_bispectrum_v90(b)["bisp_im"] for b in blocks]
    cs = [core.probe_cross_scale_cascade_v81(b)["cs_local"] for b in blocks]
    print(f"  [Watchmaker {CORE_VER} — Pillars 6–11 & Timeline Compass]")
    print(
        f"    Timeline (TL)   : median={np.median(tl):+.4f} (min={np.min(tl):+.4f}, max={np.max(tl):+.4f})\n"
        f"    Spectral Chirp  : median={np.median(ch):+.4f} (min={np.min(ch):+.4f}, max={np.max(ch):+.4f})\n"
        f"    Face7 RecLyap   : median={np.median(rl):+.4f} | Pillar9 BispIm: median={np.median(bp):+.4f} | Pillar6 Cascade: median={np.median(cs):+.4f}"
    )
    if blocks[0].shape[1] >= 2 and hasattr(core, "probe_isotropic_kpz_v88"):
        kpz = [core.probe_isotropic_kpz_v88(b)["iso_kpz_flux"] for b in blocks]
        print(f"    Pillar8 Iso-KPZ : median={np.median(kpz):+.4f}")


def main():
    ap = argparse.ArgumentParser(
        description=f"Run Watchmaker {CORE_VER} whole-clock audit or Event Horizon Scanner on a CSV/TSV/NPY."
    )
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
        res = core.scan_event_horizon(X_clean, win=args.win, step=args.step, verbose=True)
        if hasattr(core, "probe_timeline_compass_v90") and len(X_clean) >= args.win:
            c_idx = int(round(res["peak_center_t"]))
            lo = max(0, min(len(X_clean) - args.win, c_idx - args.win // 2))
            peak_win = X_clean[lo : lo + args.win]
            tl = core.probe_timeline_compass_v90(peak_win)["timeline_arrow"]
            ch = core.probe_spectral_chirp_v90(peak_win)["spec_chirp"]
            rl = core.probe_recurrence_lyapunov_v90(peak_win)["rec_lyap"]
            print(f"  [v9.2 Peak-Window Compass @ t={res['peak_center_t']:.1f}] TL={tl:+.4f} | Chrp11={ch:+.4f} | Face7_RecLyap={rl:+.4f}")
        return

    n_blocks = len(X_clean) // args.block
    if n_blocks < 4:
        raise ValueError(f"Need at least 4 blocks of length {args.block}; file has {len(X_clean)} rows (or use --horizon).")
    blocks = [X_clean[i * args.block : (i + 1) * args.block] for i in range(n_blocks)]
    core.watchmaker_v60_core_audit(os.path.basename(args.path), blocks, is_control=args.control)
    _print_v9_summary(blocks)


if __name__ == "__main__":
    main()
