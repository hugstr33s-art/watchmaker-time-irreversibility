#!/usr/bin/env python3
"""
prove_it_nasa_battery_v80.py — One-Command NASA Ames Li-Ion Battery Self-Proof (Watchmaker v8.0.0)

Evaluates Watchmaker v8.0.0 ("Triad Meridian Edition") on NASA Ames Prognostics Li-Ion
discharge cycles (B0005, B0006, B0007, B0018) using ONLY normalized 160-point (V, I, T)
waveforms—100% blind to capacity and discharge duration—verified against same-window
independent-phase spectral clones.

Usage:
    python3 benchmarks/prove_it_nasa_battery_v80.py --data-dir /path/to/nasa_mat_files
"""
# [auto-path-guard]
import os as _os, sys as _sys
_p = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
if _p not in _sys.path: _sys.path.insert(0, _p)
_p = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../legacy'))
if _p not in _sys.path: _sys.path.insert(0, _p)
import argparse
import os
import sys
import time
import numpy as np
from scipy.io import loadmat
from scipy.stats import spearmanr, mannwhitneyu

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import watchmaker_v80_core as wm


def auroc(neg, pos):
    u = mannwhitneyu(pos, neg, alternative="two-sided")
    return float(u.statistic / (len(pos) * len(neg)))


def indep_phase_clone(X: np.ndarray, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    X2 = wm.ensure_2d_teven(X)
    T, N = X2.shape
    out = np.zeros_like(X2)
    for j in range(N):
        F = np.fft.rfft(X2[:, j])
        ph = rng.uniform(0.0, 2.0 * np.pi, size=len(F))
        ph[0] = 0.0
        if T % 2 == 0:
            ph[-1] = 0.0
        out[:, j] = np.fft.irfft(F * np.exp(1j * ph), n=T)
    return out


def load_cell(mat_path: str, cell: str):
    mat = loadmat(mat_path, simplify_cells=True)
    trajs, caps = [], []
    for c in mat[cell]["cycle"]:
        if c["type"] != "discharge":
            continue
        d = c["data"]
        V = np.asarray(d["Voltage_measured"], dtype=np.float64).ravel()
        I = np.asarray(d["Current_measured"], dtype=np.float64).ravel()
        T = np.asarray(d["Temperature_measured"], dtype=np.float64).ravel()
        cap = float(np.asarray(d["Capacity"]).ravel()[0])
        if len(V) < 80 or not np.isfinite(cap):
            continue
        X = np.column_stack([V, I, T])
        if np.all(np.isfinite(X)):
            t_old = np.linspace(0.0, 1.0, len(X))
            t_new = np.linspace(0.0, 1.0, 160)
            trajs.append(np.column_stack([np.interp(t_new, t_old, X[:, j]) for j in range(3)]))
            caps.append(cap)
    return trajs, np.array(caps, dtype=np.float64)


def main():
    ap = argparse.ArgumentParser(description="Watchmaker v8.0.0 NASA Ames Li-Ion Battery Self-Proof")
    ap.add_argument("--data-dir", type=str, required=True, help="Directory containing B0005.mat, B0006.mat, B0007.mat, B0018.mat")
    args = ap.parse_args()

    t0 = time.time()
    print("=" * 92)
    print("WATCHMAKER v8.0.0 — NASA AMES LI-ION BATTERY SELF-PROOF (BLIND TO CAPACITY & DURATION)")
    print("=" * 92)
    for cell in ("B0005", "B0006", "B0007", "B0018"):
        fp = os.path.join(args.data_dir, f"{cell}.mat")
        if not os.path.exists(fp):
            print(f"  {cell}: skipped ({fp} not found)")
            continue
        trajs, caps = load_cell(fp, cell)
        base, query, q_caps = trajs[15:20], trajs[20:], caps[20:]
        deg = caps[0] - q_caps
        eol_mask = q_caps <= 0.70 * caps[0]
        early_mask = q_caps > 0.85 * caps[0]
        if eol_mask.sum() < 5:
            eol_mask = q_caps <= np.percentile(q_caps, 25)
            early_mask = q_caps >= np.percentile(q_caps, 75)

        Db = np.array([wm.eval_sym104_v60(x) for x in base])
        Dq = np.array([wm.eval_sym104_v60(x) for x in query])
        dist = wm.whole_clock_state_distance(Db, Dq, base_recordings=base, query_recordings=query)

        cb = [indep_phase_clone(x, seed=10 + i) for i, x in enumerate(base)]
        cq = [indep_phase_clone(x, seed=1000 + i) for i, x in enumerate(query)]
        cdist = wm.whole_clock_state_distance(
            np.array([wm.eval_sym104_v60(x) for x in cb]),
            np.array([wm.eval_sym104_v60(x) for x in cq]),
            base_recordings=cb, query_recordings=cq,
        )

        r_coh, _ = spearmanr(deg, dist["face6_coh_l4"])
        au_coh = auroc(dist["face6_coh_l4"][early_mask], dist["face6_coh_l4"][eol_mask])
        r_fa, _ = spearmanr(deg, dist["face6_flow_align"])
        au_fa = auroc(dist["face6_flow_align"][early_mask], dist["face6_flow_align"][eol_mask])
        cr_fa, _ = spearmanr(deg, cdist["face6_flow_align"])
        cau_fa = auroc(cdist["face6_flow_align"][early_mask], cdist["face6_flow_align"][eol_mask])
        print(
            f"  {cell} (n={len(query):3d}) | F6_coh_l4: r={r_coh:+.3f}, EOL_AUC={au_coh:.3f} | "
            f"F6_flow_align: r={r_fa:+.3f}, drop_AUC={1-au_fa:.3f} (Clone r={cr_fa:+.3f}, AUC={cau_fa:.3f})"
        )
    print(f"\nDone in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
