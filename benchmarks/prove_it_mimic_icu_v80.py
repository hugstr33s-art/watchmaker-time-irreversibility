#!/usr/bin/env python3
"""
prove_it_mimic_icu_v80.py — One-Command MIMIC ICU 25 Hz Hypotension Self-Proof (Watchmaker v8.0.0)

Downloads 10-minute normotensive and acute hypotensive waveform segments from PhysioNet MIMICDB
(patients 037, 041, 218), reads multi-rate WFDB 212x4 streams with wfdb, symmetrically averages to
25 Hz (ABP + ECG [+ RESP]), and evaluates Watchmaker v8.0.0 ("Triad Meridian Edition") against
same-window independent-phase spectral clones.

Requires: pip install wfdb
Usage:
    python3 benchmarks/prove_it_mimic_icu_v80.py
"""
# [auto-path-guard]
import os as _os, sys as _sys
_p = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
if _p not in _sys.path: _sys.path.insert(0, _p)
_p = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../legacy'))
if _p not in _sys.path: _sys.path.insert(0, _p)
import os
import sys
import tempfile
import time
import urllib.request
import numpy as np
from scipy.stats import mannwhitneyu

try:
    import wfdb
except ImportError:
    raise SystemExit("Please install wfdb first: pip install wfdb")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import watchmaker_v80_core as wm
from gap_clock_tools import symmetric_gap_bridge

UA = "Watchmaker-v8.0-Repro/1.0 (https://github.com/hugstr33s-art/watchmaker-time-irreversibility)"


def auroc(neg, pos):
    u = mannwhitneyu(pos, neg, alternative="two-sided")
    return float(u.statistic / (len(pos) * len(neg))), float(u.pvalue)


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


def dl(cache_dir: str, pid: str, fn: str) -> str:
    pdir = os.path.join(cache_dir, pid)
    os.makedirs(pdir, exist_ok=True)
    lp = os.path.join(pdir, fn)
    if not os.path.exists(lp):
        url = f"https://physionet.org/files/mimicdb/1.0.0/{pid}/{fn}"
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=30) as r:
            with open(lp, "wb") as f:
                f.write(r.read())
    return lp


def load_seg_25hz(cache_dir: str, pid: str, seg: str):
    dl(cache_dir, pid, f"{seg}.hea")
    dl(cache_dir, pid, f"{seg}.dat")
    rec = wfdb.rdrecord(os.path.join(cache_dir, pid, seg), smooth_frames=True)
    sig = rec.p_signal.astype(np.float64)
    names = [s.upper() for s in rec.sig_name]
    want = []
    for key in ("ABP", "II", "V", "MCL1", "I", "RESP"):
        for i, nm in enumerate(names):
            if nm == key and i not in want:
                want.append(i)
                break
    X = sig[:, want[:3]]
    if not np.all(np.isfinite(X)):
        X, _ = symmetric_gap_bridge(X)
    fac = max(1, int(round(float(rec.fs) / 25.0)))
    n = (len(X) // fac) * fac
    return X[:n].reshape(-1, fac, X.shape[1]).mean(axis=1), [names[i] for i in want[:3]]


def main():
    t0 = time.time()
    cache_dir = os.path.join(tempfile.gettempdir(), "watchmaker_mimic_cache")
    print("=" * 92)
    print("WATCHMAKER v8.0.0 — PHYSIONET MIMICDB 25 Hz ICU HYPOTENSION SELF-PROOF (ZERO TRAINING)")
    print("=" * 92, flush=True)

    metrics = ["face6_breath_bulk", "face6_spatial_coh", "face6_spatial_innov", "face6_flow_align"]
    agg = {k: {"neg": [], "pos": []} for k in metrics}
    cagg = {k: {"neg": [], "pos": []} for k in metrics}

    for pid in ("037", "041", "218"):
        hea_p = dl(cache_dir, pid, f"{pid}.hea")
        dl(cache_dir, pid, f"{pid}n.hea")
        dl(cache_dir, pid, f"{pid}n.dat")
        segs = [ln.split()[0] for ln in open(hea_p).read().strip().splitlines()[1:] if len(ln.split()) >= 2 and ln.split()[0] != "~"]
        nrec = wfdb.rdrecord(os.path.join(cache_dir, pid, f"{pid}n"))
        map_sig = nrec.p_signal[:, [s.upper() for s in nrec.sig_name].index("ABPMEAN")].astype(np.float64)
        nfs = float(nrec.fs)
        seg_maps = []
        for si in range(min(80, len(segs))):
            chunk = map_sig[int(si * 600 * nfs) : int((si + 1) * 600 * nfs)]
            v = chunk[np.isfinite(chunk) & (chunk >= 25.0) & (chunk <= 180.0)]
            seg_maps.append(float(np.median(v)) if len(v) >= 200 else np.nan)
        seg_maps = np.array(seg_maps)
        ni = np.where((seg_maps >= 72.0) & (seg_maps <= 115.0))[0]
        hi = np.where((seg_maps >= 35.0) & (seg_maps <= 62.0))[0]

        nw, hw = [], []
        for si in (ni[0], ni[len(ni) // 2]):
            X25, ch = load_seg_25hz(cache_dir, pid, segs[si])
            for w in range(6):
                sw = X25[w * 1500 : w * 1500 + 750]
                if len(sw) == 750 and np.all(np.std(sw, axis=0) > 1e-6):
                    nw.append(sw)
        for si in ([hi[0]] if len(hi) == 1 else [hi[0], hi[-1]]):
            X25, _ = load_seg_25hz(cache_dir, pid, segs[si])
            for w in range(6):
                sw = X25[w * 1500 : w * 1500 + 750]
                if len(sw) == 750 and np.all(np.std(sw, axis=0) > 1e-6):
                    hw.append(sw)

        base, qc, qh = nw[:4], nw[4:], hw[:8]
        Db = np.array([wm.eval_sym104_v60(x) for x in base])
        rc = wm.whole_clock_state_distance(Db, np.array([wm.eval_sym104_v60(x) for x in qc]), base_recordings=base, query_recordings=qc)
        rh = wm.whole_clock_state_distance(Db, np.array([wm.eval_sym104_v60(x) for x in qh]), base_recordings=base, query_recordings=qh)

        cb = [indep_phase_clone(x, seed=100 + i) for i, x in enumerate(base)]
        cc = [indep_phase_clone(x, seed=200 + i) for i, x in enumerate(qc)]
        ch_ = [indep_phase_clone(x, seed=300 + i) for i, x in enumerate(qh)]
        crc = wm.whole_clock_state_distance(np.array([wm.eval_sym104_v60(x) for x in cb]), np.array([wm.eval_sym104_v60(x) for x in cc]), base_recordings=cb, query_recordings=cc)
        crh = wm.whole_clock_state_distance(np.array([wm.eval_sym104_v60(x) for x in cb]), np.array([wm.eval_sym104_v60(x) for x in ch_]), base_recordings=cb, query_recordings=ch_)

        for k in metrics:
            agg[k]["neg"].extend(rc[k].tolist()); agg[k]["pos"].extend(rh[k].tolist())
            cagg[k]["neg"].extend(crc[k].tolist()); cagg[k]["pos"].extend(crh[k].tolist())
        au_br, _ = auroc(rc["face6_breath_bulk"], rh["face6_breath_bulk"])
        au_fa, _ = auroc(rc["face6_flow_align"], rh["face6_flow_align"])
        print(f"  MIMIC {pid} ({'+'.join(ch)}) | F6_breath_drop={1-au_br:.3f} | F6_flow_drop={1-au_fa:.3f} [{time.time()-t0:.1f}s]", flush=True)

    print("\n  --- Pooled (3 ICU patients: 037, 041, 218 @ 25 Hz) ---")
    for k in metrics:
        au, pv = auroc(agg[k]["neg"], agg[k]["pos"])
        cau, _ = auroc(cagg[k]["neg"], cagg[k]["pos"])
        if k in ("face6_breath_bulk", "face6_flow_align"):
            print(f"    {k:22s}: Drop-AUROC={1-au:.3f} (p={pv:.2e}) | Clone={1-cau:.3f}")
        else:
            print(f"    {k:22s}: Rise-AUROC={au:.3f} (p={pv:.2e}) | Clone={cau:.3f}")
    print(f"\nDone in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
