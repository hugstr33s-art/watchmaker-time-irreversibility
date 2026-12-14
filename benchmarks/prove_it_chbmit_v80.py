#!/usr/bin/env python3
"""
prove_it_chbmit_v80.py — One-Command Public Pediatric Epilepsy Self-Proof (Watchmaker v8.0.0)

Streams exact 10-second byte ranges directly from PhysioNet CHB-MIT (no full EDF downloads!),
runs the complete Watchmaker v8.0.0 ("Triad Meridian Edition") clock with ZERO training and
ZERO patient-specific tuning, and verifies both temporal Face-6 breakout (`face6_coh_l4`,
`face6_coh_breakout_ratio`) and directed cortical flow fracture (`face6_flow_align`) against
same-window independent-phase spectral clones.

Usage:
    python3 benchmarks/prove_it_chbmit_v80.py            # fast 3-patient check (~60s)
    python3 benchmarks/prove_it_chbmit_v80.py --all      # full 10-patient cohort (~4.5 min)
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
import urllib.request
import numpy as np
from scipy.stats import mannwhitneyu

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import watchmaker_v80_core as wm

UA = "Watchmaker-v8.0-Repro/1.0 (https://github.com/hugstr33s-art/watchmaker-time-irreversibility)"


def auroc(neg, pos):
    neg = np.asarray(neg, dtype=np.float64)
    pos = np.asarray(pos, dtype=np.float64)
    neg, pos = neg[np.isfinite(neg)], pos[np.isfinite(pos)]
    if len(neg) < 2 or len(pos) < 2:
        return float("nan"), float("nan")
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


class RemoteEDF:
    """Minimal zero-dependency HTTP Range EDF streamer for PhysioNet CHB-MIT."""

    def __init__(self, pid: str, fname: str):
        self.url = f"https://physionet.org/files/chbmit/1.0.0/{pid}/{fname}"
        req = urllib.request.Request(self.url, headers={"User-Agent": UA, "Range": "bytes=0-255"})
        with urllib.request.urlopen(req, timeout=30) as r:
            self.final_url = r.geturl()
            hdr = r.read(256)
        self.n_bytes_hdr = int(hdr[184:192].decode("ascii").strip())
        self.n_records = int(hdr[236:244].decode("ascii").strip())
        self.rec_dur = float(hdr[244:252].decode("ascii").strip())
        self.ns = int(hdr[252:256].decode("ascii").strip())
        sh = self._fetch_range(256, 256 + self.ns * 256 - 1)

        def _f(off, w):
            return [sh[off + i * w : off + (i + 1) * w].decode("ascii", errors="ignore").strip() for i in range(self.ns)]

        self.labels = _f(0, 16)
        self.pmin = np.array([float(x) for x in _f(self.ns * (16 + 80 + 8), 8)])
        self.pmax = np.array([float(x) for x in _f(self.ns * (16 + 80 + 8 + 8), 8)])
        self.dmin = np.array([float(x) for x in _f(self.ns * (16 + 80 + 8 + 16), 8)])
        self.dmax = np.array([float(x) for x in _f(self.ns * (16 + 80 + 8 + 24), 8)])
        self.n_samp = np.array([int(x) for x in _f(self.ns * (16 + 80 + 8 + 32 + 80), 8)])
        self.gains = (self.pmax - self.pmin) / (self.dmax - self.dmin + 1e-12)
        self.offsets = self.pmin - self.gains * self.dmin
        self.rec_samples_total = int(np.sum(self.n_samp))
        self.rec_bytes = self.rec_samples_total * 2
        self.ch_offsets = np.cumsum(np.concatenate([[0], self.n_samp]))
        self.dur_total = self.n_records * self.rec_dur
        real_eeg = [i for i, lbl in enumerate(self.labels) if "-" in lbl and lbl.strip() != "-" and self.n_samp[i] >= 256]
        step_c = max(1, len(real_eeg) // 6)
        self.ch_idxs = tuple(real_eeg[::step_c][:6])

    def _fetch_range(self, b0: int, b1: int) -> bytes:
        for attempt in range(4):
            try:
                req = urllib.request.Request(self.final_url, headers={"User-Agent": UA, "Range": f"bytes={b0}-{b1}"})
                with urllib.request.urlopen(req, timeout=30) as r:
                    return r.read()
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(0.8 * (attempt + 1))

    def read_window(self, start_sec: int, dur_sec: int = 10):
        r0 = int(start_sec / self.rec_dur)
        n_rec = int(np.ceil(dur_sec / self.rec_dur))
        if r0 < 0 or r0 + n_rec > self.n_records:
            return None
        b0 = self.n_bytes_hdr + r0 * self.rec_bytes
        buf = self._fetch_range(b0, b0 + n_rec * self.rec_bytes - 1)
        if len(buf) < n_rec * self.rec_bytes:
            return None
        raw = np.frombuffer(buf[: n_rec * self.rec_bytes], dtype="<i2").reshape(n_rec, self.rec_samples_total)
        cols = []
        for ci in self.ch_idxs:
            seg = raw[:, self.ch_offsets[ci] : self.ch_offsets[ci + 1]].reshape(-1).astype(np.float64)
            v = seg * self.gains[ci] + self.offsets[ci]
            if np.std(v) > 1e-8 and np.all(np.isfinite(v)):
                cols.append(v)
        if len(cols) < 4:
            return None
        X = np.column_stack(cols[:6])
        n4 = (len(X) // 4) * 4
        return X[:n4].reshape(-1, 4, X.shape[1]).mean(axis=1)


ALL_CASES = [
    ("chb01", "chb01_01.edf", "chb01_03.edf", 2996),
    ("chb02", "chb02_01.edf", "chb02_19.edf", 3369),
    ("chb03", "chb03_07.edf", "chb03_35.edf", 2592),
    ("chb05", "chb05_01.edf", "chb05_17.edf", 2451),
    ("chb06", "chb06_02.edf", "chb06_09.edf", 12500),
    ("chb07", "chb07_01.edf", "chb07_19.edf", 13688),
    ("chb08", "chb08_03.edf", "chb08_11.edf", 2988),
    ("chb09", "chb09_01.edf", "chb09_06.edf", 12231),
    ("chb10", "chb10_01.edf", "chb10_20.edf", 6888),
    ("chb14", "chb14_01.edf", "chb14_17.edf", 3239),
]


def main():
    ap = argparse.ArgumentParser(description="Watchmaker v8.0.0 CHB-MIT Pediatric Epilepsy Self-Proof")
    ap.add_argument("--all", action="store_true", help="Run all 10 patients (default: fast 3-patient check)")
    args = ap.parse_args()
    cases = ALL_CASES if args.all else ALL_CASES[:3]

    t0 = time.time()
    print("=" * 92)
    print(f"WATCHMAKER v8.0.0 — CHB-MIT PEDIATRIC EPILEPSY SELF-PROOF ({len(cases)} PATIENTS, ZERO TRAINING)")
    print("=" * 92, flush=True)

    metrics = ["arcsinh_shift", "face6_coh_l4", "face6_coh_breakout_ratio", "face6_flow_align"]
    neg = {k: [] for k in metrics}
    pos = {k: [] for k in metrics}
    cneg = {k: [] for k in metrics}
    cpos = {k: [] for k in metrics}

    for idx_p, (pid, calm_fn, seiz_fn, s_start) in enumerate(cases):
        edf_c = RemoteEDF(pid, calm_fn)
        edf_s = RemoteEDF(pid, seiz_fn)
        cA_t = np.linspace(300, min(900, int(edf_c.dur_total) - 1200), 5).astype(int)
        cB_t = np.linspace(min(1500, int(edf_c.dur_total) - 800), min(2400, int(edf_c.dur_total) - 30), 8).astype(int)
        calm_A = [w for t in cA_t if (w := edf_c.read_window(int(t), 10)) is not None]
        calm_B = [w for t in cB_t if (w := edf_c.read_window(int(t), 10)) is not None]
        pre_X = [w for m in (10, 8, 6, 5, 4, 3, 2, 1) if s_start - m * 60 >= 60 and (w := edf_s.read_window(int(s_start - m * 60), 10)) is not None]

        AD = np.array([wm.eval_sym104_v60(x) for x in calm_A])
        BD = np.array([wm.eval_sym104_v60(x) for x in calm_B])
        PD = np.array([wm.eval_sym104_v60(x) for x in pre_X])
        rb = wm.whole_clock_state_distance(AD, BD, base_recordings=calm_A, query_recordings=calm_B)
        rp = wm.whole_clock_state_distance(AD, PD, base_recordings=calm_A, query_recordings=pre_X)

        ca = [indep_phase_clone(x, seed=idx_p * 100 + i) for i, x in enumerate(calm_A)]
        cb = [indep_phase_clone(x, seed=idx_p * 100 + 20 + i) for i, x in enumerate(calm_B)]
        cp = [indep_phase_clone(x, seed=idx_p * 100 + 50 + i) for i, x in enumerate(pre_X)]
        crb = wm.whole_clock_state_distance(np.array([wm.eval_sym104_v60(x) for x in ca]), np.array([wm.eval_sym104_v60(x) for x in cb]), base_recordings=ca, query_recordings=cb)
        crp = wm.whole_clock_state_distance(np.array([wm.eval_sym104_v60(x) for x in ca]), np.array([wm.eval_sym104_v60(x) for x in cp]), base_recordings=ca, query_recordings=cp)

        for k in metrics:
            neg[k].extend(rb[k].tolist()); pos[k].extend(rp[k].tolist())
            cneg[k].extend(crb[k].tolist()); cpos[k].extend(crp[k].tolist())

        au_c, _ = auroc(rb["face6_coh_l4"], rp["face6_coh_l4"])
        au_cb, _ = auroc(rb["face6_coh_breakout_ratio"], rp["face6_coh_breakout_ratio"])
        au_fa, _ = auroc(rb["face6_flow_align"], rp["face6_flow_align"])
        print(f"  {pid} | F6_coh_l4={au_c:.3f} | F6_coh_brk={au_cb:.3f} | F6_flow_align_drop={1-au_fa:.3f} [{time.time()-t0:.1f}s]", flush=True)

    print(f"\n  --- Pooled ({len(cases)} patients, M=5 calm baseline windows vs 1-10 min pre-ictal) ---")
    for k in metrics:
        au, pv = auroc(neg[k], pos[k])
        cau, _ = auroc(cneg[k], cpos[k])
        if k == "face6_flow_align":
            print(f"    {k:26s}: Drop-AUROC={1-au:.3f} (p={pv:.2e}) | Clone={1-cau:.3f}")
        else:
            print(f"    {k:26s}: Rise-AUROC={au:.3f} (p={pv:.2e}) | Clone={cau:.3f}")
    print(f"\nDone in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
