#!/usr/bin/env python3
"""
Watchmaker v5.2 — Public GWOSC Blind 32-Second LIGO Reproduction Script
=======================================================================
Reproduces the completely blind, zero-template gravitational-wave merger
localization benchmark across 20 real dual-detector (H1 + L1) binary black-hole
mergers spanning GWTC-1, GWTC-2.1, and GWTC-3, paired against LIGO's +5.0 s
inter-detector time-slide null control.

Usage:
    python3 reproduce_ligo_blind_20.py --quick   # Fast 3-merger check (incl. GW191109 glitch)
    python3 reproduce_ligo_blind_20.py           # Full 20-merger GWTC-1/2.1/3 benchmark

Dependencies: numpy, scipy (pure Python stdlib networking; fetches public GWOSC data).
"""
# [auto-path-guard]
import os as _os, sys as _sys
_p = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../..'))
if _p not in _sys.path: _sys.path.insert(0, _p)
_p = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../../legacy'))
if _p not in _sys.path: _sys.path.insert(0, _p)

import argparse
import gzip
import io
import json
import os
import pickle
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.stats import binomtest, wilcoxon

UA = os.environ.get("WATCHMAKER_USER_AGENT", "Watchmaker-v5.2-Public-Repro/1.0 (+https://gwosc.org)")

EVENTS_20 = [
    ("GWTC-1-confident", "GW150914", "v3"),
    ("GWTC-1-confident", "GW151226", "v2"),
    ("GWTC-1-confident", "GW170104", "v2"),
    ("GWTC-1-confident", "GW170608", "v3"),
    ("GWTC-1-confident", "GW170729", "v1"),
    ("GWTC-1-confident", "GW170809", "v1"),
    ("GWTC-1-confident", "GW170814", "v3"),
    ("GWTC-1-confident", "GW170823", "v1"),
    ("GWTC-1-confident", "GW170818", "v1"),
    ("GWTC-2.1-confident", "GW190521_074359", "v2"),
    ("GWTC-2.1-confident", "GW190814", "v3"),
    ("GWTC-2.1-confident", "GW190412", "v4"),
    ("GWTC-2.1-confident", "GW190828_063405", "v2"),
    ("GWTC-2.1-confident", "GW190519_153544", "v2"),
    ("GWTC-2.1-confident", "GW190408_181802", "v2"),
    ("GWTC-3-confident", "GW200129_065458", "v1"),
    ("GWTC-3-confident", "GW200224_222234", "v1"),
    ("GWTC-3-confident", "GW200311_115853", "v1"),
    ("GWTC-3-confident", "GW191204_171526", "v1"),
    ("GWTC-3-confident", "GW191109_010717", "v1"),
]

QUICK_EVENTS = {
    "GW150914",
    "GW170814",
    "GW191109_010717",  # Notable L1 scattered-light glitch case
}


def fetch_bytes(url: str, timeout: int = 40) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def zero_phase_bandpass_whiten(
    x: np.ndarray, fs: float = 4096.0, f_lo: float = 35.0, f_hi: float = 350.0
) -> np.ndarray:
    """Strictly T-even zero-phase FFT whitening + smooth cosine bandpass (35-350 Hz)."""
    n = len(x)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    X = np.fft.rfft(x - np.mean(x))
    psd = np.abs(X) ** 2
    ker = np.ones(31) / 31.0
    psd_sm = np.convolve(psd, ker, mode="same") + 1e-30
    mask = np.zeros_like(freqs)
    mask[(freqs >= f_lo) & (freqs <= f_hi)] = 1.0
    lo_ramp = (freqs >= f_lo - 10.0) & (freqs < f_lo)
    hi_ramp = (freqs > f_hi) & (freqs <= f_hi + 30.0)
    mask[lo_ramp] = 0.5 * (1.0 - np.cos(np.pi * (freqs[lo_ramp] - (f_lo - 10.0)) / 10.0))
    mask[hi_ramp] = 0.5 * (1.0 + np.cos(np.pi * (freqs[hi_ramp] - f_hi) / 30.0))
    return np.fft.irfft(X * (mask / np.sqrt(psd_sm)), n=n)


def fetch_one_event(item):
    cat, ev_name, ver = item
    meta_url = f"https://gwosc.org/eventapi/json/{cat}/{ev_name}/{ver}"
    meta = json.loads(fetch_bytes(meta_url, timeout=30).decode("utf-8"))
    ev = list(meta["events"].values())[0]
    gps = float(ev["GPS"])
    snr = float(ev.get("network_matched_filter_snr") or 0.0)
    urls, t0_gps = {}, None
    for s in ev.get("strain", []):
        if s.get("duration") == 32 and s.get("sampling_rate") == 4096 and s.get("format") == "txt":
            det = s.get("detector")
            if det in ("H1", "L1"):
                urls[det] = s["url"]
                t0_gps = float(s.get("GPSstart", gps - 16.0))
    h1_raw = np.loadtxt(io.BytesIO(gzip.decompress(fetch_bytes(urls["H1"], timeout=45))))
    l1_raw = np.loadtxt(io.BytesIO(gzip.decompress(fetch_bytes(urls["L1"], timeout=45))))
    h1 = zero_phase_bandpass_whiten(h1_raw)
    l1 = zero_phase_bandpass_whiten(l1_raw)
    n4 = (min(len(h1), len(l1)) // 4) * 4
    h1_d = h1[:n4].reshape(-1, 4).mean(axis=1)
    l1_d = l1[:n4].reshape(-1, 4).mean(axis=1)
    return {
        "name": ev_name,
        "catalog": cat,
        "snr": snr,
        "t_merger": gps - t0_gps,
        "fs": 1024.0,
        "strain": np.column_stack([h1_d, l1_d]).astype(np.float32),
    }


def _sym_boxcar_1d(x: np.ndarray, w: int) -> np.ndarray:
    if w <= 1 or len(x) <= w:
        return x.copy()
    cs = np.concatenate(([0.0], np.cumsum(x)))
    return (cs[w:] - cs[:-w]) / float(w)


def harmonic_coinc_energy(H: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Strictly T-even, Z2-even, S_N-invariant harmonic mean of per-detector energy envelopes."""
    E = H * H
    T, N = E.shape
    w_env = min(15, max(1, T // 16))
    if w_env % 2 == 0 and w_env > 1:
        w_env -= 1
    if w_env > 1:
        E_env = np.column_stack([_sym_boxcar_1d(E[:, j], w_env) for j in range(N)])
    else:
        E_env = E
    return float(N) / (np.sum(1.0 / (E_env + eps), axis=1) + 1e-12)


def g38_harmonic_coinc_window_score(Hw: np.ndarray) -> float:
    """Strictly T-odd, Z2-even, P-even, S_N-invariant multi-scale Pomeau flux of E_harm(t)."""
    Eh = harmonic_coinc_energy(Hw)
    T = len(Eh)
    if T < 32:
        return 0.0
    vals = []
    for w, s in ((7, 4), (15, 8), (31, 16), (63, 32)):
        if T <= w + s + 4:
            continue
        Ew = _sym_boxcar_1d(Eh, w)
        a, b = Ew[:-s], Ew[s:]
        vals.append(float(np.mean(a * b * (b - a))))
    return float(np.mean(vals)) if vals else 0.0


def g21_stream_window_score(H_win: np.ndarray, K_max: int = 12) -> float:
    """Strictly T-odd, Z2-even, P-even, S_N-invariant cross-detector energy flux."""
    T, N = H_win.shape
    U = H_win[1:-1]
    V = 0.5 * (H_win[2:] - H_win[:-2])
    U2, V2 = U * U, V * V
    sU2, sV2 = np.sum(U2, axis=1), np.sum(V2, axis=1)
    denom_pairs = float(N * (N - 1))
    K = min(K_max, max(1, len(U) // 10))
    tot = 0.0
    for k in range(1, K + 1):
        fwd = (sU2[:-k] * sV2[k:] - np.sum(U2[:-k] * V2[k:], axis=1)) / denom_pairs
        bwd = (sV2[:-k] * sU2[k:] - np.sum(V2[:-k] * U2[k:], axis=1)) / denom_pairs
        tot += float(np.mean(fwd - bwd))
    return tot / float(K)


def blind_scan(
    strain: np.ndarray,
    mode: str = "g38",
    fs: float = 1024.0,
    win_s: float = 0.50,
    step_s: float = 0.125,
    edge_s: float = 2.0,
    c_scale: float = 3.0,
):
    """Completely blind 28-second scan (221 sliding 0.50 s windows, zero timestamps, zero GR templates)."""
    i0 = int(round(edge_s * fs))
    i1 = len(strain) - int(round(edge_s * fs))
    S = strain[i0:i1].astype(np.float64)
    med = np.median(S, axis=0, keepdims=True)
    mad = np.median(np.abs(S - med), axis=0, keepdims=True) * 1.4826 + 1e-12
    H_stream = np.arcsinh((S - med) / (c_scale * mad))

    w_n = int(round(win_s * fs))
    s_n = int(round(step_s * fs))
    centers, vals = [], []
    for idx in range(0, len(H_stream) - w_n + 1, s_n):
        Hw = H_stream[idx : idx + w_n]
        if mode == "g38":
            v = g38_harmonic_coinc_window_score(Hw)
        else:
            v = g21_stream_window_score(Hw) - g21_stream_window_score(Hw[::-1])
        centers.append((i0 + idx + 0.5 * w_n) / fs)
        vals.append(v)

    centers = np.asarray(centers)
    vals = np.asarray(vals)
    m = float(np.median(vals))
    sd = float(np.median(np.abs(vals - m)) * 1.4826) + 1e-12
    return centers, (vals - m) / sd


def eval_blind_hit(centers: np.ndarray, z: np.ndarray, t_merger: float, tol_s: float = 0.35):
    order = np.argsort(-z)
    peak_t = float(centers[order[0]])
    peak_z = float(z[order[0]])
    dt = peak_t - t_merger
    in_tol = np.abs(centers - t_merger) <= tol_s
    rank = 999
    if np.any(in_tol):
        best_idx = int(np.where(in_tol)[0][np.argmax(z[in_tol])])
        rank = int(np.where(order == best_idx)[0][0]) + 1
    return (rank == 1), rank, dt, peak_z


def make_timeslide_null(strain: np.ndarray, fs: float = 1024.0, shift_s: float = 5.0, edge_s: float = 2.0):
    """Unphysical +5.0 s inter-detector time slide destroying astrophysical coincidence."""
    out = strain.copy()
    i0 = int(round(edge_s * fs))
    i1 = len(strain) - i0
    shift = int(round(shift_s * fs))
    out[i0:i1, 1] = np.roll(strain[i0:i1, 1], shift)
    return out


def verify_symmetries():
    rng = np.random.default_rng(278)
    X = rng.standard_normal((512, 2))
    v0 = g38_harmonic_coinc_window_score(X)
    denom = abs(v0) + 1e-12
    e_t = abs(v0 + g38_harmonic_coinc_window_score(X[::-1])) / denom
    e_z2 = abs(v0 - g38_harmonic_coinc_window_score(-X)) / denom
    e_sn = abs(v0 - g38_harmonic_coinc_window_score(X[:, ::-1])) / denom
    print(f"[SYMMETRY PROOF] G38_HarmonicCoincFlux: T-ODD={e_t:.2e} | Z2-EVEN={e_z2:.2e} | SN-INV={e_sn:.2e}")
    assert max(e_t, e_z2, e_sn) < 1e-13


def main():
    ap = argparse.ArgumentParser(description="Reproduce Watchmaker v5.2 blind 32-second LIGO benchmark.")
    ap.add_argument("--quick", action="store_true", help="Run 3-event smoke test (incl. GW191109 glitch).")
    ap.add_argument("--cache", type=str, default=".cache_gwosc_blind20.pkl", help="Local GWOSC cache path.")
    args = ap.parse_args()

    t0 = time.time()
    verify_symmetries()

    target_events = [e for e in EVENTS_20 if (not args.quick or e[1] in QUICK_EVENTS)]
    cached = {}
    if os.path.exists(args.cache):
        with open(args.cache, "rb") as f:
            for r in pickle.load(f):
                cached[r["name"]] = r

    todo = [e for e in target_events if e[1] not in cached]
    if todo:
        print(f"Fetching {len(todo)} public 32s 4096 Hz strain records from GWOSC...")
        with ThreadPoolExecutor(max_workers=4) as ex:
            for rec in ex.map(fetch_one_event, todo):
                cached[rec["name"]] = rec
                print(f"  [GWOSC] {rec['name']:16s} SNR={rec['snr']:4.1f}  t_merger={rec['t_merger']:.3f}s")
        with open(args.cache, "wb") as f:
            pickle.dump(list(cached.values()), f)

    records = [cached[e[1]] for e in target_events]
    n_ev = len(records)
    print(f"\n=== BLIND 32-SECOND SCAN ({n_ev} REAL MERGERS, ZERO GR TEMPLATES, ZERO TIMESTAMPS) ===")
    print(f"{'Event':<18s} {'SNR':>5s} | {'G38 Rank':>8s} {'G38 dt':>7s} {'G38 Z':>7s} {'Null Z':>7s} | {'G21 Rank':>8s}")
    print("-" * 78)

    g38_r1, g38_top3, g21_r1, union_r1, null_r1 = 0, 0, 0, 0, 0
    real_zs, null_zs = [], []
    for rec in records:
        strain, tm, fs = rec["strain"], rec["t_merger"], rec["fs"]
        c38, z38 = blind_scan(strain, mode="g38", fs=fs)
        h38, r38, dt38, pz38 = eval_blind_hit(c38, z38, tm)

        s_null = make_timeslide_null(strain, fs=fs)
        cn, zn = blind_scan(s_null, mode="g38", fs=fs)
        hn, _, _, pzn = eval_blind_hit(cn, zn, tm)

        c21, z21 = blind_scan(strain, mode="g21", fs=fs)
        h21, r21, _, _ = eval_blind_hit(c21, z21, tm)

        g38_r1 += int(h38)
        g38_top3 += int(r38 <= 3)
        g21_r1 += int(h21)
        union_r1 += int(h38 or h21)
        null_r1 += int(hn)
        real_zs.append(pz38)
        null_zs.append(pzn)
        print(f"{rec['name']:<18s} {rec['snr']:5.1f} | {r38:8d} {dt38:+7.2f} {pz38:+7.1f} {pzn:+7.1f} | {r21:8d}")

    p_rand = (2.0 * 0.35) / 28.0  # 0.70s tolerance out of 28.0s blind scan
    p_binom = binomtest(g38_r1, n_ev, p_rand, alternative="greater").pvalue
    print("-" * 78)
    print(f"G38_HarmonicCoincFlux : Rank #1 = {g38_r1}/{n_ev} (binomial p={p_binom:.3e}) | Top-3 = {g38_top3}/{n_ev} | Null R1 = {null_r1}/{n_ev}")
    print(f"G21_CrossChEnergyFlux : Rank #1 = {g21_r1}/{n_ev} | Union (G21 U G38) Rank #1 = {union_r1}/{n_ev}")
    if n_ev >= 6:
        w_p = wilcoxon(np.array(real_zs) - np.array(null_zs), alternative="greater").pvalue
        n_gt = int(np.sum(np.array(real_zs) > np.array(null_zs)))
        med_ratio = float(np.median(np.array(real_zs) / (np.maximum(np.array(null_zs), 1e-6))))
        print(f"Real vs +5.0s Null    : {n_gt}/{n_ev} higher Z (Wilcoxon p={w_p:.4f}, MedRatio={med_ratio:.2f}x)")
    print(f"Completed in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
