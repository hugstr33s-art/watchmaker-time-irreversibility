#!/usr/bin/env python3
"""
Watchmaker v5.2 — Public PhysioNet Cardiac Irreversibility Reproduction Script
==============================================================================
Reproduces the zero-shot, zero-training clinical separation on 123 real human
subjects from public PhysioNet archives, validated strictly against
phase-randomized spectral clones (0 FP control check):

  1. Healthy Normal Sinus Rhythm (nsr2db, n=54) vs. Severe Congestive Heart
     Failure (chf2db, n=29) beat-to-beat RR intervals (2,048 contiguous beats),
     auto-lifted via the exact T-even 4-scale RG low-pass tower in watchmaker_v52_core.py.
  2. Young (n=20) vs. Elderly (n=20) 5-minute simultaneous RESP + ECG streams
     (PhysioNet fantasia).

Usage:
    python3 reproduce_physionet_hearts.py --quick   # Fast 10-per-group smoke test
    python3 reproduce_physionet_hearts.py           # Full 123-subject benchmark

Dependencies: numpy, scipy, watchmaker_v52_core.py (pure stdlib networking).
"""
# [auto-path-guard]
import os as _os, sys as _sys
_p = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../..'))
if _p not in _sys.path: _sys.path.insert(0, _p)
_p = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../../legacy'))
if _p not in _sys.path: _sys.path.insert(0, _p)

import argparse
import os
import pickle
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.stats import binomtest, mannwhitneyu

import watchmaker_v52_core as wm

UA = os.environ.get("WATCHMAKER_USER_AGENT", "Watchmaker-v5.2-Public-Repro/1.0 (+https://physionet.org)")


def fetch_bytes(url: str, byte_range: str = None, timeout: int = 25) -> bytes:
    hdr = {"User-Agent": UA}
    if byte_range is not None:
        hdr["Range"] = f"bytes={byte_range}"
    req = urllib.request.Request(url, headers=hdr)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def parse_wfdb_ann(raw: bytes, fs: float = 128.0) -> np.ndarray:
    i, n, t = 0, len(raw), 0
    beats = []
    beat_codes = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 34, 35, 38}
    while i + 1 < n:
        val = raw[i] | (raw[i + 1] << 8)
        i += 2
        code = val >> 10
        dt = val & 0x3FF
        if code == 0 and dt == 0:
            break
        elif code == 59:
            if i + 3 >= n:
                break
            hi = raw[i] | (raw[i + 1] << 8)
            lo = raw[i + 2] | (raw[i + 3] << 8)
            i += 4
            skip = (hi << 16) | lo
            if skip >= 0x80000000:
                skip -= 0x100000000
            t += skip
        elif code in (60, 61, 62):
            pass
        elif code == 63:
            i += dt + (dt & 1)
        else:
            t += dt
            if code in beat_codes:
                beats.append(t)
    return np.diff(np.array(beats, dtype=np.float64) / fs)


def extract_clean_rr(rr: np.ndarray, target_len: int = 2048) -> np.ndarray:
    valid = (rr >= 0.28) & (rr <= 2.20)
    run = 0
    for idx, ok in enumerate(valid):
        if ok:
            run += 1
            if run >= target_len:
                return rr[idx - target_len + 1 : idx + 1].copy()
        else:
            run = 0
    best_len, best_end, run = 0, 0, 0
    for idx, ok in enumerate(valid):
        if ok:
            run += 1
            if run > best_len:
                best_len, best_end = run, idx
        else:
            run = 0
    if best_len >= 512:
        return rr[best_end - best_len + 1 : best_end + 1].copy()
    return np.clip(rr[:target_len], 0.28, 2.20).copy()


def make_phase_clone(X: np.ndarray, seed: int) -> np.ndarray:
    """Exact phase-randomized spectral clone preserving power spectrum & autocorrelation."""
    rng = np.random.default_rng(seed)
    T, D = X.shape
    out = np.zeros_like(X)
    for d in range(D):
        xf = np.fft.rfft(X[:, d])
        phases = rng.uniform(0.0, 2.0 * np.pi, size=len(xf))
        phases[0] = 0.0
        if T % 2 == 0:
            phases[-1] = 0.0
        out[:, d] = np.fft.irfft(np.abs(xf) * np.exp(1j * phases), n=T)
    return out


def auroc_mwu(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    u, p = mannwhitneyu(a, b, alternative="two-sided")
    auc = u / (len(a) * len(b))
    return max(auc, 1.0 - auc), p


def count_clone_fp(scores_dict):
    fp = 0
    for _, vals in scores_dict.items():
        s = np.asarray(vals, float)
        if len(s) < 6:
            continue
        d = float(np.mean(s) / (np.std(s, ddof=1) + 1e-12))
        k = max(int(np.sum(s > 0)), int(np.sum(s < 0)))
        pb = binomtest(k, len(s), 0.5).pvalue
        if abs(d) >= 1.2 and pb <= 0.01:
            fp += 1
    return fp


def load_rr_cohorts(cache_path: str, limit: int = None):
    if os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            data = pickle.load(f)
    else:
        data = {}
        for db in ("nsr2db", "chf2db"):
            recs = fetch_bytes(f"https://physionet.org/files/{db}/1.0.0/RECORDS").decode().strip().splitlines()
            if limit:
                recs = recs[:limit]

            def _get(rec):
                try:
                    raw = fetch_bytes(f"https://physionet.org/files/{db}/1.0.0/{rec}.ecg", byte_range="0-49151")
                    seg = extract_clean_rr(parse_wfdb_ann(raw, fs=128.0), target_len=2048)
                    return (rec, seg) if len(seg) >= 512 else None
                except Exception:
                    return None

            with ThreadPoolExecutor(max_workers=8) as ex:
                data[db] = [r for r in ex.map(_get, recs) if r is not None]
            print(f"  [PhysioNet] {db}: {len(data[db])} subjects loaded")
        if not limit:
            with open(cache_path, "wb") as f:
                pickle.dump(data, f)
    return data


def load_fantasia_5min(cache_path: str, limit: int = None):
    if os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            data = pickle.load(f)
    else:
        recs = fetch_bytes("https://physionet.org/files/fantasia/1.0.0/RECORDS").decode().strip().splitlines()
        young_recs = [r for r in recs if "y" in r]
        old_recs = [r for r in recs if "o" in r]
        if limit:
            young_recs, old_recs = young_recs[:limit], old_recs[:limit]

        def _get(rec):
            try:
                hea = fetch_bytes(f"https://physionet.org/files/fantasia/1.0.0/{rec}.hea").decode().splitlines()
                n_ch = int(hea[0].split()[1])
                b0 = 15000 * n_ch * 2
                b1 = (15000 + 75000) * n_ch * 2 - 1
                raw = fetch_bytes(f"https://physionet.org/files/fantasia/1.0.0/{rec}.dat", byte_range=f"{b0}-{b1}")
                arr = np.frombuffer(raw, dtype="<i2").reshape(-1, n_ch)[:, :2].astype(np.float64)
                m = (len(arr) // 5) * 5
                arr50 = arr[:m].reshape(-1, 5, 2).mean(axis=1)
                return (rec, arr50) if len(arr50) >= 12000 else None
            except Exception:
                return None

        with ThreadPoolExecutor(max_workers=8) as ex:
            data = {
                "young": [r for r in ex.map(_get, young_recs) if r is not None],
                "old": [r for r in ex.map(_get, old_recs) if r is not None],
            }
        print(f"  [PhysioNet] fantasia 5-min: young={len(data['young'])}, old={len(data['old'])}")
        if not limit:
            with open(cache_path, "wb") as f:
                pickle.dump(data, f)
    return data


def eval_sn80_batch(series_list):
    keys = [wm.SYM100_LABELS[i] for i in wm.SN_INV_80]
    out = {k: [] for k in keys}
    for X in series_list:
        v = wm.eval_sym100_v52(X)
        for idx, k in zip(wm.SN_INV_80, keys):
            out[k].append(float(v[idx]))
    return {k: np.asarray(v, dtype=np.float64) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser(description="Reproduce Watchmaker v5.2 PhysioNet cardiac irreversibility benchmark.")
    ap.add_argument("--quick", action="store_true", help="Fast 10-subject-per-cohort smoke test.")
    args = ap.parse_args()

    t0 = time.time()
    limit = 10 if args.quick else None
    print("=== TRACK B1: PHYSIONET BEAT-TO-BEAT RR (nsr2db Healthy vs chf2db Severe CHF) ===")
    rr = load_rr_cohorts(".cache_physionet_rr.pkl", limit=limit)

    nsr_X = [seg for _, seg in rr["nsr2db"]]
    chf_X = [seg for _, seg in rr["chf2db"]]
    nsr_ctrl = [make_phase_clone(seg[:, None], 7000 + i)[:, 0] for i, seg in enumerate(nsr_X)]
    chf_ctrl = [make_phase_clone(seg[:, None], 8000 + i)[:, 0] for i, seg in enumerate(chf_X)]

    f_nsr = eval_sn80_batch(nsr_X)
    f_chf = eval_sn80_batch(chf_X)
    fp_nsr = count_clone_fp(eval_sn80_batch(nsr_ctrl))
    fp_chf = count_clone_fp(eval_sn80_batch(chf_ctrl))

    for key in ("SLIP|G25_MacroRGPomeau", "ORG|G40_EnergyImagBispectrum", "DATA_R1|G24_VortexStretchFlux"):
        auc, p = auroc_mwu(f_nsr[key], f_chf[key])
        print(
            f"  {key:<30s} | AUROC={auc:.3f} | MWU p={p:.2e} | "
            f"NSR med={np.median(f_nsr[key]):+.4f} vs CHF med={np.median(f_chf[key]):+.4f}"
        )
    print(f"  Phase-Randomized Spectral Clones: nsr2db FP={fp_nsr}/80 | chf2db FP={fp_chf}/80")

    print("\n=== TRACK B2: PHYSIONET FANTASIA 5-MIN RESP+ECG (Young vs Elderly) ===")
    fan = load_fantasia_5min(".cache_physionet_fantasia.pkl", limit=limit)
    # Match Pass 275 protocol: 10 Hz (::5) for SN_Inv_80 and 25 Hz (::2) for GraphRadar_v3.4
    y_X = [x for _, x in fan["young"]]
    o_X = [x for _, x in fan["old"]]
    f_y = eval_sn80_batch([x[::5] for x in y_X])
    f_o = eval_sn80_batch([x[::5] for x in o_X])
    auc_g25, p_g25 = auroc_mwu(f_y["ORG|G25_MacroRGPomeau"], f_o["ORG|G25_MacroRGPomeau"])
    print(
        f"  ORG|G25_MacroRGPomeau          | AUROC={auc_g25:.3f} | MWU p={p_g25:.5f} | "
        f"Young med={np.median(f_y['ORG|G25_MacroRGPomeau']):+.4f} vs Elderly med={np.median(f_o['ORG|G25_MacroRGPomeau']):+.4f}"
    )

    gr_y = np.array([wm.probe_graph_radar_v52(x[::2]) for x in y_X])
    gr_o = np.array([wm.probe_graph_radar_v52(x[::2]) for x in o_X])
    auc_gr, p_gr = auroc_mwu(gr_y, gr_o)
    print(
        f"  GraphRadar_v3.4 (Coupling)     | AUROC={auc_gr:.3f} | MWU p={p_gr:.5f} | "
        f"Young >0: {int(np.sum(gr_y > 0))}/{len(gr_y)} vs Elderly >0: {int(np.sum(gr_o > 0))}/{len(gr_o)}"
    )
    print(f"\nCompleted in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
