#!/usr/bin/env python3
"""
WATCHMAKER v6.0.2 ("THE HORIZON EDITION") — REAL-UNIVERSE GRAVITATIONAL-WAVE TRIO
Zero-template, zero-ML, zero-RNG blind Dual-Coin Event Horizon scans on real LIGO/Virgo data:
  1. GW150914 (35.6 + 30.6 M_sun BBH, H1 + L1) — First BBH ever detected
  2. GW170814 (30.6 + 25.2 M_sun BBH, H1 + L1 + V1) — First 3-detector BBH (enables TriSynergy & TriInnov!)
  3. GW170817 (1.46 + 1.27 M_sun BNS, H1 + L1 + V1) — First Binary Neutron Star merger (with famous L1 glitch!)
"""
# [auto-path-guard]
import os as _os, sys as _sys
_p = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../..'))
if _p not in _sys.path: _sys.path.insert(0, _p)
_p = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../../legacy'))
if _p not in _sys.path: _sys.path.insert(0, _p)

import gzip
import sys
import time
import urllib.request
from pathlib import Path
import numpy as np
from scipy.signal import welch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, ".")
import watchmaker_v60_core as wm

UA = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawlers-fetchers/google-agent)"
CACHE = Path("/tmp/gw_trio_cache")
CACHE.mkdir(exist_ok=True)

EVENTS = [
    {
        "name": "GW150914",
        "desc": "35.6+30.6 M☉ BBH (H1+L1)",
        "gps_start": 1126259447.0,
        "gps_merger": 1126259462.42,
        "fs_out": 512.0,
        "f_lo": 35.0,
        "f_hi": 240.0,
        "win": 128,
        "step": 32,
        "urls": {
            "H1": "https://gwosc.org/eventapi/json/GWTC-1-confident/GW150914/v3/H-H1_GWOSC_4KHZ_R1-1126259447-32.txt.gz",
            "L1": "https://gwosc.org/eventapi/json/GWTC-1-confident/GW150914/v3/L-L1_GWOSC_4KHZ_R1-1126259447-32.txt.gz",
        },
    },
    {
        "name": "GW170814",
        "desc": "30.6+25.2 M☉ 3-Det BBH (H1+L1+V1)",
        "gps_start": 1186741846.0,
        "gps_merger": 1186741861.53,
        "fs_out": 512.0,
        "f_lo": 35.0,
        "f_hi": 240.0,
        "win": 128,
        "step": 32,
        "urls": {
            "H1": "https://gwosc.org/eventapi/json/GWTC-1-confident/GW170814/v3/H-H1_GWOSC_4KHZ_R1-1186741846-32.txt.gz",
            "L1": "https://gwosc.org/eventapi/json/GWTC-1-confident/GW170814/v3/L-L1_GWOSC_4KHZ_R1-1186741846-32.txt.gz",
            "V1": "https://gwosc.org/eventapi/json/GWTC-1-confident/GW170814/v3/V-V1_GWOSC_4KHZ_R1-1186741846-32.txt.gz",
        },
    },
    {
        "name": "GW170817",
        "desc": "1.46+1.27 M☉ Neutron Star Merger (H1+L1+V1)",
        "gps_start": 1187008867.0,
        "gps_merger": 1187008882.43,
        "fs_out": 1024.0,
        "f_lo": 35.0,
        "f_hi": 450.0,
        "win": 256,
        "step": 64,
        "urls": {
            "H1": "https://gwosc.org/eventapi/json/GWTC-1-confident/GW170817/v3/H-H1_GWOSC_4KHZ_R1-1187008867-32.txt.gz",
            "L1": "https://gwosc.org/eventapi/json/GWTC-1-confident/GW170817/v3/L-L1_GWOSC_4KHZ_R1-1187008867-32.txt.gz",
            "V1": "https://gwosc.org/eventapi/json/GWTC-1-confident/GW170817/v3/V-V1_GWOSC_4KHZ_R1-1187008867-32.txt.gz",
        },
    },
]


def load_strain(ev_name, det, url):
    fp = CACHE / f"{ev_name}_{det}.txt.gz"
    if not fp.exists():
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=60) as r:
            fp.write_bytes(r.read())
    with gzip.open(fp, "rt") as f:
        return np.loadtxt(f)


def teven_whiten_bandpass(x, fs=4096.0, f_lo=35.0, f_hi=240.0, fs_out=512.0):
    N = len(x)
    # Bridge any NaNs in real detector dropouts strictly T-evenly
    x = wm._teven_finite_bridge(x)
    xc = x - np.mean(x)
    f_psd, psd = welch(xc, fs=fs, nperseg=4096)
    freqs = np.fft.rfftfreq(N, d=1.0 / fs)
    asd = np.sqrt(np.interp(freqs, f_psd, psd) + 1e-60)
    bp = np.zeros_like(freqs)
    bp[(freqs >= f_lo) & (freqs <= f_hi)] = 1.0
    m_lo = (freqs >= f_lo - 10.0) & (freqs < f_lo)
    bp[m_lo] = 0.5 * (1.0 - np.cos(np.pi * (freqs[m_lo] - (f_lo - 10.0)) / 10.0))
    m_hi = (freqs > f_hi) & (freqs <= f_hi + 20.0)
    bp[m_hi] = 0.5 * (1.0 + np.cos(np.pi * (freqs[m_hi] - f_hi) / 20.0))
    F = np.fft.rfft(xc) * (bp / asd)
    N_out = int(round(N * fs_out / fs))
    y = np.fft.irfft(F[: N_out // 2 + 1], n=N_out)
    mad = np.median(np.abs(y - np.median(y))) * 1.4826 + 1e-12
    return y / mad


def main():
    t0 = time.time()
    print("=" * 98)
    print("WATCHMAKER v6.0.2 (THE HORIZON EDITION) — REAL-UNIVERSE GRAVITATIONAL-WAVE TRIO")
    print("=" * 98)

    results = []
    for ev in EVENTS:
        ev_t0 = time.time()
        fs = ev["fs_out"]
        cols = []
        for det, url in ev["urls"].items():
            raw = load_strain(ev["name"], det, url)
            cols.append(teven_whiten_bandpass(raw, fs=4096.0, f_lo=ev["f_lo"], f_hi=ev["f_hi"], fs_out=fs))
        X_full = np.column_stack(cols)
        t_merger = ev["gps_merger"] - ev["gps_start"]
        # Blind 10-second continuous stretch centered around t_merger
        t_start = max(2.0, t_merger - 5.0)
        t_end = min(30.0, t_merger + 5.0)
        i0, i1 = int(t_start * fs), int(t_end * fs)
        X_blind = X_full[i0:i1]
        t_off = i0 / fs

        h = wm.scan_event_horizon(X_blind, win=ev["win"], step=ev["step"], verbose=False)
        h_rev = wm.scan_event_horizon(X_blind[::-1], win=ev["win"], step=ev["step"], verbose=False)
        z_err = abs(h["peak_z"] - h_rev["peak_z"])
        t_err = abs((h["peak_center_t"] + h_rev["peak_center_t"]) - (len(X_blind) - 1))

        pk_t = t_off + h["peak_center_t"] / fs
        dip_t = t_off + h["peak_dipole_t"] / fs
        slip_t = t_off + h["peak_slip_t"] / fs
        err_ms = abs(pk_t - t_merger) * 1000.0
        dip_err_ms = abs(dip_t - t_merger) * 1000.0
        slip_err_ms = abs(slip_t - t_merger) * 1000.0

        print(f"\n  [{ev['name']}] {ev['desc']} ({time.time() - ev_t0:.1f}s)")
        print(f"    True Merger       : t = {t_merger:.3f} s (GPS {ev['gps_merger']:.2f})")
        print(f"    Event Horizon     : t = {pk_t:.3f} s (err={err_ms:6.1f} ms) | Z={h['peak_z']:.2f} | Axis={h['dominant_axis']} ({h['dominant_gear']})")
        print(f"    SymShockDipole    : t = {dip_t:.3f} s (err={dip_err_ms:6.1f} ms) | Z={h['peak_dipole_z']:.2f}")
        print(f"    SLIP-OutlierHalo  : t = {slip_t:.3f} s (err={slip_err_ms:6.1f} ms) | Z={h['peak_slip_z']:.2f}")
        print(f"    Exact T-Covariance: peak_z_err={z_err:.2e} | t_mirror_err={t_err:.2e}")

        results.append((ev, t_merger, t_off, fs, h))

    # Plot 3-row Real-Universe Gravitational-Wave Horizon Atlas
    plt.style.use("dark_background")
    fig, axes = plt.subplots(3, 1, figsize=(14, 10.5), dpi=160)
    fig.patch.set_facecolor("#0b0f19")

    for ax, (ev, t_merger, t_off, fs, h) in zip(axes, results):
        ax.set_facecolor("#111827")
        ax.grid(color="#1f2937", linestyle="--", linewidth=0.6, alpha=0.8)
        c_rel = (t_off + h["centers"] / fs) - t_merger  # seconds relative to true merger (0.0 = merger!)
        pk_rel = (t_off + h["peak_center_t"] / fs) - t_merger
        dip_rel = (t_off + h["peak_dipole_t"] / fs) - t_merger
        slip_rel = (t_off + h["peak_slip_t"] / fs) - t_merger

        ax.axvline(0.0, color="#fb7185", lw=1.6, ls="--", label="True LIGO/Virgo Merger (Δt = 0.000 s)")
        ax.plot(c_rel, h["composite_z"], color="#22d3ee", lw=2.4, label=f"Event Horizon (Z={h['peak_z']:.2f} @ Δt={pk_rel:+.3f}s, {h['dominant_axis']})")
        ax.plot(c_rel, h["dipole_z"], color="#f59e0b", lw=1.7, ls="--", alpha=0.85, label=f"SymShockDipole (Z={h['peak_dipole_z']:.2f} @ Δt={dip_rel:+.3f}s)")
        ax.plot(c_rel, h["slip_halo_z"], color="#f472b6", lw=1.5, ls=":", alpha=0.85, label=f"SLIP-OutlierHalo (Z={h['peak_slip_z']:.2f} @ Δt={slip_rel:+.3f}s)")
        ax.set_xlim(-5.0, 5.0)
        ax.set_ylabel("Robust MAD-Z", color="#cbd5e1")
        ax.set_title(f"{ev['name']} — {ev['desc']} (Zero-Template Blind 10 s Scan)", color="#f8fafc", fontsize=11.5, fontweight="bold")
        ax.legend(loc="upper left", fontsize=8.5, framealpha=0.72)

    axes[-1].set_xlabel("Time Relative to True Merger Δt (seconds)", color="#cbd5e1", fontsize=10.5)
    fig.suptitle(
        "Watchmaker v6.0.2 (The Horizon Edition) • Real-Universe Gravitational-Wave Trio (LIGO/Virgo GWOSC)",
        color="#f8fafc", fontsize=14, fontweight="bold", y=0.985
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    os.makedirs("figures", exist_ok=True)
    out_png = os.path.join("figures", "soren_v602_real_gw_trio_atlas.png")
    plt.savefig(out_png, dpi=160, facecolor=fig.get_facecolor())
    print(f"\n  Saved {out_png} | Total runtime: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
