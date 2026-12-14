#!/usr/bin/env python3
"""
prove_it_kilauea_v80.py — One-Command Kilauea 2018 Volcanic Precursor Self-Proof (Watchmaker v8.0.0)

Streams live 3-component (HHZ, HHN, HHE) MiniSEED waveforms from Byron Ledge (HV.BYL) on
Kilauea's caldera rim around the May 3, 2018 M5.0 rupture (20:30:57 UTC) via IRIS fdsnws/dataselect,
decodes Steim-2 with 100% bit-exact record checksum verification (zero external seismology packages),
and runs the complete Watchmaker v8.0.0 ("Triad Meridian Edition") 6-Face Event Horizon Scanner.

Usage:
    python3 benchmarks/prove_it_kilauea_v80.py
"""
# [auto-path-guard]
import os as _os, sys as _sys
_p = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
if _p not in _sys.path: _sys.path.insert(0, _p)
_p = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../legacy'))
if _p not in _sys.path: _sys.path.insert(0, _p)
import os
import struct
import sys
import time
import urllib.request
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import watchmaker_v80_core as wm

UA = "Watchmaker-v8.0-Repro/1.0 (https://github.com/hugstr33s-art/watchmaker-time-irreversibility)"


def _sign_ext(val: int, bits: int) -> int:
    sign = 1 << (bits - 1)
    return (val & (sign - 1)) - (val & sign)


def decode_mseed_steim2(raw: bytes):
    """Bit-exact big-endian MiniSEED Steim-2 decoder with x_n checksum verification."""
    out, pos, n_recs, n_ok = [], 0, 0, 0
    while pos + 48 <= len(raw):
        nsamp = struct.unpack(">H", raw[pos + 30 : pos + 32])[0]
        data_off = struct.unpack(">H", raw[pos + 44 : pos + 46])[0]
        b1000_off = struct.unpack(">H", raw[pos + 46 : pos + 48])[0]
        _, _, enc, _, dlen = struct.unpack(">HHBBB", raw[pos + b1000_off : pos + b1000_off + 7])
        rec_len = 1 << dlen
        rec = raw[pos : pos + rec_len]
        pos += rec_len
        n_recs += 1
        if enc != 11 or nsamp == 0:
            continue
        samples, x0, xn = [], 0, 0
        for f_off in range(data_off, rec_len, 64):
            words = struct.unpack(">16I", rec[f_off : f_off + 64])
            ctrl, start_w = words[0], 1
            if f_off == data_off:
                x0 = struct.unpack(">i", rec[f_off + 4 : f_off + 8])[0]
                xn = struct.unpack(">i", rec[f_off + 8 : f_off + 12])[0]
                start_w = 3
            for wi in range(start_w, 16):
                ck = (ctrl >> (30 - 2 * wi)) & 0x3
                w, diffs = words[wi], []
                if ck == 1:
                    diffs = [_sign_ext((w >> sh) & 0xFF, 8) for sh in (24, 16, 8, 0)]
                elif ck == 2:
                    dnib = (w >> 30) & 0x3
                    if dnib == 1:
                        diffs = [_sign_ext(w & 0x3FFFFFFF, 30)]
                    elif dnib == 2:
                        diffs = [_sign_ext((w >> sh) & 0x7FFF, 15) for sh in (15, 0)]
                    elif dnib == 3:
                        diffs = [_sign_ext((w >> sh) & 0x3FF, 10) for sh in (20, 10, 0)]
                elif ck == 3:
                    dnib = (w >> 30) & 0x3
                    if dnib == 0:
                        diffs = [_sign_ext((w >> sh) & 0x3F, 6) for sh in (24, 18, 12, 6, 0)]
                    elif dnib == 1:
                        diffs = [_sign_ext((w >> sh) & 0x1F, 5) for sh in (25, 20, 15, 10, 5, 0)]
                    elif dnib == 2:
                        diffs = [_sign_ext((w >> sh) & 0xF, 4) for sh in (24, 20, 16, 12, 8, 4, 0)]
                for d in diffs:
                    if not samples:
                        samples.append(x0)
                    elif len(samples) < nsamp:
                        samples.append(samples[-1] + d)
                if len(samples) >= nsamp:
                    break
            if len(samples) >= nsamp:
                break
        if len(samples) == nsamp and samples[-1] == xn:
            n_ok += 1
        out.extend(samples)
    return np.array(out, dtype=np.float64), n_recs, n_ok


def main():
    t0 = time.time()
    print("=" * 92)
    print("WATCHMAKER v8.0.0 — KILAUEA MAY 3, 2018 M5.0 ERUPTION SELF-PROOF (IRIS HV.BYL, ZERO TRAINING)")
    print("=" * 92, flush=True)
    start, end = "2018-05-03T20:00:00", "2018-05-03T20:40:00"
    chs = []
    for cha in ("HHZ", "HHN", "HHE"):
        url = f"https://service.iris.edu/fdsnws/dataselect/1/query?net=HV&sta=BYL&loc=--&cha={cha}&start={start}&end={end}"
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=45) as r:
            arr, nr, nok = decode_mseed_steim2(r.read())
        print(f"  HV.BYL.{cha}: {len(arr)} samples @ 100 Hz | Steim-2 checksum {nok}/{nr} bit-exact [{time.time()-t0:.1f}s]", flush=True)
        chs.append(arr)

    n_use = (min(len(c) for c in chs) // 25) * 25
    X4 = np.column_stack([c[:n_use].reshape(-1, 25).mean(axis=1) for c in chs])
    eh = wm.scan_event_horizon(X4, win=240, step=60, verbose=False)
    _m = lambda t: None if t is None else round(float(t) / 4.0 / 60.0, 2)

    print(
        f"\n  Blind 6-Face Horizon (M5.0 rupture at t=30.95 min):\n"
        f"    Composite Peak : Z={eh['peak_z']:.2f} @ t={_m(eh['peak_center_t'])} min ({eh['dominant_axis']} | {eh['dominant_gear']})\n"
        f"    Face-6 Coh     : Z={eh['peak_face6_coh_z']:.2f} ({eh['peak_face6_coh_gear']}) @ t={_m(eh['peak_face6_coh_t'])} min\n"
        f"    Face-6 Breath  : |Z|={eh['peak_face6_breath_z']:.2f} @ t={_m(eh['peak_face6_breath_t'])} min\n"
        f"    Face-6 Spatial : Z={eh['peak_face6_spatial_z']:.2f} @ t={_m(eh['peak_face6_spatial_t'])} min"
    )
    print(f"\nDone in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
