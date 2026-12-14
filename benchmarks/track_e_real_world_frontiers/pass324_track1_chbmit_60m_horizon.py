import os, sys, json, time, urllib.request
import numpy as np
from scipy.stats import mannwhitneyu

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import watchmaker_v60_core as wm

UA = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
OUT_DIR = os.environ.get("WATCHMAKER_OUT_DIR", os.path.join(os.path.dirname(__file__), "results"))
os.makedirs(OUT_DIR, exist_ok=True)


def auroc(neg, pos):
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
    """Zero-download HTTP Range random-access EDF reader for PhysioNet CHB-MIT."""

    def __init__(self, pid: str, fname: str):
        self.url = f"https://physionet.org/files/chbmit/1.0.0/{pid}/{fname}"
        # Resolve redirect once so Range requests go straight to final URL
        req = urllib.request.Request(self.url, headers={"User-Agent": UA, "Range": "bytes=0-255"})
        with urllib.request.urlopen(req, timeout=30) as r:
            self.final_url = r.geturl()
            hdr = r.read(256)
        self.n_bytes_hdr = int(hdr[184:192].decode("ascii").strip())
        self.n_records = int(hdr[236:244].decode("ascii").strip())
        self.rec_dur = float(hdr[244:252].decode("ascii").strip())
        self.ns = int(hdr[252:256].decode("ascii").strip())

        sh = self._fetch_range(256, 256 + self.ns * 256 - 1)
        def _field(offset, width):
            return [sh[offset + i * width : offset + (i + 1) * width].decode("ascii", errors="ignore").strip() for i in range(self.ns)]

        self.labels = _field(0, 16)
        self.pmin = np.array([float(x) for x in _field(self.ns * (16 + 80 + 8), 8)])
        self.pmax = np.array([float(x) for x in _field(self.ns * (16 + 80 + 8 + 8), 8)])
        self.dmin = np.array([float(x) for x in _field(self.ns * (16 + 80 + 8 + 16), 8)])
        self.dmax = np.array([float(x) for x in _field(self.ns * (16 + 80 + 8 + 24), 8)])
        self.n_samp = np.array([int(x) for x in _field(self.ns * (16 + 80 + 8 + 32 + 80), 8)])
        self.gains = (self.pmax - self.pmin) / (self.dmax - self.dmin + 1e-12)
        self.offsets = self.pmin - self.gains * self.dmin
        self.rec_samples_total = int(np.sum(self.n_samp))
        self.rec_bytes = self.rec_samples_total * 2
        self.ch_offsets = np.cumsum(np.concatenate([[0], self.n_samp]))
        self.dur_total = self.n_records * self.rec_dur

    def _fetch_range(self, b0: int, b1: int) -> bytes:
        for attempt in range(3):
            try:
                req = urllib.request.Request(self.final_url, headers={"User-Agent": UA, "Range": f"bytes={b0}-{b1}"})
                with urllib.request.urlopen(req, timeout=30) as r:
                    return r.read()
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(0.5 * (attempt + 1))

    def read_window(self, start_sec: int, dur_sec: int = 10, ch_idxs=(0, 4, 8, 12, 16, 17)):
        r0 = int(start_sec / self.rec_dur)
        n_rec_read = int(np.ceil(dur_sec / self.rec_dur))
        if r0 < 0 or r0 + n_rec_read > self.n_records:
            return None
        b0 = self.n_bytes_hdr + r0 * self.rec_bytes
        b1 = b0 + n_rec_read * self.rec_bytes - 1
        buf = self._fetch_range(b0, b1)
        if len(buf) < n_rec_read * self.rec_bytes:
            return None
        raw = np.frombuffer(buf[:n_rec_read * self.rec_bytes], dtype="<i2").reshape(n_rec_read, self.rec_samples_total)
        cols = []
        for ci in ch_idxs:
            if ci >= self.ns:
                continue
            seg = raw[:, self.ch_offsets[ci] : self.ch_offsets[ci + 1]].reshape(-1).astype(np.float64)
            cols.append(seg * self.gains[ci] + self.offsets[ci])
        if len(cols) < 4:
            return None
        X = np.column_stack(cols)
        # Check non-flat signal
        if np.any(np.std(X, axis=0) < 1e-8) or not np.all(np.isfinite(X)):
            return None
        # Strictly T-even 4-point block average: 256 Hz -> 64 Hz
        n4 = (len(X) // 4) * 4
        return X[:n4].reshape(-1, 4, X.shape[1]).mean(axis=1)


# 10 CHB-MIT patients: strictly separate seizure-free calm EDF vs seizure EDF (zero shared file!)
CASES = [
    ("chb01", "chb01_01.edf", "chb01_03.edf", 2996, 3036),
    ("chb02", "chb02_01.edf", "chb02_19.edf", 3369, 3378),
    ("chb03", "chb03_07.edf", "chb03_35.edf", 2592, 2656),
    ("chb05", "chb05_01.edf", "chb05_17.edf", 2451, 2571),
    ("chb06", "chb06_02.edf", "chb06_09.edf", 12500, 12516),
    ("chb07", "chb07_01.edf", "chb07_19.edf", 13688, 13831),
    ("chb08", "chb08_03.edf", "chb08_11.edf", 2988, 3122),
    ("chb09", "chb09_01.edf", "chb09_06.edf", 12231, 12295),
    ("chb10", "chb10_01.edf", "chb10_20.edf", 6888, 6958),
    ("chb14", "chb14_01.edf", "chb14_17.edf", 3239, 3259),
]

# Pre-ictal horizon grid (minutes before seizure onset):
# Every 5 min from -60 to -15, every 2 min from -14 to -6, every 1 min from -5 to -1
HORIZON_MINS = [60, 55, 50, 45, 40, 35, 30, 25, 20, 15, 12, 10, 8, 6, 5, 4, 3, 2, 1]

t0 = time.time()
print("=" * 100)
print("PASS 324 TRACK 1: 10-PATIENT CHB-MIT SCALP EEG & 60-MINUTE PRE-ICTAL HORIZON (ZERO TRAINING)")
print("=" * 100, flush=True)

pdata = {}
for pid, calm_fn, seiz_fn, s_start, s_end in CASES:
    try:
        edf_c = RemoteEDF(pid, calm_fn)
        edf_s = RemoteEDF(pid, seiz_fn)

        # Calm A (baseline: 6 windows of 10s in t=300..900s) & Calm B (held-out calm: 8 windows in t=1500..2300s)
        cA_times = np.linspace(300, min(900, int(edf_c.dur_total) - 1200), 6).astype(int)
        cB_times = np.linspace(min(1500, int(edf_c.dur_total) - 800), min(2400, int(edf_c.dur_total) - 30), 8).astype(int)
        calm_A = [w for t in cA_times if (w := edf_c.read_window(int(t), 10)) is not None]
        calm_B = [w for t in cB_times if (w := edf_c.read_window(int(t), 10)) is not None]

        # Pre-ictal horizon windows: exact minute offsets before s_start
        h_map = {}
        for m in HORIZON_MINS:
            t_sec = s_start - m * 60
            if t_sec >= 60:
                w = edf_s.read_window(int(t_sec), 10)
                if w is not None:
                    h_map[m] = w

        # Standard 1-10 min pre-ictal set (same definition as Pass 322/323)
        pre10_mins = [m for m in [10, 8, 6, 5, 4, 3, 2, 1] if m in h_map]
        pre_X = [h_map[m] for m in pre10_mins]

        # Active ictal windows
        ict_times = list(range(s_start, max(s_start + 1, s_end - 9), 10))[:6]
        ict_X = [w for t in ict_times if (w := edf_s.read_window(int(t), 10)) is not None]
        if not ict_X and s_end - s_start >= 6:
            w = edf_s.read_window(int(s_start), max(6, s_end - s_start))
            if w is not None:
                ict_X = [w]

        A_D = np.array([wm.eval_sym104_v60(x) for x in calm_A])
        B_D = np.array([wm.eval_sym104_v60(x) for x in calm_B])
        h_D = {m: wm.eval_sym104_v60(w) for m, w in h_map.items()}
        P_D = np.array([h_D[m] for m in pre10_mins])
        I_D = np.array([wm.eval_sym104_v60(x) for x in ict_X]) if ict_X else np.zeros((0, 104))

        # Self-aware baseline check at M=5
        sd_b = wm.whole_clock_state_distance(A_D[:5], B_D, base_recordings=calm_A[:5])
        sd_p = wm.whole_clock_state_distance(A_D[:5], P_D, base_recordings=calm_A[:5])
        au_p, _ = auroc(sd_b["arcsinh_shift"], sd_p["arcsinh_shift"])
        au_brk, _ = auroc(sd_b["breakout_ratio"], sd_p["breakout_ratio"])
        if len(I_D) >= 1:
            sd_i = wm.whole_clock_state_distance(A_D[:5], I_D, base_recordings=calm_A[:5])
            au_i, _ = auroc(sd_b["arcsinh_shift"], sd_i["arcsinh_shift"])
        else:
            au_i = float("nan")

        max_m = max(h_map.keys()) if h_map else 0
        print(f"  {pid} ({calm_fn} vs {seiz_fn} @{s_start}s, horizon=-{max_m}m) | "
              f"SNR={sd_b['baseline_snr']:.2f} geo_max={sd_b['baseline_geo_max_deg']:5.1f}° uns={str(sd_b['baseline_unsettled_warning']):5s} | "
              f"Pre10m: as={au_p:.3f} brk={au_brk:.3f} | Ictal: as={au_i:.3f} [{time.time()-t0:.1f}s]", flush=True)

        pdata[pid] = {
            "calm_fn": calm_fn, "seiz_fn": seiz_fn, "s_start": s_start, "s_end": s_end,
            "A_X": calm_A, "A_D": A_D, "B_D": B_D, "P_D": P_D, "I_D": I_D,
            "h_D": h_D, "pre_X": pre_X,
            "base_diag": {
                "snr": float(sd_b["baseline_snr"]),
                "rec": sd_b["recommended_metric"],
                "geo_max": float(sd_b["baseline_geo_max_deg"]),
                "oi": float(sd_b["baseline_oi_ratio"]),
                "unsettled": bool(sd_b["baseline_unsettled_warning"]),
            },
            "per_patient_M5": {"pre_as": au_p, "pre_brk": au_brk, "ict_as": au_i},
        }
    except Exception as e:
        print(f"  {pid}: ERROR {e}", flush=True)

# 1. Clone null check across all 10 patients' pre-ictal windows (2 per patient = 20 windows)
clone_X = [indep_phase_clone(d["pre_X"][k], seed=i * 10 + k) for i, d in enumerate(pdata.values()) for k in range(min(2, len(d["pre_X"])))]
ca = wm.watchmaker_v60_core_audit("CHBMIT_10Pat_CloneNull", clone_X, is_control=True, verbose=False)
print(f"\n  [Indep-Phase Clone Null ({len(clone_X)} pre-ictal windows across {len(pdata)} patients)] "
      f"SN96={ca['sn_inv_84']['verdict']} d={ca['sn_inv_84']['d']:+.2f} | Phase={ca['phase_regime']}", flush=True)

# 2. Aggregate 10-patient AUROC at M=1, 3, 5 (All 10 patients vs Settled-Only!)
print("\n  [10-Patient Aggregate Zero-Training Pre-Ictal (1-10m) & Active Ictal AUROC]", flush=True)
agg_out = {}
for subset_name, filter_uns in [("ALL_10_PATIENTS", False), ("SETTLED_BASELINES_ONLY", True)]:
    agg_out[subset_name] = {}
    pids_use = [p for p, d in pdata.items() if (not filter_uns) or (not d["base_diag"]["unsettled"])]
    print(f"  --- {subset_name} (n={len(pids_use)} patients: {pids_use}) ---")
    for M in [1, 3, 5]:
        pre_n, pre_p, pre_bn, pre_bp, ict_n, ict_p = [], [], [], [], [], []
        for pid in pids_use:
            d = pdata[pid]
            rc = wm.whole_clock_state_distance(d["A_D"][:M], d["B_D"], base_recordings=d["A_X"][:M])
            rp = wm.whole_clock_state_distance(d["A_D"][:M], d["P_D"], base_recordings=d["A_X"][:M])
            pre_n.extend(rc["arcsinh_shift"].tolist()); pre_p.extend(rp["arcsinh_shift"].tolist())
            pre_bn.extend(rc["breakout_ratio"].tolist()); pre_bp.extend(rp["breakout_ratio"].tolist())
            if len(d["I_D"]) > 0:
                ri = wm.whole_clock_state_distance(d["A_D"][:M], d["I_D"], base_recordings=d["A_X"][:M])
                ict_n.extend(rc["arcsinh_shift"].tolist()); ict_p.extend(ri["arcsinh_shift"].tolist())
        au_pa, p_pa = auroc(pre_n, pre_p)
        au_pb, p_pb = auroc(pre_bn, pre_bp)
        au_ia, p_ia = auroc(ict_n, ict_p)
        print(f"    M={M} | Pre-Ictal(1-10m): arcsinh={au_pa:.3f} (p={p_pa:.1e}), breakout={au_pb:.3f} (p={p_pb:.1e}) | Ictal: arcsinh={au_ia:.3f} (p={p_ia:.1e})", flush=True)
        agg_out[subset_name][f"M{M}"] = {
            "pre_as": au_pa, "p_pre_as": p_pa, "pre_brk": au_pb, "p_pre_brk": p_pb, "ict_as": au_ia, "p_ict_as": p_ia
        }

# 3. Minute-by-Minute 60-Minute Pre-Ictal Warning Horizon (M=5)
print("\n  [60-Minute Pre-Ictal Warning Horizon (M=5, Aggregate across all available patients at each minute)]", flush=True)
horizon_curve = []
for m in HORIZON_MINS:
    neg_as, pos_as, neg_brk, pos_brk = [], [], [], []
    n_pat = 0
    for pid, d in pdata.items():
        if m not in d["h_D"]:
            continue
        n_pat += 1
        rc = wm.whole_clock_state_distance(d["A_D"][:5], d["B_D"], base_recordings=d["A_X"][:5])
        rm = wm.whole_clock_state_distance(d["A_D"][:5], d["h_D"][m:m+1] if False else d["h_D"][m][None, :], base_recordings=d["A_X"][:5])
        neg_as.extend(rc["arcsinh_shift"].tolist()); pos_as.append(float(rm["arcsinh_shift"][0]))
        neg_brk.extend(rc["breakout_ratio"].tolist()); pos_brk.append(float(rm["breakout_ratio"][0]))
    au_a, p_a = auroc(neg_as, pos_as)
    au_b, p_b = auroc(neg_brk, pos_brk)
    print(f"    -{m:2d} min (n={n_pat:2d} pts) | arcsinh AUROC={au_a:.3f} (p={p_a:.1e}) mean={np.mean(pos_as):.3f} vs calm={np.mean(neg_as):.3f} | breakout AUROC={au_b:.3f}", flush=True)
    horizon_curve.append({
        "min_before": m, "n_patients": n_pat,
        "auroc_as": au_a, "p_as": p_a, "mean_pos_as": float(np.mean(pos_as)), "mean_calm_as": float(np.mean(neg_as)),
        "auroc_brk": au_b, "p_brk": p_b,
    })

# Save clean JSON
save_obj = {
    "n_patients": len(pdata),
    "clone_null": {"verdict": ca["sn_inv_84"]["verdict"], "d": float(ca["sn_inv_84"]["d"]), "phase": ca["phase_regime"]},
    "patients": {
        pid: {
            "calm_fn": d["calm_fn"], "seiz_fn": d["seiz_fn"], "s_start": d["s_start"], "s_end": d["s_end"],
            "base_diag": d["base_diag"], "per_patient_M5": d["per_patient_M5"],
        } for pid, d in pdata.items()
    },
    "aggregate": agg_out,
    "horizon_curve": horizon_curve,
}
with open(f"{OUT_DIR}/track1_chbmit_10patients.json", "w") as f:
    json.dump(save_obj, f, indent=2)

print(f"\nTrack 1 complete in {time.time() - t0:.1f}s!", flush=True)
