import os, sys, time, urllib.request
import numpy as np
from scipy.stats import mannwhitneyu

sys.path.insert(0, "/tmp/watchmaker_repo")
import watchmaker_v60_core as wm

UA = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
EDF_DIR = "/tmp/pass322_data/chbmit"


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


def download_edf(pid: str, fname: str) -> str:
    dst = os.path.join(EDF_DIR, fname)
    if os.path.exists(dst) and os.path.getsize(dst) > 100000:
        return dst
    url = f"https://physionet.org/files/chbmit/1.0.0/{pid}/{fname}"
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=90) as r, open(dst, "wb") as f:
        while True:
            ch = r.read(1 << 19)
            if not ch:
                break
            f.write(ch)
    return dst


def read_edf_window(path: str, start_sec: int, dur_sec: int, ch_idxs=(0, 4, 8, 12, 16, 17)):
    """Fast pure-Python random-access EDF reader (reads only the requested [start_sec : start_sec+dur_sec])."""
    with open(path, "rb") as f:
        hdr = f.read(256)
        n_bytes_hdr = int(hdr[184:192].decode("ascii").strip())
        n_records = int(hdr[236:244].decode("ascii").strip())
        rec_dur = float(hdr[244:252].decode("ascii").strip())
        ns = int(hdr[252:256].decode("ascii").strip())
        sh = f.read(ns * 256)

        def _field(offset, width):
            return [sh[offset + i * width : offset + (i + 1) * width].decode("ascii", errors="ignore").strip() for i in range(ns)]

        pmin = np.array([float(x) for x in _field(ns * (16 + 80 + 8), 8)])
        pmax = np.array([float(x) for x in _field(ns * (16 + 80 + 8 + 8), 8)])
        dmin = np.array([float(x) for x in _field(ns * (16 + 80 + 8 + 16), 8)])
        dmax = np.array([float(x) for x in _field(ns * (16 + 80 + 8 + 24), 8)])
        n_samp = np.array([int(x) for x in _field(ns * (16 + 80 + 8 + 32 + 80), 8)])
        gains = (pmax - pmin) / (dmax - dmin + 1e-12)
        offsets = pmin - gains * dmin

        rec_samples_total = int(np.sum(n_samp))
        rec_bytes = rec_samples_total * 2
        r0 = int(start_sec / rec_dur)
        n_rec_read = int(np.ceil(dur_sec / rec_dur))
        if r0 < 0 or r0 + n_rec_read > n_records:
            return None

        f.seek(n_bytes_hdr + r0 * rec_bytes)
        raw = np.frombuffer(f.read(n_rec_read * rec_bytes), dtype="<i2").reshape(n_rec_read, rec_samples_total)

        ch_offsets = np.cumsum(np.concatenate([[0], n_samp]))
        fs = int(round(n_samp[ch_idxs[0]] / rec_dur))
        cols = []
        for ci in ch_idxs:
            if ci >= ns:
                continue
            seg = raw[:, ch_offsets[ci] : ch_offsets[ci + 1]].reshape(-1).astype(np.float64)
            cols.append(seg * gains[ci] + offsets[ci])
        X = np.column_stack(cols)
        # Symmetric 4-point block average 256 Hz -> 64 Hz (preserves delta/theta/alpha/beta/gamma up to 32 Hz!)
        n4 = (len(X) // 4) * 4
        return X[:n4].reshape(-1, 4, X.shape[1]).mean(axis=1)


t0 = time.time()
print("=" * 96)
print("PASS 322 TRACK 1: REAL 256 Hz -> 64 Hz CHB-MIT SCALP EEG PRE-ICTAL SEIZURE WARNING (ZERO TRAINING)")
print("=" * 96, flush=True)

# 4 patients: completely separate seizure-free calm EDF vs seizure EDF (zero shared file!)
CASES = [
    ("chb01", "chb01_01.edf", "chb01_03.edf", 2996, 3036),
    ("chb02", "chb02_01.edf", "chb02_16+.edf", 2972, 3053),
    ("chb03", "chb03_05.edf", "chb03_02.edf", 731, 796),
    ("chb05", "chb05_01.edf", "chb05_13.edf", 1086, 1196),
]

# Download and extract 10-second windows (640 samples @ 64 Hz, 6 bipolar scalp channels across frontal/central/parietal!)
pdata = {}
for pid, calm_fn, seiz_fn, s_start, s_end in CASES:
    p_calm = download_edf(pid, calm_fn)
    p_seiz = download_edf(pid, seiz_fn)
    print(f"  Loaded {pid}: calm={calm_fn} | seiz={seiz_fn} (onset={s_start}s..{s_end}s) [{time.time()-t0:.1f}s]", flush=True)

    # Calm A (baseline: t=300..900s, 10 windows of 10s spaced 60s) & Calm B (held-out calm: t=1800..2400s, 10 windows)
    calm_A = [read_edf_window(p_calm, t, 10) for t in range(300, 900, 60)]
    calm_B = [read_edf_window(p_calm, t, 10) for t in range(1800, 2400, 60)]
    calm_A = [x for x in calm_A if x is not None and np.all(np.isfinite(x))]
    calm_B = [x for x in calm_B if x is not None and np.all(np.isfinite(x))]

    # Pre-Ictal: 10 windows of 10s spanning 10 min -> 1 min BEFORE seizure onset!
    pre_t0 = max(60, s_start - 600)
    pre_times = np.linspace(pre_t0, s_start - 30, 10).astype(int)
    pre_X = [read_edf_window(p_seiz, int(t), 10) for t in pre_times]
    pre_X = [x for x in pre_X if x is not None and np.all(np.isfinite(x))]

    # Active Ictal: 10s windows inside seizure
    ict_times = list(range(s_start, max(s_start + 1, s_end - 9), 10))
    ict_X = [read_edf_window(p_seiz, int(t), 10) for t in ict_times]
    ict_X = [x for x in ict_X if x is not None and np.all(np.isfinite(x))]

    pdata[pid] = {
        "A_X": calm_A, "A_D": np.array([wm.eval_sym104_v60(x) for x in calm_A]),
        "B_X": calm_B, "B_D": np.array([wm.eval_sym104_v60(x) for x in calm_B]),
        "P_X": pre_X,  "P_D": np.array([wm.eval_sym104_v60(x) for x in pre_X]),
        "I_X": ict_X,  "I_D": np.array([wm.eval_sym104_v60(x) for x in ict_X]),
    }

# Clone Null Check across all patients' pre-ictal windows
all_pre_clones = [indep_phase_clone(x, seed=i) for i, x in enumerate(sum([d["P_X"][:4] for d in pdata.values()], []))]
ca = wm.watchmaker_v60_core_audit("CHBMIT_PreIctal_CloneNull", all_pre_clones, is_control=True, verbose=False)
print(f"\n  [Indep-Phase Clone Null (16 pre-ictal EEG windows)] SN96={ca['sn_inv_84']['verdict']} d={ca['sn_inv_84']['d']:+.2f} | Phase={ca['phase_regime']}", flush=True)

# Aggregate Zero-Training Pre-Ictal (1-10 min BEFORE seizure!) and Active Ictal AUROCs across M=1, 3, 5, All
print("\n  [Zero-Training Pre-Ictal Warning (1-10 min BEFORE Seizure) vs Held-Out Calm (G_SelfScale)]", flush=True)
for M in [1, 3, 5, None]:
    agg_pre = {k: ([], []) for k in ["arcsinh_shift", "l4_shift", "geodesic_deg"]}
    agg_ict = {k: ([], []) for k in ["arcsinh_shift", "l4_shift", "geodesic_deg"]}
    for pid, d in pdata.items():
        bX = d["A_X"][:M] if M is not None else d["A_X"]
        bD = d["A_D"][:M] if M is not None else d["A_D"]
        rc = wm.whole_clock_state_distance(bD, d["B_D"], base_recordings=bX)
        rp = wm.whole_clock_state_distance(bD, d["P_D"], base_recordings=bX)
        ri = wm.whole_clock_state_distance(bD, d["I_D"], base_recordings=bX)
        for k in agg_pre:
            agg_pre[k][0].extend(rc[k].tolist()); agg_pre[k][1].extend(rp[k].tolist())
            agg_ict[k][0].extend(rc[k].tolist()); agg_ict[k][1].extend(ri[k].tolist())
    lbl = "All" if M is None else f"M={M}"
    au_pa, p_pa = auroc(*agg_pre["arcsinh_shift"])
    au_pl, p_pl = auroc(*agg_pre["l4_shift"])
    au_pg, p_pg = auroc(*agg_pre["geodesic_deg"])
    au_ia, p_ia = auroc(*agg_ict["arcsinh_shift"])
    au_il, p_il = auroc(*agg_ict["l4_shift"])
    print(f"    {lbl:4s} | PRE-ICTAL: arcsinh={au_pa:.3f} (p={p_pa:.1e}), L4={au_pl:.3f} (p={p_pl:.1e}), Geo={au_pg:.3f} | ICTAL: arcsinh={au_ia:.3f} (p={p_ia:.1e}), L4={au_il:.3f}", flush=True)

# Per-patient breakdown at M=3 (Pre-Ictal & Ictal)
print("\n  [Per-Patient Breakdown at M=3 Calm Baseline Windows]", flush=True)
for pid, d in pdata.items():
    rc = wm.whole_clock_state_distance(d["A_D"][:3], d["B_D"], base_recordings=d["A_X"][:3])
    rp = wm.whole_clock_state_distance(d["A_D"][:3], d["P_D"], base_recordings=d["A_X"][:3])
    ri = wm.whole_clock_state_distance(d["A_D"][:3], d["I_D"], base_recordings=d["A_X"][:3])
    au_pa, _ = auroc(rc["arcsinh_shift"], rp["arcsinh_shift"])
    au_pl, _ = auroc(rc["l4_shift"], rp["l4_shift"])
    au_ia, _ = auroc(rc["arcsinh_shift"], ri["arcsinh_shift"])
    print(f"    {pid} | Pre-Ictal: arcsinh={au_pa:.3f}, L4={au_pl:.3f} | Active Ictal: arcsinh={au_ia:.3f}", flush=True)

print(f"\nTrack 1 complete in {time.time()-t0:.1f}s!", flush=True)
