import os, sys, time
import numpy as np
from scipy.io import loadmat
from scipy.stats import mannwhitneyu, spearmanr

sys.path.insert(0, "/tmp/watchmaker_repo")
import watchmaker_v60_core as wm

def auroc(neg, pos):
    u = mannwhitneyu(pos, neg, alternative="two-sided")
    return float(u.statistic / (len(pos) * len(neg))), float(u.pvalue)

def read_edf_window(path: str, start_sec: int, dur_sec: int, ch_idxs=(0, 4, 8, 12, 16, 17)):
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
        cols = []
        for ci in ch_idxs:
            if ci >= ns: continue
            seg = raw[:, ch_offsets[ci] : ch_offsets[ci + 1]].reshape(-1).astype(np.float64)
            cols.append(seg * gains[ci] + offsets[ci])
        X = np.column_stack(cols)
        n4 = (len(X) // 4) * 4
        return X[:n4].reshape(-1, 4, X.shape[1]).mean(axis=1)

def run_mlp_regime(seed=0, mode="healthy", n_steps=1600, shift_start=600, shift_end=1200):
    rng = np.random.default_rng(seed)
    D_in, H, K = 8, 24, 4
    W_taskA = rng.normal(0, 1.2, (D_in, K))
    W_taskB = rng.normal(0, 1.2, (D_in, K))
    X_val = rng.normal(0, 1.0, (256, D_in))
    y_val = np.argmax(np.tanh(X_val @ W_taskA) + 0.25 * (X_val @ W_taskA), axis=1)
    W1 = rng.normal(0, 0.35, (D_in, H)); b1 = np.zeros(H)
    W2 = rng.normal(0, 0.35, (H, K)); b2 = np.zeros(K)
    telem = np.zeros((n_steps, 4), dtype=np.float64)
    acc_A = np.zeros(n_steps, dtype=np.float64)
    h_prev = np.zeros(H); B = 32; lr_base = 0.08
    for t in range(n_steps):
        alpha = min(1.0, (t - shift_start) / max(1, shift_end - shift_start)) if t >= shift_start else 0.0
        X = rng.normal(0, 1.0, (B, D_in))
        yA = np.argmax(np.tanh(X @ W_taskA) + 0.25 * (X @ W_taskA), axis=1)
        yB = np.argmax(np.tanh(X @ W_taskB) + 0.25 * (X @ W_taskB), axis=1)
        lr = lr_base
        if mode == "creeping_forget":
            n_b = int(round(B * 0.45 * alpha))
            y = yA.copy()
            if n_b > 0: y[:n_b] = yB[:n_b]
        elif mode == "slow_collapse":
            lr = lr_base * (1.0 + 3.5 * alpha)
            y = yA.copy()
            n_flip = int(round(B * 0.25 * alpha))
            if n_flip > 0: y[:n_flip] = (y[:n_flip] + 1) % K
        else:
            y = yA
        h = np.tanh(X @ W1 + b1)
        logits = h @ W2 + b2
        logits_s = logits - logits.max(axis=1, keepdims=True)
        ex = np.exp(logits_s); probs = ex / ex.sum(axis=1, keepdims=True)
        loss = -np.mean(np.log(probs[np.arange(B), y] + 1e-12))
        ent = -np.mean(np.sum(probs * np.log(probs + 1e-12), axis=1))
        dlogits = probs.copy(); dlogits[np.arange(B), y] -= 1.0; dlogits /= B
        dW2 = h.T @ dlogits; db2 = dlogits.sum(axis=0)
        dz1 = (dlogits @ W2.T) * (1.0 - h * h)
        dW1 = X.T @ dz1; db1 = dz1.sum(axis=0)
        gnorm = float(np.sqrt(np.sum(dW1**2) + np.sum(dW2**2) + np.sum(db1**2) + np.sum(db2**2)))
        h_mean = h.mean(axis=0); hdrift = float(np.linalg.norm(h_mean - h_prev)); h_prev = h_mean
        W1 -= lr * dW1; b1 -= lr * db1; W2 -= lr * dW2; b2 -= lr * db2
        telem[t] = [loss, ent, gnorm, hdrift]
        pred_v = np.argmax(np.tanh(X_val @ W1 + b1) @ W2 + b2, axis=1)
        acc_A[t] = float(np.mean(pred_v == y_val))
    return telem, acc_A

t0 = time.time()
print("=" * 96)
print("PASS 323 UNIFIED CERTIFICATION — WATCHMAKER v6.0.7 ACROSS ALL THREE REAL-WORLD FRONTIERS")
print("=" * 96)

core_src = open("/tmp/watchmaker_repo/watchmaker_v60_core.py").read()
core_main = core_src.split("def _self_test():")[0]
assert "np.random" not in core_main and "random." not in core_main, "RNG detected in core!"
print(f"[0] 0-RNG Core Audit: PASSED (0 RNG calls in {len(core_main.splitlines())} core lines)\n")

print("[1] TRACK 1 — CHB-MIT SCALP EEG (v6.0.7 Self-Aware Baseline Diagnostics @ M=5)")
EDF_DIR = "/tmp/pass322_data/chbmit"
EEG_CASES = [
    ("chb01",      "chb01_01.edf", "chb01_03.edf",  2996, 3036),
    ("chb02",      "chb02_01.edf", "chb02_16+.edf", 2972, 3053),
    ("chb03_POST", "chb03_05.edf", "chb03_02.edf",   731,  796),
    ("chb03_PRE",  "chb03_32.edf", "chb03_34.edf",  1982, 2029),
    ("chb05",      "chb05_01.edf", "chb05_13.edf",  1086, 1196),
]
for label, calm_fn, seiz_fn, s_start, s_end in EEG_CASES:
    p_calm = os.path.join(EDF_DIR, calm_fn)
    p_seiz = os.path.join(EDF_DIR, seiz_fn)
    calm_A = [read_edf_window(p_calm, t, 10) for t in range(300, 900, 60)]
    calm_B = [read_edf_window(p_calm, t, 10) for t in range(1800, 2400, 60)]
    pre_times = np.linspace(max(60, s_start - 600), s_start - 30, 10).astype(int)
    pre_W = [read_edf_window(p_seiz, int(t), 10) for t in pre_times]
    D_cA = np.array([wm.eval_sym104_v60(x) for x in calm_A[:5]])
    D_cB = np.array([wm.eval_sym104_v60(x) for x in calm_B])
    D_pre = np.array([wm.eval_sym104_v60(x) for x in pre_W])
    sd_c = wm.whole_clock_state_distance(D_cA, D_cB, base_recordings=calm_A[:5])
    sd_p = wm.whole_clock_state_distance(D_cA, D_pre, base_recordings=calm_A[:5])
    rec_m = sd_p["recommended_metric"]
    au_rec, p_rec = auroc(sd_c[rec_m], sd_p[rec_m])
    print(f"  {label:10s} | SNR={sd_p['baseline_snr']:.2f} | geo_max={sd_p['baseline_geo_max_deg']:5.1f}° | "
          f"O/I={sd_p['baseline_oi_ratio']:.2f} | unsettled={str(sd_p['baseline_unsettled_warning']):5s} | "
          f"rec={rec_m:13s} | Pre-Ictal AUROC={au_rec:.3f} (p={p_rec:.1e})")

print("\n[2] TRACK 2 — AI SYSTEMS (v6.0.7 Face-5 Event Horizon on Gradual Creeping Drift 600..1200)")
for lbl, mode in [("healthy", "healthy"), ("creeping_forget", "creeping_forget"), ("slow_collapse", "slow_collapse")]:
    arr, acc = run_mlp_regime(100, mode)
    eh = wm.scan_event_horizon(arr[200:], win=160, step=40, verbose=False)
    print(f"  {lbl:16s} | acc(599->1239)={acc[599]:.2f}->{acc[1239]:.2f} | "
          f"PeakZ={eh['peak_z']:.2f} @ step={eh['peak_center_t']+200:.0f} ({eh['dominant_axis']}) | "
          f"GeoZ={eh['peak_geodesic_z']:.2f} @ step={eh['peak_geodesic_t']+200:.0f} | "
          f"SLIP_Z={eh['peak_slip_z']:.2f} @ step={eh['peak_slip_t']+200:.0f}")

print("\n[3] TRACK 3 — NASA LI-ION BATTERIES (v6.0.7 Self-Aware Baseline Diagnostics @ M=5)")
def load_nasa(cell):
    mat = loadmat(f"/tmp/pass322_data/nasa_battery/{cell}.mat", simplify_cells=True)
    trajs, caps = [], []
    for c in mat[cell]["cycle"]:
        if c["type"] != "discharge": continue
        d = c["data"]
        V = np.asarray(d["Voltage_measured"], float).ravel()
        I = np.asarray(d["Current_measured"], float).ravel()
        T = np.asarray(d["Temperature_measured"], float).ravel()
        cap = float(np.asarray(d["Capacity"]).ravel()[0])
        if len(V) < 80 or not np.isfinite(cap): continue
        X = np.column_stack([V, I, T])
        if np.all(np.isfinite(X)):
            t_old = np.linspace(0.0, 1.0, len(X)); t_new = np.linspace(0.0, 1.0, 160)
            trajs.append(np.column_stack([np.interp(t_new, t_old, X[:, j]) for j in range(3)]))
            caps.append(cap)
    return trajs, np.array(caps, float)

for cell in ["B0005", "B0006", "B0007", "B0018"]:
    trajs, caps = load_nasa(cell)
    soh = caps / caps[0]
    D_all = np.array([wm.eval_sym104_v60(x) for x in trajs])
    for start in [0, 5, 15]:
        sd = wm.whole_clock_state_distance(D_all[start:start+5], D_all[start+5:], base_recordings=trajs[start:start+5])
        soh_q = soh[start+5:]
        rec_m = sd["recommended_metric"]
        r_rec, _ = spearmanr(sd[rec_m], -soh_q)
        idx_hi = np.where(soh_q >= 0.90)[0]
        idx_pre = np.where((soh_q >= 0.75) & (soh_q <= 0.85))[0]
        au_rec, _ = auroc(sd[rec_m][idx_hi], sd[rec_m][idx_pre])
        print(f"  {cell} start={start:2d} | SNR={sd['baseline_snr']:5.2f} | geo_max={sd['baseline_geo_max_deg']:4.1f}° | "
              f"O/I={sd['baseline_oi_ratio']:.2f} | unsettled={str(sd['baseline_unsettled_warning']):5s} | "
              f"rec={rec_m:12s} | r={r_rec:+.3f} | Pre-EOL AUROC={au_rec:.3f}")

print(f"\nUnified Pass 323 certification complete in {time.time()-t0:.1f}s!")
