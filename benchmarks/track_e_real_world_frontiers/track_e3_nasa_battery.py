import os, sys, time
import numpy as np
from scipy.io import loadmat
from scipy.stats import spearmanr, mannwhitneyu

sys.path.insert(0, "/tmp/watchmaker_repo")
import watchmaker_v60_core as wm

def load_nasa(cell):
    mat = loadmat(f"/tmp/pass322_data/nasa_battery/{cell}.mat", simplify_cells=True)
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
            Xr = np.column_stack([np.interp(t_new, t_old, X[:, j]) for j in range(3)])
            trajs.append(Xr)
            caps.append(cap)
    return trajs, np.array(caps, dtype=np.float64)

def auroc(pos, neg):
    if len(pos) < 3 or len(neg) < 3:
        return float("nan")
    u = mannwhitneyu(pos, neg, alternative="two-sided").statistic
    return u / (len(pos) * len(neg))

def baseline_diagnostics(D_base, recs_base):
    B = np.nan_to_num(D_base[:, wm.SN_INV_96], nan=0.0, posinf=0.0, neginf=0.0)
    M = len(B)
    med = np.median(B, axis=0)
    dev = B - med
    mad_s = np.median(np.abs(dev), axis=0) * 1.4826
    rms_s = np.sqrt(np.mean(dev * dev, axis=0))
    outer_sc = np.hypot(mad_s, 0.25 * rms_s)
    int_sc = np.sqrt(np.mean([wm.whole_clock_self_scale(x, idxs=wm.SN_INV_96) ** 2 for x in recs_base], axis=0))
    # Ratio of outer to internal fluctuation (median across active channels where int_sc > 1e-6)
    active = int_sc > 1e-6
    oi_ratio = float(np.median(outer_sc[active] / int_sc[active])) if np.any(active) else float("nan")
    # Geodesic spread among baseline windows
    u0 = med / (np.linalg.norm(med) + 1e-12)
    Ub = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-12)
    geo_b = np.degrees(np.arccos(np.clip(Ub @ u0, -1.0, 1.0)))
    geo_med = float(np.median(geo_b))
    geo_max = float(np.max(geo_b))
    # First-vs-last baseline jump in self-scaled arcsinh
    sd_self = wm.whole_clock_state_distance(D_base[:1], D_base[-1:], base_recordings=recs_base[:1])
    jump_1_M = float(sd_self["arcsinh_shift"][0])
    return oi_ratio, geo_med, geo_max, jump_1_M

print("=== PASS 323 EXP 1: NASA BATTERIES — POST-FORMATION ANCHOR & BASELINE STABILITY ===")
for cell in ["B0005", "B0006", "B0007", "B0018"]:
    trajs, caps = load_nasa(cell)
    soh = caps / caps[0]
    D_all = np.array([wm.eval_sym104_v60(x) for x in trajs])
    print(f"\n[{cell}] (n={len(trajs)}, cap {caps[0]:.3f}->{caps[-1]:.3f} Ah)")
    for start in [0, 5, 10, 15]:
        M = 5
        D_b = D_all[start:start+M]
        R_b = trajs[start:start+M]
        D_q = D_all[start+M:]
        soh_q = soh[start+M:]
        oi, gmed, gmax, j1m = baseline_diagnostics(D_b, R_b)
        sd = wm.whole_clock_state_distance(D_b, D_q, base_recordings=R_b)
        r_as, _ = spearmanr(sd["arcsinh_shift"], -soh_q)
        r_l4, _ = spearmanr(sd["l4_shift"], -soh_q)
        r_geo, _ = spearmanr(sd["geodesic_deg"], -soh_q)
        idx_hi = np.where(soh_q >= 0.90)[0]
        idx_pre = np.where((soh_q >= 0.75) & (soh_q <= 0.85))[0]
        au_as = auroc(sd["arcsinh_shift"][idx_pre], sd["arcsinh_shift"][idx_hi])
        au_l4 = auroc(sd["l4_shift"][idx_pre], sd["l4_shift"][idx_hi])
        au_geo = auroc(sd["geodesic_deg"][idx_pre], sd["geodesic_deg"][idx_hi])
        print(f"  start={start:2d} (M=5) | base: O/I={oi:.2f}, geo_med={gmed:.1f}°, geo_max={gmax:.1f}°, jump1->5={j1m:.2f} | "
              f"r(as)={r_as:+.3f} r(L4)={r_l4:+.3f} r(Geo)={r_geo:+.3f} | Pre-EOL: as={au_as:.3f} L4={au_l4:.3f} Geo={au_geo:.3f}")

    # Also inspect B0007 cycle-by-cycle geodesic angle from cycle 15 (settled mid-early) to see exact formation duration
    if cell == "B0007":
        sd15 = wm.whole_clock_state_distance(D_all[15:20], D_all[:30], base_recordings=trajs[15:20])
        print("  B0007 cycles 0..29 distance from settled anchor [15:20] (arcsinh / geo_deg):")
        for k in range(25):
            print(f"    cyc {k:2d} (SOH={soh[k]:.3f}): arcsinh={sd15['arcsinh_shift'][k]:.3f}, L4={sd15['l4_shift'][k]:.2f}, geo={sd15['geodesic_deg'][k]:.1f}°")
