import os, sys, json, time
import numpy as np
from scipy.io import loadmat
from scipy.stats import spearmanr, mannwhitneyu
from scipy.ndimage import median_filter

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import watchmaker_v60_core as wm

DATA_DIR = os.environ.get("NASA_BATTERY_DIR", os.path.join(os.path.dirname(__file__), "data", "nasa_battery"))
OUT_DIR = os.environ.get("WATCHMAKER_OUT_DIR", os.path.join(os.path.dirname(__file__), "results"))
os.makedirs(OUT_DIR, exist_ok=True)


def load_nasa(cell):
    mat = loadmat(f"{DATA_DIR}/{cell}.mat", simplify_cells=True)
    trajs, caps, durs = [], [], []
    for c in mat[cell]["cycle"]:
        if c["type"] != "discharge":
            continue
        d = c["data"]
        V = np.asarray(d["Voltage_measured"], dtype=np.float64).ravel()
        I = np.asarray(d["Current_measured"], dtype=np.float64).ravel()
        T = np.asarray(d["Temperature_measured"], dtype=np.float64).ravel()
        tm = np.asarray(d["Time"], dtype=np.float64).ravel()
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
            durs.append(float(tm[-1] - tm[0]))
    return trajs, np.array(caps, dtype=np.float64), np.array(durs, dtype=np.float64)


def find_capacity_knee(caps, start_idx=10):
    """Ground-truth capacity knee via:
    1) Continuous 2-segment piecewise linear fit (Bacon-Watts hinge) on smoothed capacity[start_idx:]
    2) Kneedle max perpendicular distance above chord from start_idx to end
    """
    y_raw = caps[start_idx:]
    y = median_filter(y_raw, size=5, mode="nearest")
    n = len(y)
    x = np.arange(n, dtype=np.float64)

    # 1. Piecewise continuous 2-line hinge: y ~ a + b1*x + b2*max(0, x - k)
    best_sse = np.inf
    best_k = 0
    best_slopes = (0.0, 0.0)
    for k in range(10, n - 15):
        h = np.maximum(0.0, x - k)
        A = np.column_stack([np.ones(n), x, h])
        coef, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
        # Require slope steepening (b2 < 0)
        if coef[2] >= 0:
            continue
        pred = A @ coef
        sse = float(np.sum((y - pred) ** 2))
        if sse < best_sse:
            best_sse = sse
            best_k = k
            best_slopes = (float(coef[1]), float(coef[1] + coef[2]))

    # 2. Kneedle (max perpendicular distance above chord)
    xn = x / (x[-1] + 1e-12)
    yn = (y - y[-1]) / (y[0] - y[-1] + 1e-12)
    # Chord from (0, 1) to (1, 0): yn + xn - 1 = 0, distance proportional to yn + xn - 1
    dist = yn + xn - 1.0
    k_chord = int(np.argmax(dist))

    return {
        "knee_pw": int(start_idx + best_k),
        "knee_chord": int(start_idx + k_chord),
        "slope_before": best_slopes[0],
        "slope_after": best_slopes[1],
        "slope_ratio": float(best_slopes[1] / (best_slopes[0] - 1e-12)),
    }


def detect_rebounds(caps, thresh=0.015):
    """Identify rest-period capacity rebound cycles (cap[i] - cap[i-1] > thresh Ah)."""
    diffs = np.diff(caps, prepend=caps[0])
    return np.where(diffs > thresh)[0].tolist()


t0 = time.time()
print("=" * 100)
print("PASS 324 TRACK 3: NASA AMES LI-ION BATTERY RAPID-FADE KNEE PREDICTION (BLIND TO CAPACITY & DURATION)")
print("=" * 100, flush=True)

summary = {}

for cell in ["B0005", "B0006", "B0007", "B0018"]:
    trajs, caps, durs = load_nasa(cell)
    n = len(trajs)
    soh = caps / caps[0]
    knee = find_capacity_knee(caps, start_idx=10)
    rebounds = detect_rebounds(caps, thresh=0.015)
    eol80 = int(np.where(soh <= 0.80)[0][0]) if np.any(soh <= 0.80) else None
    eol75 = int(np.where(soh <= 0.75)[0][0]) if np.any(soh <= 0.75) else None

    # Compute whole-clock vectors for all cycles
    D_all = np.array([wm.eval_sym104_v60(x) for x in trajs])

    # 1. Anchored to settled post-formation baseline [15:20]
    anc_start = 15
    M = 5
    sd_anc = wm.whole_clock_state_distance(
        D_all[anc_start:anc_start + M], D_all, base_recordings=trajs[anc_start:anc_start + M]
    )

    # 2. Strictly causal rolling cycle-to-cycle telemetry (window W=5)
    # At cycle c (c >= 10), compare current cycle c against immediate trailing 5 cycles [c-5:c]
    # AND compute live O/I, geo_max, unsettled, breakout_ratio on [c-5:c]
    W = 5
    live_oi = np.full(n, np.nan)
    live_gmax = np.full(n, np.nan)
    live_unsettled = np.zeros(n, dtype=bool)
    live_step_as = np.full(n, np.nan)
    live_step_geo = np.full(n, np.nan)
    live_step_brk = np.full(n, np.nan)
    live_step_l4 = np.full(n, np.nan)

    # Also compare trailing 5 cycles [c-4:c+1] against slightly older local baseline [c-14:c-9] (medium-horizon local drift)
    local_drift_as = np.full(n, np.nan)
    local_drift_geo = np.full(n, np.nan)
    local_drift_brk = np.full(n, np.nan)

    for c in range(W, n):
        sd_c = wm.whole_clock_state_distance(
            D_all[c - W:c], D_all[c:c + 1], base_recordings=trajs[c - W:c]
        )
        live_oi[c] = sd_c["baseline_oi_ratio"]
        live_gmax[c] = sd_c["baseline_geo_max_deg"]
        live_unsettled[c] = bool(sd_c["baseline_unsettled_warning"])
        live_step_as[c] = float(sd_c["arcsinh_shift"][0])
        live_step_geo[c] = float(sd_c["geodesic_deg"][0])
        live_step_brk[c] = float(sd_c["breakout_ratio"][0])
        live_step_l4[c] = float(sd_c["l4_shift"][0])

        if c >= 15:
            sd_loc = wm.whole_clock_state_distance(
                D_all[c - 15:c - 10], D_all[c:c + 1], base_recordings=trajs[c - 15:c - 10]
            )
            local_drift_as[c] = float(sd_loc["arcsinh_shift"][0])
            local_drift_geo[c] = float(sd_loc["geodesic_deg"][0])
            local_drift_brk[c] = float(sd_loc["breakout_ratio"][0])

    # 3. Look THROUGH the clock: which specific SN_INV_96 gears move most BEFORE the knee vs at/after knee?
    k_pw = knee["knee_pw"]
    B_anc = D_all[anc_start:anc_start + M, wm.SN_INV_96]
    med_anc = np.median(B_anc, axis=0)
    int_sc = np.sqrt(np.mean([wm.whole_clock_self_scale(x, idxs=wm.SN_INV_96) ** 2 for x in trajs[anc_start:anc_start + M]], axis=0))
    mad_s = np.median(np.abs(B_anc - med_anc), axis=0) * 1.4826
    rms_s = np.sqrt(np.mean((B_anc - med_anc) ** 2, axis=0))
    scale_anc = np.maximum(np.hypot(mad_s, 0.25 * rms_s), int_sc) + 1e-12
    Z_all = (D_all[:, wm.SN_INV_96] - med_anc) / scale_anc  # signed self-scaled shift per gear

    # Pre-knee window: [k_pw - 15 : k_pw] vs Early settled [20 : min(35, k_pw - 15)]
    pre_win = np.abs(Z_all[max(22, k_pw - 12):k_pw]).mean(axis=0)
    early_win = np.abs(Z_all[20:max(25, min(32, k_pw - 12))]).mean(axis=0)
    gear_jump = pre_win - early_win
    top_gears_idx = np.argsort(gear_jump)[::-1][:5]
    top_gears = [(wm.SYM104_LABELS[wm.SN_INV_96[i]], float(early_win[i]), float(pre_win[i])) for i in top_gears_idx]

    # 4. Causal Online Knee Inflection Warning:
    # Check when anchored geodesic_deg, anchored breakout_ratio, and causal local_drift_brk / live_oi cross robust thresholds
    # Use strictly causal early settled reference [20:30] to set a 3-MAD threshold (zero future leakage!)
    ref_sl = slice(20, min(32, max(26, k_pw - 10)))

    def causal_first_trigger(arr, ref_slice, k_mad=3.5, consec=2, min_c=25):
        ref = arr[ref_slice]
        ref = ref[np.isfinite(ref)]
        if len(ref) < 3:
            return None, np.nan
        med = float(np.median(ref))
        mad = float(np.median(np.abs(ref - med)) * 1.4826)
        thr = med + k_mad * max(mad, 0.10 * abs(med) + 1e-6)
        run = 0
        for c in range(max(min_c, ref_slice.stop), len(arr)):
            if np.isfinite(arr[c]) and arr[c] > thr:
                run += 1
                if run >= consec:
                    return int(c - consec + 1), thr
            else:
                run = 0
        return None, thr

    trig_geo, thr_geo = causal_first_trigger(sd_anc["geodesic_deg"], ref_sl, k_mad=3.5, consec=2)
    trig_as, thr_as = causal_first_trigger(sd_anc["arcsinh_shift"], ref_sl, k_mad=3.5, consec=2)
    trig_brk, thr_brk = causal_first_trigger(sd_anc["breakout_ratio"], ref_sl, k_mad=3.5, consec=2)
    trig_loc_brk, thr_loc_brk = causal_first_trigger(local_drift_brk, ref_sl, k_mad=3.0, consec=2)
    trig_loc_geo, thr_loc_geo = causal_first_trigger(local_drift_geo, ref_sl, k_mad=3.0, consec=2)
    trig_oi, thr_oi = causal_first_trigger(live_oi, ref_sl, k_mad=3.0, consec=2)

    # Check if live_step_as / live_oi spikes at rest-rebound cycles!
    reb_mask = np.zeros(n, dtype=bool)
    for r in rebounds:
        if r >= 10:
            reb_mask[r] = True
    non_reb_mask = np.ones(n, dtype=bool)
    non_reb_mask[:10] = False
    non_reb_mask[reb_mask] = False
    if np.sum(reb_mask) >= 2:
        au_reb_as = mannwhitneyu(live_step_as[reb_mask], live_step_as[non_reb_mask], alternative="two-sided").statistic / (np.sum(reb_mask) * np.sum(non_reb_mask))
        au_reb_brk = mannwhitneyu(live_step_brk[reb_mask], live_step_brk[non_reb_mask], alternative="two-sided").statistic / (np.sum(reb_mask) * np.sum(non_reb_mask))
    else:
        au_reb_as = au_reb_brk = float("nan")

    # Correlation of anchored & local metrics with instantaneous fade rate (-dCap/dc)
    cap_smooth = median_filter(caps, size=5, mode="nearest")
    fade_rate = -np.gradient(cap_smooth)
    valid = np.isfinite(live_oi) & (np.arange(n) >= 20)
    r_oi_fade, _ = spearmanr(live_oi[valid], fade_rate[valid])
    r_locgeo_fade, _ = spearmanr(local_drift_geo[valid], fade_rate[valid])
    r_ancgeo_soh, _ = spearmanr(sd_anc["geodesic_deg"][20:], -soh[20:])

    print(f"\n[{cell}] n={n} cycles | Cap {caps[0]:.3f}->{caps[-1]:.3f} Ah | EOL80={eol80} | EOL75={eol75}")
    print(f"  Ground-Truth Knee : PW-Hinge = cyc {k_pw} (slope {knee['slope_before']*1000:.2f} -> {knee['slope_after']*1000:.2f} mAh/cyc, {knee['slope_ratio']:.2f}x) | Kneedle = cyc {knee['knee_chord']}")
    print(f"  Anchor [15:20]    : SNR={sd_anc['baseline_snr']:.2f} ({sd_anc['recommended_metric']}), O/I={sd_anc['baseline_oi_ratio']:.2f}, geo_max={sd_anc['baseline_geo_max_deg']:.1f}°, unsettled={sd_anc['baseline_unsettled_warning']}")
    print(f"  Causal Triggers (ref=[20:{ref_sl.stop}], 2-consec > 3.5 MAD) vs PW-Knee (cyc {k_pw}):")
    for name, trig, thr in [
        ("Anc Geodesic", trig_geo, thr_geo),
        ("Anc Arcsinh", trig_as, thr_as),
        ("Anc Breakout", trig_brk, thr_brk),
        ("Local 10-cyc Geo", trig_loc_geo, thr_loc_geo),
        ("Local 10-cyc Brk", trig_loc_brk, thr_loc_brk),
        ("Live 5-cyc O/I", trig_oi, thr_oi),
    ]:
        lead = (k_pw - trig) if trig is not None else None
        lead_str = f"{lead:+d} cyc BEFORE knee" if (lead is not None and lead >= 0) else (f"{-lead} cyc AFTER knee" if lead is not None else "no trigger")
        print(f"    {name:18s}: cyc={str(trig):>4s} (thr={thr:6.2f}) -> {lead_str}")
    print(f"  Rebound Cycles (n={int(np.sum(reb_mask))}: {rebounds[:8]}): Live 1-step arcsinh AUROC={au_reb_as:.3f} | breakout AUROC={au_reb_brk:.3f}")
    print(f"  Spearman vs Fade Rate: live O/I r={r_oi_fade:+.3f} | local Geo r={r_locgeo_fade:+.3f} | Anc Geo vs -SOH r={r_ancgeo_soh:+.3f}")
    print(f"  Top Pre-Knee Gears (early -> pre-knee |Z|):")
    for gname, e_v, p_v in top_gears:
        print(f"    {gname:38s}: {e_v:5.2f} -> {p_v:5.2f}")

    summary[cell] = {
        "n": n, "eol80": eol80, "eol75": eol75,
        "knee": knee, "rebounds": rebounds,
        "triggers": {
            "anc_geo": trig_geo, "anc_as": trig_as, "anc_brk": trig_brk,
            "loc_geo": trig_loc_geo, "loc_brk": trig_loc_brk, "live_oi": trig_oi,
        },
        "rebound_auroc": {"live_step_as": float(au_reb_as), "live_step_brk": float(au_reb_brk)},
        "spearman": {"oi_fade": float(r_oi_fade), "locgeo_fade": float(r_locgeo_fade), "ancgeo_soh": float(r_ancgeo_soh)},
        "top_pre_knee_gears": top_gears,
        "series": {
            "caps": caps.tolist(), "soh": soh.tolist(),
            "anc_geo": sd_anc["geodesic_deg"].tolist(),
            "anc_as": sd_anc["arcsinh_shift"].tolist(),
            "anc_brk": sd_anc["breakout_ratio"].tolist(),
            "live_oi": [None if np.isnan(v) else float(v) for v in live_oi],
            "live_step_as": [None if np.isnan(v) else float(v) for v in live_step_as],
            "local_drift_geo": [None if np.isnan(v) else float(v) for v in local_drift_geo],
            "local_drift_brk": [None if np.isnan(v) else float(v) for v in local_drift_brk],
        }
    }

with open(f"{OUT_DIR}/track3_battery_knee.json", "w") as f:
    json.dump(summary, f, indent=2)
print(f"\nTrack 3 complete in {time.time() - t0:.1f}s!", flush=True)
