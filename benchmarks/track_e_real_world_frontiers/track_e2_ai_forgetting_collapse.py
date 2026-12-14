import sys, time
import numpy as np
from scipy.stats import mannwhitneyu, spearmanr

sys.path.insert(0, "/tmp/watchmaker_repo")
import watchmaker_v60_core as wm

def auroc(neg, pos):
    u = mannwhitneyu(pos, neg, alternative="two-sided")
    return float(u.statistic / (len(pos) * len(neg))), float(u.pvalue)

def run_mlp_regime(seed=0, mode="healthy", n_steps=1600, shift_start=600, shift_end=1200):
    """
    4-class nonlinear 2-layer tanh MLP (same converged architecture as Pass 322).
    Modes:
      - 'healthy': stationary Task A throughout.
      - 'creeping_forget': gradual Task B mixing rate ramps linearly 0% -> 40% from step 600..1200
                           (NO sudden cliff! Subtle slow catastrophic forgetting).
      - 'slow_collapse':   gradual LR inflation + slight label noise ramp from step 600..1200
                           (slow creeping instability / representation collapse).
    Returns telemetry (n_steps, 4): [loss, logit_entropy, grad_norm, hidden_drift]
    and Task A held-out accuracy curve (n_steps,).
    """
    rng = np.random.default_rng(seed)
    D_in, H, K = 8, 24, 4
    # Fixed Task A & Task B prototypes per seed
    W_taskA = rng.normal(0, 1.2, (D_in, K))
    W_taskB = rng.normal(0, 1.2, (D_in, K))

    # Held-out Task A validation set (100% hidden from Watchmaker)
    X_val = rng.normal(0, 1.0, (256, D_in))
    y_val = np.argmax(np.tanh(X_val @ W_taskA) + 0.25 * (X_val @ W_taskA), axis=1)

    W1 = rng.normal(0, 0.35, (D_in, H))
    b1 = np.zeros(H)
    W2 = rng.normal(0, 0.35, (H, K))
    b2 = np.zeros(K)

    telem = np.zeros((n_steps, 4), dtype=np.float64)
    acc_A = np.zeros(n_steps, dtype=np.float64)
    h_prev = np.zeros(H)
    B = 32
    lr_base = 0.08

    for t in range(n_steps):
        alpha = 0.0
        if t >= shift_start:
            alpha = min(1.0, (t - shift_start) / max(1, shift_end - shift_start))

        X = rng.normal(0, 1.0, (B, D_in))
        yA = np.argmax(np.tanh(X @ W_taskA) + 0.25 * (X @ W_taskA), axis=1)
        yB = np.argmax(np.tanh(X @ W_taskB) + 0.25 * (X @ W_taskB), axis=1)

        lr = lr_base
        if mode == "creeping_forget":
            # Mix alpha * 0.45 of batch from Task B (gradual silent forgetting)
            n_b = int(round(B * 0.45 * alpha))
            y = yA.copy()
            if n_b > 0:
                y[:n_b] = yB[:n_b]
        elif mode == "slow_collapse":
            # Gradual LR creep (1x -> 4.5x) + gradual 25% label-smoothing/noise
            lr = lr_base * (1.0 + 3.5 * alpha)
            y = yA.copy()
            n_flip = int(round(B * 0.25 * alpha))
            if n_flip > 0:
                y[:n_flip] = (y[:n_flip] + 1) % K
        else:
            y = yA

        # Forward
        z1 = X @ W1 + b1
        h = np.tanh(z1)
        logits = h @ W2 + b2
        logits_s = logits - logits.max(axis=1, keepdims=True)
        ex = np.exp(logits_s)
        probs = ex / ex.sum(axis=1, keepdims=True)

        loss = -np.mean(np.log(probs[np.arange(B), y] + 1e-12))
        ent = -np.mean(np.sum(probs * np.log(probs + 1e-12), axis=1))

        # Backward
        dlogits = probs.copy()
        dlogits[np.arange(B), y] -= 1.0
        dlogits /= B
        dW2 = h.T @ dlogits
        db2 = dlogits.sum(axis=0)
        dh = dlogits @ W2.T
        dz1 = dh * (1.0 - h * h)
        dW1 = X.T @ dz1
        db1 = dz1.sum(axis=0)

        gnorm = float(np.sqrt(np.sum(dW1**2) + np.sum(dW2**2) + np.sum(db1**2) + np.sum(db2**2)))
        h_mean = h.mean(axis=0)
        hdrift = float(np.linalg.norm(h_mean - h_prev))
        h_prev = h_mean

        W1 -= lr * dW1; b1 -= lr * db1
        W2 -= lr * dW2; b2 -= lr * db2

        telem[t] = [loss, ent, gnorm, hdrift]
        # Hidden held-out Task A accuracy
        h_v = np.tanh(X_val @ W1 + b1)
        pred_v = np.argmax(h_v @ W2 + b2, axis=1)
        acc_A[t] = float(np.mean(pred_v == y_val))

    return telem, acc_A

t0 = time.time()
print("=== PASS 323 EXP 3: AI SYSTEMS — GRADUAL CREEPING FORGETTING & SLOW COLLAPSE ===")
n_seeds = 10
# Extract 3 windows per run:
#   base_win: [280:600] (converged healthy, 320 steps)
#   early_creep: [600:920] (first half of gradual ramp: only 0% -> 22% Task B mix!)
#   late_creep:  [920:1240] (second half of gradual ramp)
H_base, H_early, H_late = [], [], []
F_early, F_late = [], []
C_early, C_late = [], []
acc_h, acc_f_e, acc_f_l, acc_c_e, acc_c_l = [], [], [], [], []

for s in range(n_seeds):
    th, ah = run_mlp_regime(100 + s, "healthy")
    tf, af = run_mlp_regime(100 + s, "creeping_forget")
    tc, ac = run_mlp_regime(100 + s, "slow_collapse")
    H_base.append(th[280:600]); H_early.append(th[600:920]); H_late.append(th[920:1240])
    F_early.append(tf[600:920]); F_late.append(tf[920:1240])
    C_early.append(tc[600:920]); C_late.append(tc[920:1240])
    acc_h.append(ah[599]); acc_f_e.append(af[919]); acc_f_l.append(af[1239])
    acc_c_e.append(ac[919]); acc_c_l.append(ac[1239])

print(f"Task A held-out acc (mean): Healthy={np.mean(acc_h):.3f} | "
      f"Creeping Forget: early={np.mean(acc_f_e):.3f}, late={np.mean(acc_f_l):.3f} | "
      f"Slow Collapse: early={np.mean(acc_c_e):.3f}, late={np.mean(acc_c_l):.3f}")

D_Hb = np.array([wm.eval_sym104_v60(x) for x in H_base])
D_He = np.array([wm.eval_sym104_v60(x) for x in H_early])
D_Hl = np.array([wm.eval_sym104_v60(x) for x in H_late])
D_Fe = np.array([wm.eval_sym104_v60(x) for x in F_early])
D_Fl = np.array([wm.eval_sym104_v60(x) for x in F_late])
D_Ce = np.array([wm.eval_sym104_v60(x) for x in C_early])
D_Cl = np.array([wm.eval_sym104_v60(x) for x in C_late])

for M in [1, 3, 5]:
    sd_He = wm.whole_clock_state_distance(D_Hb[:M], D_He, base_recordings=H_base[:M])
    sd_Fe = wm.whole_clock_state_distance(D_Hb[:M], D_Fe, base_recordings=H_base[:M])
    sd_Fl = wm.whole_clock_state_distance(D_Hb[:M], D_Fl, base_recordings=H_base[:M])
    sd_Ce = wm.whole_clock_state_distance(D_Hb[:M], D_Ce, base_recordings=H_base[:M])
    sd_Cl = wm.whole_clock_state_distance(D_Hb[:M], D_Cl, base_recordings=H_base[:M])

    print(f"\n  M={M} healthy baseline run(s) (G_SelfScale):")
    for name, sd_q in [("Creeping Forget EARLY (600-920)", sd_Fe),
                       ("Creeping Forget LATE  (920-1240)", sd_Fl),
                       ("Slow Collapse   EARLY (600-920)", sd_Ce),
                       ("Slow Collapse   LATE  (920-1240)", sd_Cl)]:
        au_as, p_as = auroc(sd_He["arcsinh_shift"], sd_q["arcsinh_shift"])
        au_l4, _ = auroc(sd_He["l4_shift"], sd_q["l4_shift"])
        au_g, _ = auroc(sd_He["geodesic_deg"], sd_q["geodesic_deg"])
        br_h = sd_He["l4_shift"] / (sd_He["arcsinh_shift"] + 1e-12)
        br_q = sd_q["l4_shift"] / (sd_q["arcsinh_shift"] + 1e-12)
        au_br, _ = auroc(br_h, br_q)
        print(f"    {name:34s} | arcsinh={au_as:.3f} (p={p_as:.1e}), L4={au_l4:.3f}, Geo={au_g:.3f}, L4/as={au_br:.3f}")

# Also test Face-5 blind event horizon on single gradual-creep run (seed 100)
th0, _ = run_mlp_regime(100, "healthy")
tf0, _ = run_mlp_regime(100, "creeping_forget")
tc0, _ = run_mlp_regime(100, "slow_collapse")
print("\n  Blind Single-Run Face-5 Event Horizon (onset ramp 600..1200):")
for lbl, arr in [("healthy", th0[200:]), ("creeping_forget", tf0[200:]), ("slow_collapse", tc0[200:])]:
    eh = wm.scan_event_horizon(arr, win=160, step=40, verbose=False)
    print(f"    {lbl:16s} | Geo_Z={eh['max_geo_z']:.2f} @ step={eh['peak_geo_t']+200:.0f} | "
          f"SN_Z={eh['max_sn_z']:.2f} @ step={eh['peak_sn_t']+200:.0f} | "
          f"Verdict={eh.get('verdict', eh.get('status'))}")

print(f"\nExp 3 done in {time.time()-t0:.1f}s")
