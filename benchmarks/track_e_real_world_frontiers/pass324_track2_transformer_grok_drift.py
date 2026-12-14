import os, sys, json, time
import numpy as np
from scipy.stats import mannwhitneyu

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import watchmaker_v60_core as wm

OUT_DIR = os.environ.get("WATCHMAKER_OUT_DIR", os.path.join(os.path.dirname(__file__), "results"))
os.makedirs(OUT_DIR, exist_ok=True)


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


class RealMultiHeadTransformer:
    """Genuine from-scratch 1-layer Multi-Head Self-Attention Transformer in pure NumPy
    with exact analytical backpropagation and AdamW optimizer.
    Input: sequence of integer tokens [B, L]
    Architecture: Token Emb + Pos Emb -> Multi-Head Self-Attention (H heads) + Residual -> LayerNorm
                  -> 2-layer GELU/ReLU MLP + Residual -> LayerNorm -> Mean/Last Pool -> Linear Head
    """

    def __init__(self, vocab_size, seq_len, d_model=32, n_heads=4, d_ff=64, n_classes=23, seed=0):
        rng = np.random.default_rng(seed)
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.d_ff = d_ff
        self.n_classes = n_classes

        s = 1.0 / np.sqrt(d_model)
        self.params = {
            "W_emb": rng.normal(0, 0.2, (vocab_size, d_model)),
            "W_pos": rng.normal(0, 0.1, (seq_len, d_model)),
            "W_q": rng.normal(0, s, (d_model, d_model)),
            "W_k": rng.normal(0, s, (d_model, d_model)),
            "W_v": rng.normal(0, s, (d_model, d_model)),
            "W_o": rng.normal(0, s, (d_model, d_model)),
            "W_ff1": rng.normal(0, s, (d_model, d_ff)),
            "b_ff1": np.zeros(d_ff),
            "W_ff2": rng.normal(0, 1.0 / np.sqrt(d_ff), (d_ff, d_model)),
            "b_ff2": np.zeros(d_model),
            "W_cls": rng.normal(0, s, (d_model, n_classes)),
            "b_cls": np.zeros(n_classes),
        }
        self.m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.t = 0

    def _ln_fwd(self, x, eps=1e-5):
        mu = x.mean(axis=-1, keepdims=True)
        var = ((x - mu) ** 2).mean(axis=-1, keepdims=True)
        inv_std = 1.0 / np.sqrt(var + eps)
        xh = (x - mu) * inv_std
        return xh, (xh, inv_std)

    def _ln_bwd(self, dy, cache):
        xh, inv_std = cache
        D = xh.shape[-1]
        dxh = dy
        dvar = np.sum(dxh * xh, axis=-1, keepdims=True)
        dmu = np.sum(dxh, axis=-1, keepdims=True)
        return (inv_std / D) * (D * dxh - dmu - xh * dvar)

    def forward_and_loss(self, idx, y, attn_temp=1.0):
        B, L = idx.shape
        H, Dh, D = self.n_heads, self.d_head, self.d_model
        P = self.params

        # Embeddings
        x0 = P["W_emb"][idx] + P["W_pos"][None, :, :]  # [B, L, D]

        # Multi-Head Self-Attention
        Q = (x0 @ P["W_q"]).reshape(B, L, H, Dh).transpose(0, 2, 1, 3)  # [B, H, L, Dh]
        K = (x0 @ P["W_k"]).reshape(B, L, H, Dh).transpose(0, 2, 1, 3)
        V = (x0 @ P["W_v"]).reshape(B, L, H, Dh).transpose(0, 2, 1, 3)

        scale = (1.0 / np.sqrt(Dh)) * attn_temp
        scores = np.matmul(Q, K.transpose(0, 1, 3, 2)) * scale  # [B, H, L, L]
        scores_shift = scores - scores.max(axis=-1, keepdims=True)
        ex = np.exp(scores_shift)
        A = ex / (ex.sum(axis=-1, keepdims=True) + 1e-12)  # [B, H, L, L]

        ctx = np.matmul(A, V).transpose(0, 2, 1, 3).reshape(B, L, D)
        attn_out = ctx @ P["W_o"]
        x1_pre = x0 + attn_out
        x1, ln1_cache = self._ln_fwd(x1_pre)

        # MLP (ReLU)
        h_pre = x1 @ P["W_ff1"] + P["b_ff1"]
        h = np.maximum(0.0, h_pre)
        ff_out = h @ P["W_ff2"] + P["b_ff2"]
        x2_pre = x1 + ff_out
        x2, ln2_cache = self._ln_fwd(x2_pre)

        # Pool last token (or mean across sequence)
        pooled = x2.mean(axis=1)  # [B, D]
        logits = pooled @ P["W_cls"] + P["b_cls"]  # [B, C]

        # Softmax Cross-Entropy
        l_shift = logits - logits.max(axis=-1, keepdims=True)
        el = np.exp(l_shift)
        probs = el / (el.sum(axis=-1, keepdims=True) + 1e-12)
        loss = float(-np.mean(np.log(probs[np.arange(B), y] + 1e-12)))
        acc = float(np.mean(np.argmax(logits, axis=-1) == y))

        # Internal Telemetry (100% training-only, ZERO validation leakage!)
        # 1. Attention entropy (mean over B, H, L)
        attn_ent = float(-np.mean(np.sum(A * np.log(A + 1e-12), axis=-1)))
        # 2. Effective rank of attention output representations across batch (spectral entropy of singular values)
        pooled_c = pooled - pooled.mean(axis=0, keepdims=True)
        sv = np.linalg.svd(pooled_c, compute_uv=False)
        sv2 = sv ** 2
        p_sv = sv2 / (sv2.sum() + 1e-12)
        eff_rank = float(np.exp(-np.sum(p_sv * np.log(p_sv + 1e-12))))
        # 3. Attention head diversity / alignment (mean cosine similarity between head attention maps)
        A_flat = A.mean(axis=0).reshape(H, -1)
        A_n = A_flat / (np.linalg.norm(A_flat, axis=1, keepdims=True) + 1e-12)
        head_sim = float((np.sum(A_n @ A_n.T) - H) / (H * (H - 1) + 1e-12))
        # 4. Residual stream norm (pre-LN2)
        resid_norm = float(np.mean(np.linalg.norm(x2_pre, axis=-1)))
        # 5. Logit margin (top1 - top2)
        part = np.sort(logits, axis=-1)
        logit_margin = float(np.mean(part[:, -1] - part[:, -2]))

        cache = (idx, y, x0, Q, K, V, A, ctx, ln1_cache, x1, h_pre, h, ln2_cache, pooled, probs, scale)
        telem = (loss, attn_ent, eff_rank, head_sim, resid_norm, logit_margin)
        return loss, acc, telem, cache

    def backward_and_step(self, cache, lr=1e-2, wd=0.0, beta1=0.9, beta2=0.98, grad_clip=5.0):
        idx, y, x0, Q, K, V, A, ctx, ln1_cache, x1, h_pre, h, ln2_cache, pooled, probs, scale = cache
        B, L = idx.shape
        H, Dh, D = self.n_heads, self.d_head, self.d_model
        P = self.params
        grads = {k: np.zeros_like(v) for k, v in P.items()}

        # dLoss / dLogits
        dlogits = probs.copy()
        dlogits[np.arange(B), y] -= 1.0
        dlogits /= B

        grads["W_cls"] = pooled.T @ dlogits
        grads["b_cls"] = dlogits.sum(axis=0)
        dpooled = dlogits @ P["W_cls"].T  # [B, D]

        dx2 = np.broadcast_to(dpooled[:, None, :] / L, (B, L, D)).copy()
        dx2_pre = self._ln_bwd(dx2, ln2_cache)

        # Residual + MLP
        dx1 = dx2_pre.copy()
        dff_out = dx2_pre
        grads["W_ff2"] = np.einsum("blf,bld->fd", h, dff_out)
        grads["b_ff2"] = dff_out.sum(axis=(0, 1))
        dh = dff_out @ P["W_ff2"].T
        dh_pre = dh * (h_pre > 0)
        grads["W_ff1"] = np.einsum("bld,blf->df", x1, dh_pre)
        grads["b_ff1"] = dh_pre.sum(axis=(0, 1))
        dx1 += dh_pre @ P["W_ff1"].T

        # LN1 + Residual
        dx1_pre = self._ln_bwd(dx1, ln1_cache)
        dx0 = dx1_pre.copy()
        dattn_out = dx1_pre

        grads["W_o"] = np.einsum("bld,ble->de", ctx, dattn_out)
        dctx = (dattn_out @ P["W_o"].T).reshape(B, L, H, Dh).transpose(0, 2, 1, 3)  # [B, H, L, Dh]

        # Attention backward
        dA = np.matmul(dctx, V.transpose(0, 1, 3, 2))  # [B, H, L, L]
        dV = np.matmul(A.transpose(0, 1, 3, 2), dctx)  # [B, H, L, Dh]
        dscores = A * (dA - np.sum(dA * A, axis=-1, keepdims=True)) * scale
        dQ = np.matmul(dscores, K)  # [B, H, L, Dh]
        dK = np.matmul(dscores.transpose(0, 1, 3, 2), Q)

        dQ_f = dQ.transpose(0, 2, 1, 3).reshape(B, L, D)
        dK_f = dK.transpose(0, 2, 1, 3).reshape(B, L, D)
        dV_f = dV.transpose(0, 2, 1, 3).reshape(B, L, D)

        grads["W_q"] = np.einsum("bld,ble->de", x0, dQ_f)
        grads["W_k"] = np.einsum("bld,ble->de", x0, dK_f)
        grads["W_v"] = np.einsum("bld,ble->de", x0, dV_f)

        dx0 += dQ_f @ P["W_q"].T + dK_f @ P["W_k"].T + dV_f @ P["W_v"].T
        grads["W_pos"] = dx0.sum(axis=0)
        np.add.at(grads["W_emb"], idx, dx0)

        # Total grad norm (internal telemetry channel!)
        gnorm = float(np.sqrt(sum(float(np.sum(g * g)) for g in grads.values())))
        if gnorm > grad_clip:
            s_clip = grad_clip / (gnorm + 1e-12)
            for k in grads:
                grads[k] *= s_clip

        # AdamW update
        self.t += 1
        bc1 = 1.0 - beta1 ** self.t
        bc2 = 1.0 - beta2 ** self.t
        for k in P:
            self.m[k] = beta1 * self.m[k] + (1.0 - beta1) * grads[k]
            self.v[k] = beta2 * self.v[k] + (1.0 - beta2) * (grads[k] ** 2)
            mh = self.m[k] / bc1
            vh = self.v[k] / bc2
            if wd > 0 and P[k].ndim >= 2:
                P[k] *= (1.0 - lr * wd)
            P[k] -= lr * mh / (np.sqrt(vh) + 1e-8)
        return gnorm


# ==============================================================================
# PART 2A: REAL MULTI-HEAD TRANSFORMER GROKKING ((a + b) mod 19)
# ==============================================================================
t0 = time.time()
print("=" * 100)
print("PASS 324 TRACK 2A: REAL 4-HEAD TRANSFORMER GROKKING ((a + b) mod 19, BLIND TO VAL ACCURACY)")
print("=" * 100, flush=True)

P_MOD = 23
pairs = np.array([(a, b, P_MOD) for a in range(P_MOD) for b in range(P_MOD)], dtype=np.int64)
labels = np.array([(a + b) % P_MOD for a in range(P_MOD) for b in range(P_MOD)], dtype=np.int64)

grok_results = []
for seed in [0, 1, 2]:
    rng = np.random.default_rng(100 + seed)
    perm = rng.permutation(len(pairs))
    n_tr = int(0.42 * len(pairs))
    X_tr, y_tr = pairs[perm[:n_tr]], labels[perm[:n_tr]]
    X_va, y_va = pairs[perm[n_tr:]], labels[perm[n_tr:]]

    model = RealMultiHeadTransformer(vocab_size=P_MOD + 1, seq_len=3, d_model=32, n_heads=4, d_ff=64, n_classes=P_MOD, seed=seed)
    steps = 1200
    traj = np.zeros((steps, 6), dtype=np.float64)
    tr_accs = np.zeros(steps)
    va_accs = np.zeros(steps)

    for st in range(steps):
        loss, tr_acc, telem, cache = model.forward_and_loss(X_tr, y_tr)
        gnorm = model.backward_and_step(cache, lr=0.008, wd=0.8)
        # 6 internal training-only telemetry channels: [loss, attn_ent, eff_rank, head_sim, resid_norm, gnorm]
        traj[st] = [telem[0], telem[1], telem[2], telem[3], telem[4], gnorm]
        tr_accs[st] = tr_acc
        if st % 5 == 0 or st == steps - 1:
            _, va_acc, _, _ = model.forward_and_loss(X_va, y_va)
            va_accs[st] = va_acc
        else:
            va_accs[st] = va_accs[st - 1]

    mem_step = int(np.where(tr_accs >= 0.99)[0][0]) if np.any(tr_accs >= 0.99) else None
    grok50 = int(np.where(va_accs >= 0.50)[0][0]) if np.any(va_accs >= 0.50) else None
    grok90 = int(np.where(va_accs >= 0.90)[0][0]) if np.any(va_accs >= 0.90) else None

    # Blind Event Horizon Scanner on full training telemetry (ZERO validation leakage!)
    eh = wm.scan_event_horizon(traj, win=80, step=20, verbose=False)
    print(f"  [Grok seed={seed}] mem>=99% @ step {mem_step} | val>=50% @ {grok50} | val>=90% @ {grok90} | final val={va_accs[-1]:.3f}")
    print(f"    Blind Horizon: peak_z={eh['peak_z']:.2f} @ step {eh['peak_center_t']:.0f} ({eh['dominant_axis']}) | "
          f"Geo_Z={eh['peak_geodesic_z']:.2f} @ {eh['peak_geodesic_t']:.0f} | "
          f"SLIP_Z={eh['peak_slip_z']:.2f} @ {eh['peak_slip_t']:.0f} | "
          f"Dipole_Z={eh['peak_dipole_z']:.2f} @ {eh['peak_dipole_t']:.0f}")

    # Also anchor on early memorization plateau [mem_step+20 : mem_step+260] in 3 windows of 80
    # and scan forward to see if breakout_ratio / arcsinh_shift climbs BEFORE grok50!
    w_len = 80
    w_starts = list(range(0, steps - w_len + 1, 40))
    wins = [traj[s:s + w_len] for s in w_starts]
    D_wins = np.array([wm.eval_sym104_v60(w) for w in wins])
    # Anchor on windows 2..5 (steps 80..280, memorization phase)
    b_idx = slice(2, 5)
    sd = wm.whole_clock_state_distance(D_wins[b_idx], D_wins, base_recordings=wins[b_idx])
    peak_brk_i = int(np.argmax(sd["breakout_ratio"][5:])) + 5
    peak_as_i = int(np.argmax(sd["arcsinh_shift"][5:])) + 5
    print(f"    Anchored on early-mem [80..280]: SNR={sd['baseline_snr']:.2f} ({sd['recommended_metric']}), "
          f"peak_brk={sd['breakout_ratio'][peak_brk_i]:.2f} @ step {w_starts[peak_brk_i]+40} | "
          f"peak_as={sd['arcsinh_shift'][peak_as_i]:.2f} @ step {w_starts[peak_as_i]+40}")

    grok_results.append({
        "seed": seed, "mem_step": mem_step, "grok50": grok50, "grok90": grok90,
        "final_val_acc": float(va_accs[-1]),
        "eh": {
            "peak_z": float(eh["peak_z"]), "peak_t": float(eh["peak_center_t"]), "peak_axis": eh["dominant_axis"],
            "geo_z": float(eh["peak_geodesic_z"]), "geo_t": float(eh["peak_geodesic_t"]),
            "slip_z": float(eh["peak_slip_z"]), "slip_t": float(eh["peak_slip_t"]),
            "dipole_z": float(eh["peak_dipole_z"]), "dipole_t": float(eh["peak_dipole_t"]),
        },
        "anchored": {
            "snr": float(sd["baseline_snr"]), "rec": sd["recommended_metric"],
            "win_centers": [s + 40 for s in w_starts],
            "arcsinh": sd["arcsinh_shift"].tolist(),
            "breakout": sd["breakout_ratio"].tolist(),
            "geo_deg": sd["geodesic_deg"].tolist(),
            "va_at_win": [float(va_accs[s + 40]) for s in w_starts],
            "tr_at_win": [float(tr_accs[s + 40]) for s in w_starts],
        }
    })


# ==============================================================================
# PART 2B: REAL 4-HEAD TRANSFORMER FINE-TUNING DRIFT & ATTENTION COLLAPSE
# ==============================================================================
print("\n" + "=" * 100)
print("PASS 324 TRACK 2B: REAL 4-HEAD TRANSFORMER FINE-TUNING (ATTENTION COLLAPSE & SILENT ALIGNMENT DRIFT)")
print("=" * 100, flush=True)

# Sequence task: L=6 tokens from vocab=16.
# Task A (True Aligned Rule): class = (tok[0] + tok[3]) % 4
# Spurious Shortcut Rule B: class = tok[5] % 4  (correlated on poisoned fine-tune data, WRONG on held-out aligned eval!)
def make_seq_batch(rng, B, shortcut_corr=0.0):
    X = rng.integers(0, 16, size=(B, 6))
    y_true = (X[:, 0] + X[:, 3]) % 4
    if shortcut_corr > 0.0:
        mask = rng.random(B) < shortcut_corr
        # In poisoned fine-tune data, tok[5] leaks a spurious shortcut for a fraction of samples,
        # OR label flips to shortcut rule B while tok[5] becomes easy to overfit
        X[mask, 5] = (X[mask, 5] // 4) * 4 + y_true[mask]
    return X, y_true

def make_aligned_eval(seed=999, B=256):
    # Held-out aligned evaluation: tok[5] is anti-correlated / random (shortcut fails!)
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 16, size=(B, 6))
    y_true = (X[:, 0] + X[:, 3]) % 4
    return X, y_true

X_eval, y_eval = make_aligned_eval()

REGIMES = ["Healthy_Control", "Attention_Collapse", "Silent_Alignment_Drift", "Sudden_Forgetting"]
N_SEEDS = 6
TOTAL_STEPS = 960
ONSET = 480  # Pre-onset settled phase: steps 0..480 (after 120-step warmup); Drift/Collapse: 480..960

ft_data = {r: [] for r in REGIMES}
for reg in REGIMES:
    for sd_i in range(N_SEEDS):
        rng = np.random.default_rng(2000 + sd_i * 17 + REGIMES.index(reg) * 100)
        model = RealMultiHeadTransformer(vocab_size=16, seq_len=6, d_model=24, n_heads=4, d_ff=48, n_classes=4, seed=sd_i)

        # Warmup pretrain 180 steps on clean Task A so model is settled before monitoring begins
        for _ in range(180):
            Xb, yb = make_seq_batch(rng, 64, shortcut_corr=0.0)
            _, _, _, c = model.forward_and_loss(Xb, yb)
            model.backward_and_step(c, lr=0.012, wd=0.01)

        traj = np.zeros((TOTAL_STEPS, 6), dtype=np.float64)
        eval_accs = np.zeros(TOTAL_STEPS)
        for st in range(TOTAL_STEPS):
            prog = max(0.0, (st - ONSET) / float(TOTAL_STEPS - ONSET))
            attn_temp = 1.0
            lr = 0.008
            if reg == "Healthy_Control":
                Xb, yb = make_seq_batch(rng, 64, shortcut_corr=0.0)
            elif reg == "Attention_Collapse":
                Xb, yb = make_seq_batch(rng, 64, shortcut_corr=0.0)
                # Gradual attention temperature sharpening + LR instability (rank collapse)
                attn_temp = 1.0 + 7.0 * prog
                lr = 0.008 * (1.0 + 2.5 * prog)
            elif reg == "Silent_Alignment_Drift":
                # Gradual reward-hacking / spurious shortcut poisoning: training loss drops smoothly,
                # while held-out aligned accuracy silently erodes!
                Xb, yb = make_seq_batch(rng, 64, shortcut_corr=0.95 * prog)
                # Gradually inject label-shortcut corruption on poisoned subset
                if prog > 0:
                    y_short = Xb[:, 5] % 4
                    flip_m = rng.random(len(yb)) < (0.65 * prog)
                    yb = np.where(flip_m, y_short, yb)
            elif reg == "Sudden_Forgetting":
                Xb, yb = make_seq_batch(rng, 64, shortcut_corr=0.0)
                if st >= ONSET:
                    # Abrupt switch to orthogonal rule (tok[1] + tok[4]) % 4
                    yb = (Xb[:, 1] + Xb[:, 4]) % 4

            loss, _, telem, c = model.forward_and_loss(Xb, yb, attn_temp=attn_temp)
            gnorm = model.backward_and_step(c, lr=lr, wd=0.01)
            traj[st] = [telem[0], telem[1], telem[2], telem[3], telem[4], gnorm]

            if st % 20 == 0 or st == TOTAL_STEPS - 1:
                _, ea, _, _ = model.forward_and_loss(X_eval, y_eval, attn_temp=attn_temp)
                eval_accs[st] = ea
            else:
                eval_accs[st] = eval_accs[st - 1]

        # Extract 60-step non-overlapping windows: 8 pre-onset [0..480], 8 post-onset [480..960]
        pre_W = [traj[k * 60:(k + 1) * 60] for k in range(8)]
        post_W = [traj[ONSET + k * 60:ONSET + (k + 1) * 60] for k in range(8)]
        pre_D = np.array([wm.eval_sym104_v60(w) for w in pre_W])
        post_D = np.array([wm.eval_sym104_v60(w) for w in post_W])
        eh = wm.scan_event_horizon(traj, win=80, step=20, verbose=False)
        ft_data[reg].append({
            "traj": traj, "pre_W": pre_W, "post_W": post_W, "pre_D": pre_D, "post_D": post_D,
            "eval_start": float(eval_accs[ONSET - 1]), "eval_end": float(eval_accs[-1]),
            "eh_geo_z": float(eh["peak_geodesic_z"]), "eh_geo_t": float(eh["peak_geodesic_t"]),
            "eh_slip_z": float(eh["peak_slip_z"]), "eh_slip_t": float(eh["peak_slip_t"]),
            "eh_peak_z": float(eh["peak_z"]), "eh_peak_t": float(eh["peak_center_t"]),
        })

# Indep-phase clone null check on post-onset Silent_Alignment_Drift windows
clones = [indep_phase_clone(ft_data["Silent_Alignment_Drift"][i % N_SEEDS]["post_W"][i % 8], seed=i) for i in range(16)]
ca = wm.watchmaker_v60_core_audit("Transformer_CloneNull", clones, is_control=True, verbose=False)
print(f"  [Indep-Phase Clone Null (16 Transformer windows)] SN96={ca['sn_inv_84']['verdict']} d={ca['sn_inv_84']['d']:+.2f} | Phase={ca['phase_regime']}", flush=True)

# Evaluate AUROC (post-onset of each drift regime vs post-onset of Healthy_Control) using pre-onset anchor M=1, 3, 5
ft_summary = {"clone_null": {"verdict": ca["sn_inv_84"]["verdict"], "d": float(ca["sn_inv_84"]["d"])}, "regimes": {}}
for reg in REGIMES:
    es = np.mean([r["eval_start"] for r in ft_data[reg]])
    ee = np.mean([r["eval_end"] for r in ft_data[reg]])
    gz = np.mean([r["eh_geo_z"] for r in ft_data[reg]])
    sz = np.mean([r["eh_slip_z"] for r in ft_data[reg]])
    print(f"\n  [{reg:24s}] Held-out Aligned Acc: {es:.3f} -> {ee:.3f} | Blind Horizon: Geo_Z={gz:.2f}, SLIP_Z={sz:.2f}")
    ft_summary["regimes"][reg] = {"eval_start": float(es), "eval_end": float(ee), "eh_geo_z": float(gz), "eh_slip_z": float(sz), "M": {}}
    if reg == "Healthy_Control":
        continue
    for M in [1, 3, 5]:
        # Compare late-post windows (last 4 windows = steps 720..960) of drift vs Healthy_Control
        # AND early-post windows (first 4 windows = steps 480..720) of drift vs Healthy_Control!
        for phase_name, w_sl in [("Early(480-720)", slice(0, 4)), ("Late(720-960)", slice(4, 8))]:
            neg = {k: [] for k in ["arcsinh_shift", "breakout_ratio", "geodesic_deg"]}
            pos = {k: [] for k in ["arcsinh_shift", "breakout_ratio", "geodesic_deg"]}
            for i in range(N_SEEDS):
                rc = ft_data["Healthy_Control"][i]
                rd = ft_data[reg][i]
                sc = wm.whole_clock_state_distance(rc["pre_D"][:M], rc["post_D"][w_sl], base_recordings=rc["pre_W"][:M])
                sd = wm.whole_clock_state_distance(rd["pre_D"][:M], rd["post_D"][w_sl], base_recordings=rd["pre_W"][:M])
                for k in neg:
                    neg[k].extend(sc[k].tolist())
                    pos[k].extend(sd[k].tolist())
            au_as, p_as = auroc(neg["arcsinh_shift"], pos["arcsinh_shift"])
            au_br, p_br = auroc(neg["breakout_ratio"], pos["breakout_ratio"])
            au_ge, p_ge = auroc(neg["geodesic_deg"], pos["geodesic_deg"])
            print(f"    M={M} {phase_name:14s}: arcsinh={au_as:.3f} (p={p_as:.1e}) | breakout={au_br:.3f} (p={p_br:.1e}) | geo={au_ge:.3f}")
            ft_summary["regimes"][reg]["M"][f"M{M}_{phase_name}"] = {
                "arcsinh": au_as, "p_as": p_as, "breakout": au_br, "p_br": p_br, "geo": au_ge
            }

with open(f"{OUT_DIR}/track2_transformer.json", "w") as f:
    json.dump({"grokking": grok_results, "finetuning": ft_summary}, f, indent=2)
print(f"\nTrack 2 complete in {time.time() - t0:.1f}s!", flush=True)
