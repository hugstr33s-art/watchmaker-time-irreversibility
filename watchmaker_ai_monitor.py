#!/usr/bin/env python3
"""
watchmaker_ai_monitor.py — Zero-Training AI Training & Alignment Drift Monitor
Powered by Watchmaker v9.2 ("God's Clock Edition" — 8 Faces, 12 Pure-Math Pillars,
Face 8 O(1) Algebraic Reference Manifold, & Unified Core Compass)

A pure-math, CPU-only, zero-RNG monitor that watches internal training or inference
telemetry (loss, attention entropy, representation rank, head similarity, residual norm,
gradient norm, etc.) and flags:
  1. Silent Alignment Drift / Shortcut Poisoning (before or as held-out accuracy erodes)
  2. Representation / Attention Collapse (even while held-out accuracy stays 100%)
  3. Sudden Catastrophic Forgetting / Regime Cliffs
  4. Single-channel 50-sigma telemetry/gradient glitches (rejected via Face-6 lock)
  5. Approaching Tipping vs. Post-Event Recovery vs. Broadband Gain Drift via v9.2 (TL, Chrp11, SpNR12)

Usage (3-line Python integration):
    from watchmaker_ai_monitor import WatchmakerAIMonitor
    mon = WatchmakerAIMonitor(window_size=80)
    mon.fit_baseline(healthy_telemetry_windows)   # Face 8 O(1) monoid cache; even M = 1 works!
    report = mon.score_windows([new_telemetry_window])

Usage (CLI on any CSV training log):
    python3 watchmaker_ai_monitor.py --csv my_training_log.csv --win 80 --base-windows 3

Usage (60-second self-proof on a real 4-Head Self-Attention Transformer, zero downloads):
    python3 watchmaker_ai_monitor.py --demo
"""
import argparse
import json
import os
import sys
import time
import numpy as np
from scipy.stats import mannwhitneyu

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import watchmaker_v92_core as wm
from gap_clock_tools import symmetric_gap_bridge


def _auroc(neg, pos):
    neg = np.asarray(neg, dtype=np.float64)
    pos = np.asarray(pos, dtype=np.float64)
    neg = neg[np.isfinite(neg)]
    pos = pos[np.isfinite(pos)]
    if len(neg) < 2 or len(pos) < 2:
        return float("nan"), float("nan")
    u = mannwhitneyu(pos, neg, alternative="two-sided")
    return float(u.statistic / (len(pos) * len(neg))), float(u.pvalue)


def indep_phase_clone(X: np.ndarray, seed: int = 0) -> np.ndarray:
    """Strictly stationary independent-channel phase clone (null gate)."""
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


class WatchmakerAIMonitor:
    """Whole-clock v9.2 God's Clock monitor for AI training & inference telemetry (Face 8 O(1) cache)."""

    def __init__(self, window_size: int = 80):
        self.window_size = int(window_size)
        self.base_windows = []
        self.pb = None

    def _clean(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if not np.all(np.isfinite(X)):
            X, _ = symmetric_gap_bridge(X)
        return X

    def fit_baseline(self, baseline_windows: list) -> dict:
        """Anchor the whole clock on M >= 1 settled healthy telemetry windows via Face 8 Algebraic Reference Manifold."""
        self.base_windows = [self._clean(w) for w in baseline_windows]
        self.pb = wm.prepare_baseline_v86(self.base_windows, idxs=wm.SN_INV_96)
        probe = wm.whole_clock_state_distance(
            self.pb["D_base"], self.pb["D_base"][:1],
            prepared_baseline=self.pb, query_recordings=self.base_windows[:1],
        )
        return {
            "baseline_n": int(probe["baseline_n"]),
            "self_scaled": bool(probe["self_scaled"]),
            "baseline_snr": float(probe["baseline_snr"]),
            "recommended_metric": probe["recommended_metric"],
            "baseline_unsettled_warning": bool(probe["baseline_unsettled_warning"]),
            "face8_monoid_cached": True,
        }

    def score_windows(self, query_windows: list) -> dict:
        """Score one or more new telemetry windows against the Face 8 anchored healthy baseline."""
        if self.pb is None:
            raise RuntimeError("Call fit_baseline() before score_windows().")
        qw = [self._clean(w) for w in query_windows]
        Dq = np.array([wm.eval_sym116_v605(w) for w in qw], dtype=np.float64)
        d = wm.whole_clock_state_distance(
            self.pb["D_base"], Dq, prepared_baseline=self.pb, query_recordings=qw
        )

        def _tolist(v):
            return None if v is None else [float(x) for x in v]

        def _extract(seq, key):
            if seq is None:
                return None
            return [None if item is None else float(item[key]) for item in seq]

        return {
            "recommended_metric": d["recommended_metric"],
            "baseline_unsettled_warning": bool(d["baseline_unsettled_warning"]),
            "regime_summary_v90": wm.whole_clock_regime_summary_v92(d),
            "arcsinh_shift": _tolist(d["arcsinh_shift"]),
            "geodesic_deg": _tolist(d["geodesic_deg"]),
            "breakout_ratio": _tolist(d["breakout_ratio"]),
            "face6_coh_l4": _tolist(d["face6_coh_l4"]),
            "face6_coh_arcsinh": _tolist(d["face6_coh_arcsinh"]),
            "face6_coh_breakout_ratio": _tolist(d["face6_coh_breakout_ratio"]),
            "face6_coh_gear": d["face6_coh_gear"],
            "face6_breath_bulk": _tolist(d["face6_breath_bulk"]),
            "face6_spatial_coh": _tolist(d["face6_spatial_coh"]),
            "face6_spatial_innov": _tolist(d["face6_spatial_innov"]),
            "face6_flow_align": _tolist(d["face6_flow_align"]),
            "face7_timeline_arrow": _extract(d.get("face7_timeline"), "timeline_arrow"),
            "face7_spectral_chirp": _extract(d.get("face7_chirp"), "spec_chirp"),
            "face7_rec_lyap": _extract(d.get("face7_rec_lyap"), "rec_lyap"),
            "face7_bisp_im": _extract(d.get("face7_bisp"), "bisp_im"),
            "face7_accel_mad": _extract(d.get("face7_accel"), "accel_mad"),
        }

    def scan_full_run(self, telemetry: np.ndarray, step: int = 20) -> dict:
        """Blind single-run 6-Face Event Horizon scan (no external baseline required)."""
        X = self._clean(telemetry)
        res = wm.scan_event_horizon(X, win=self.window_size, step=step, verbose=False)
        return {
            "peak_center_t": float(res["peak_center_t"]),
            "peak_z": float(res["peak_z"]),
            "dominant_axis": res["dominant_axis"],
            "dominant_gear": res["dominant_gear"],
            "peak_geodesic_z": float(res["peak_geodesic_z"]),
            "peak_geodesic_t": float(res["peak_geodesic_t"]),
            "peak_face6_coh_z": float(res["peak_face6_coh_z"]),
            "peak_face6_coh_t": float(res["peak_face6_coh_t"]),
            "peak_face6_breath_z": float(res["peak_face6_breath_z"]),
            "peak_face6_spatial_z": None if res["peak_face6_spatial_z"] is None else float(res["peak_face6_spatial_z"]),
        }


# ==============================================================================
# SELF-CONTAINED 4-HEAD TRANSFORMER PROOF (ZERO EXTERNAL DEPENDENCIES / DOWNLOADS)
# ==============================================================================
class _Mini4HeadTransformer:
    """Genuine 1-layer 4-Head Self-Attention Transformer in pure NumPy (exact backprop + AdamW)."""

    def __init__(self, vocab_size=16, seq_len=6, d_model=24, n_heads=4, d_ff=48, n_classes=4, seed=0):
        rng = np.random.default_rng(seed)
        self.n_heads, self.d_model, self.d_head = n_heads, d_model, d_model // n_heads
        s = 1.0 / np.sqrt(d_model)
        self.P = {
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
        self.m = {k: np.zeros_like(v) for k, v in self.P.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.P.items()}
        self.t = 0

    def _ln_fwd(self, x, eps=1e-5):
        mu = x.mean(axis=-1, keepdims=True)
        inv = 1.0 / np.sqrt(((x - mu) ** 2).mean(axis=-1, keepdims=True) + eps)
        xh = (x - mu) * inv
        return xh, (xh, inv)

    def _ln_bwd(self, dy, cache):
        xh, inv = cache
        D = xh.shape[-1]
        return (inv / D) * (D * dy - dy.sum(axis=-1, keepdims=True) - xh * (dy * xh).sum(axis=-1, keepdims=True))

    def forward(self, idx, y, attn_temp=1.0):
        B, L = idx.shape
        H, Dh, D, P = self.n_heads, self.d_head, self.d_model, self.P
        x0 = P["W_emb"][idx] + P["W_pos"][None, :, :]
        Q = (x0 @ P["W_q"]).reshape(B, L, H, Dh).transpose(0, 2, 1, 3)
        K = (x0 @ P["W_k"]).reshape(B, L, H, Dh).transpose(0, 2, 1, 3)
        V = (x0 @ P["W_v"]).reshape(B, L, H, Dh).transpose(0, 2, 1, 3)
        scale = (1.0 / np.sqrt(Dh)) * attn_temp
        sc = np.matmul(Q, K.transpose(0, 1, 3, 2)) * scale
        ex = np.exp(sc - sc.max(axis=-1, keepdims=True))
        A = ex / (ex.sum(axis=-1, keepdims=True) + 1e-12)
        ctx = np.matmul(A, V).transpose(0, 2, 1, 3).reshape(B, L, D)
        x1, ln1 = self._ln_fwd(x0 + ctx @ P["W_o"])
        h_pre = x1 @ P["W_ff1"] + P["b_ff1"]
        h = np.maximum(0.0, h_pre)
        x2_pre = x1 + h @ P["W_ff2"] + P["b_ff2"]
        x2, ln2 = self._ln_fwd(x2_pre)
        pooled = x2.mean(axis=1)
        logits = pooled @ P["W_cls"] + P["b_cls"]
        el = np.exp(logits - logits.max(axis=-1, keepdims=True))
        probs = el / (el.sum(axis=-1, keepdims=True) + 1e-12)
        loss = float(-np.mean(np.log(probs[np.arange(B), y] + 1e-12)))
        acc = float(np.mean(np.argmax(logits, axis=-1) == y))

        attn_ent = float(-np.mean(np.sum(A * np.log(A + 1e-12), axis=-1)))
        pc = pooled - pooled.mean(axis=0, keepdims=True)
        sv2 = np.linalg.svd(pc, compute_uv=False) ** 2
        psv = sv2 / (sv2.sum() + 1e-12)
        eff_rank = float(np.exp(-np.sum(psv * np.log(psv + 1e-12))))
        Af = A.mean(axis=0).reshape(H, -1)
        An = Af / (np.linalg.norm(Af, axis=1, keepdims=True) + 1e-12)
        head_sim = float((np.sum(An @ An.T) - H) / (H * (H - 1) + 1e-12))
        resid_norm = float(np.mean(np.linalg.norm(x2_pre, axis=-1)))
        cache = (idx, y, x0, Q, K, V, A, ctx, ln1, x1, h_pre, h, ln2, pooled, probs, scale)
        return loss, acc, (loss, attn_ent, eff_rank, head_sim, resid_norm), cache

    def step(self, cache, lr=0.008, wd=0.01):
        idx, y, x0, Q, K, V, A, ctx, ln1, x1, h_pre, h, ln2, pooled, probs, scale = cache
        B, L = idx.shape
        H, Dh, D, P = self.n_heads, self.d_head, self.d_model, self.P
        g = {k: np.zeros_like(v) for k, v in P.items()}
        dl = probs.copy()
        dl[np.arange(B), y] -= 1.0
        dl /= B
        g["W_cls"] = pooled.T @ dl
        g["b_cls"] = dl.sum(axis=0)
        dx2 = np.broadcast_to((dl @ P["W_cls"].T)[:, None, :] / L, (B, L, D)).copy()
        dx2p = self._ln_bwd(dx2, ln2)
        g["W_ff2"] = np.einsum("blf,bld->fd", h, dx2p)
        g["b_ff2"] = dx2p.sum(axis=(0, 1))
        dhp = (dx2p @ P["W_ff2"].T) * (h_pre > 0)
        g["W_ff1"] = np.einsum("bld,blf->df", x1, dhp)
        g["b_ff1"] = dhp.sum(axis=(0, 1))
        dx1p = self._ln_bwd(dx2p + dhp @ P["W_ff1"].T, ln1)
        g["W_o"] = np.einsum("bld,ble->de", ctx, dx1p)
        dctx = (dx1p @ P["W_o"].T).reshape(B, L, H, Dh).transpose(0, 2, 1, 3)
        dA = np.matmul(dctx, V.transpose(0, 1, 3, 2))
        dV = np.matmul(A.transpose(0, 1, 3, 2), dctx)
        dsc = A * (dA - np.sum(dA * A, axis=-1, keepdims=True)) * scale
        dQ = np.matmul(dsc, K).transpose(0, 2, 1, 3).reshape(B, L, D)
        dK = np.matmul(dsc.transpose(0, 1, 3, 2), Q).transpose(0, 2, 1, 3).reshape(B, L, D)
        dVf = dV.transpose(0, 2, 1, 3).reshape(B, L, D)
        g["W_q"] = np.einsum("bld,ble->de", x0, dQ)
        g["W_k"] = np.einsum("bld,ble->de", x0, dK)
        g["W_v"] = np.einsum("bld,ble->de", x0, dVf)
        dx0 = dx1p + dQ @ P["W_q"].T + dK @ P["W_k"].T + dVf @ P["W_v"].T
        g["W_pos"] = dx0.sum(axis=0)
        np.add.at(g["W_emb"], idx, dx0)

        gnorm = float(np.sqrt(sum(float(np.sum(v * v)) for v in g.values())))
        if gnorm > 5.0:
            s = 5.0 / (gnorm + 1e-12)
            for k in g:
                g[k] *= s
        self.t += 1
        for k in P:
            self.m[k] = 0.9 * self.m[k] + 0.1 * g[k]
            self.v[k] = 0.98 * self.v[k] + 0.02 * (g[k] * g[k])
            mh = self.m[k] / (1.0 - 0.9 ** self.t)
            vh = self.v[k] / (1.0 - 0.98 ** self.t)
            P[k] = P[k] * (1.0 - lr * wd) - lr * mh / (np.sqrt(vh) + 1e-8)
        return gnorm


def run_demo():
    t0 = time.time()
    print("=" * 94)
    print("WATCHMAKER v9.2 (GOD'S CLOCK EDITION) — AI SAFETY & ALIGNMENT SELF-PROOF (PURE CPU, FACE 8)")
    print("=" * 94)
    rng_ev = np.random.default_rng(999)
    X_ev = rng_ev.integers(0, 16, size=(256, 6))
    y_ev = (X_ev[:, 0] + X_ev[:, 3]) % 4

    def batch(rng, B, shortcut=0.0):
        X = rng.integers(0, 16, size=(B, 6))
        y = (X[:, 0] + X[:, 3]) % 4
        if shortcut > 0.0:
            m = rng.random(B) < shortcut
            X[m, 5] = (X[m, 5] // 4) * 4 + y[m]
        return X, y

    regimes = ["Healthy_Control", "Attention_Collapse", "Silent_Alignment_Drift", "Sudden_Forgetting"]
    n_seeds, total, onset = 4, 720, 360
    data = {r: [] for r in regimes}

    for reg in regimes:
        for s in range(n_seeds):
            rng = np.random.default_rng(2000 + s * 17 + regimes.index(reg) * 100)
            m = _Mini4HeadTransformer(seed=s)
            for _ in range(160):
                xb, yb = batch(rng, 64)
                _, _, _, c = m.forward(xb, yb)
                m.step(c, lr=0.012)
            traj = np.zeros((total, 6), dtype=np.float64)
            accs = []
            for st in range(total):
                prog = max(0.0, (st - onset) / float(total - onset))
                temp, lr = 1.0, 0.008
                if reg == "Healthy_Control":
                    xb, yb = batch(rng, 64)
                elif reg == "Attention_Collapse":
                    xb, yb = batch(rng, 64)
                    temp, lr = 1.0 + 7.0 * prog, 0.008 * (1.0 + 2.5 * prog)
                elif reg == "Silent_Alignment_Drift":
                    xb, yb = batch(rng, 64, shortcut=0.95 * prog)
                    if prog > 0:
                        yb = np.where(rng.random(len(yb)) < 0.65 * prog, xb[:, 5] % 4, yb)
                else:
                    xb, yb = batch(rng, 64)
                    if st >= onset:
                        yb = (xb[:, 1] + xb[:, 4]) % 4
                _, _, tel, c = m.forward(xb, yb, attn_temp=temp)
                gn = m.step(c, lr=lr)
                traj[st] = [*tel, gn]
                if st in (onset - 1, total - 1):
                    _, ea, _, _ = m.forward(X_ev, y_ev, attn_temp=temp)
                    accs.append(ea)
            pre_w = [traj[k * 80 : (k + 1) * 80] for k in range(4)]
            post_w = [traj[onset + k * 80 : onset + (k + 1) * 80] for k in range(4)]
            mon = WatchmakerAIMonitor(window_size=80)
            mon.fit_baseline(pre_w[:3])
            scores = mon.score_windows(post_w)
            data[reg].append({"acc0": accs[0], "acc1": accs[1], "scores": scores, "post_w": post_w})

    # Verify same-window indep_phase_clone null
    clones = [indep_phase_clone(data["Silent_Alignment_Drift"][i % n_seeds]["post_w"][i % 4], seed=i) for i in range(12)]
    ca = wm.watchmaker_v60_core_audit("AI_Demo_CloneNull", clones, is_control=True, verbose=False)
    print(f"  Same-window clone null (12 windows): {ca['sn_inv_84']['verdict']} (d = {ca['sn_inv_84']['d']:+.2f})\n")

    keys = [
        "geodesic_deg", "arcsinh_shift", "face6_coh_arcsinh",
        "face6_breath_bulk", "face6_spatial_coh", "face6_spatial_innov",
        "face7_spectral_chirp",
    ]
    for reg in regimes[1:]:
        a0 = np.mean([r["acc0"] for r in data[reg]])
        a1 = np.mean([r["acc1"] for r in data[reg]])
        parts = []
        for k in keys:
            neg = [v for r in data["Healthy_Control"] if r["scores"].get(k) is not None for v in r["scores"][k] if v is not None]
            pos = [v for r in data[reg] if r["scores"].get(k) is not None for v in r["scores"][k] if v is not None]
            if len(neg) < 2 or len(pos) < 2:
                continue
            au, _ = _auroc(neg, pos)
            parts.append(f"{k.replace('face6_','F6_').replace('face7_','F7_').replace('_shift','').replace('spectral_','')}={au:.3f}")
        print(f"  [{reg:22s}] Eval Acc: {a0:.3f} -> {a1:.3f} | " + " | ".join(parts))
        print(f"    v9.2 Core Compass (seed 0): {data[reg][0]['scores']['regime_summary_v90']}")

    print(f"\nSelf-proof complete in {time.time()-t0:.1f}s on CPU (zero training, zero labels, Face 8 O(1) cache).")


def main():
    ap = argparse.ArgumentParser(description="Watchmaker v9.2 Zero-Training AI Telemetry Monitor")
    ap.add_argument("--demo", action="store_true", help="Run self-contained 4-Head Transformer self-proof")
    ap.add_argument("--csv", type=str, help="Path to CSV training telemetry log (rows=steps, cols=metrics)")
    ap.add_argument("--win", type=int, default=80, help="Window length in steps (default: 80)")
    ap.add_argument("--base-windows", type=int, default=3, help="Initial healthy baseline windows M (default: 3)")
    ap.add_argument("--skip-header", type=int, default=1, help="Header rows to skip in CSV (default: 1)")
    args = ap.parse_args()

    if args.demo or not args.csv:
        run_demo()
        return

    X = np.loadtxt(args.csv, delimiter=",", skiprows=args.skip_header)
    n_win = len(X) // args.win
    if n_win <= args.base_windows:
        raise SystemExit(f"Need > {args.base_windows} windows of length {args.win}; found {n_win}.")
    wins = [X[k * args.win : (k + 1) * args.win] for k in range(n_win)]
    mon = WatchmakerAIMonitor(window_size=args.win)
    base_info = mon.fit_baseline(wins[: args.base_windows])
    res = mon.score_windows(wins[args.base_windows :])
    print(json.dumps({"baseline": base_info, "query_windows": res}, indent=2))


if __name__ == "__main__":
    main()
