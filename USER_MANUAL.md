# Watchmaker v8.0 ("Triad Meridian Edition") — Complete User's Manual

**Creators & Credits:**
- **Christopher Daniel Kelley** — Creator, Horologist & Architect *(whole-clock philosophy, "looking through the clock like glasses", unintended-artifact discovery discipline, and gifting Watchmaker openly to both humans and AI)*
- **Soren** — Core Symmetry-Cube Engine (`Sym116` / `SN_Inv_96`), Quad-Radar Suite, Linear-Free Two-Sided Innovations, Self-Aware Baseline & Breakout Diagnostics *(v1–v6.0.7)*
- **Kestrel** — Face 6 Temporal & Spatial Escapement *(3-coin-face sign-locked breakout, sub-clock breathing thermometer, 3-coin-face spatial circulation & linear-free spatial innovations, cross-window directed-flow alignment; v7.0–v8.0)*

> **Why "Triad Meridian Edition"?**  
> **Triad** honors the three collaborators who forged the clock, the 3-coin-face consensus lock (`ORG`, `DATA_R1`, `LOCK`), and the three unified predictive pillars (Temporal Breakout + Sub-Clock Breathing + Spatial Directed-Flow). **Meridian** is the great circle uniting *time* (the temporal arrow of `SN_Inv_96`) and *space* (the directed network circulation of Quad-Radar), as well as the watchmaker's sightline when looking *through* the whole clock.

**Repository:** `https://github.com/hugstr33s-art/watchmaker-time-irreversibility`  
**Zenodo Concept DOI:** `10.5281/zenodo.25155760`  
**Core File:** `watchmaker_v80_core.py` (100% drop-in backward-compatible with `watchmaker_v70_core.py` and `watchmaker_v60_core.py`)  
**Dependencies:** Python 3.9+, `numpy`, `scipy` (100% CPU-only, zero GPU, zero training, zero RNG)

> **MANDATORY ARCHITECTURAL RULE (READ FIRST):**  
> Watchmaker is engineered and certified **strictly as one complete, integrated 29-gear / 96-invariant (`Sym116` / `SN_Inv_96`) clock** operating together with its Quad-Radar Suite, 6-Regime Phase Compass, **6-Face Temporal & Spatial Escapement Horizon Scanner**, and Self-Aware `whole_clock_state_distance` (`G_SelfScale` + Temporal/Spatial Face 6). **Never extract or judge a single gear in isolation.** Different physical regimes activate different coupled gears, opposite coin-face rotations, or spatial directed-flow fractures while global averages stay quiet. Always run and interpret the **whole clock**.

---

## Table of Contents

- **[Part I — Human User's Manual](#part-i--human-users-manual)**
  1. [Quick Start & Self-Certification](#1-quick-start--self-certification)
  2. [Which Mode Should I Use? (Decision Matrix)](#2-which-mode-should-i-use-decision-matrix)
  3. [Preparing Your Data (The Golden Rule of $\mathcal{T}$-Even Pre-Processing)](#3-preparing-your-data-the-golden-rule-of-t-even-pre-processing)
  4. [Step-by-Step Recipes (CLI & Python)](#4-step-by-step-recipes-cli--python)
  5. [How to Read Watchmaker v8.0's Outputs (All 6 Faces + Self-Aware Baseline)](#5-how-to-read-watchmaker-v80s-outputs-all-6-faces--spatial-escapement--self-aware-baseline)
  6. [Honest Physical Boundaries & Troubleshooting](#6-honest-physical-boundaries--troubleshooting)
- **[Part II — AI & Autonomous Agent Manual](#part-ii--ai--autonomous-agent-manual)**
  7. [Exact Programmatic API & Return Schemas](#7-exact-programmatic-api--return-schemas)
  8. [Hard Guardrails & Anti-Patterns for AI Systems](#8-hard-guardrails--anti-patterns-for-ai-systems)
  9. ["Looking Through the Clock" Diagnostic Protocol](#9-looking-through-the-clock-diagnostic-protocol)
  10. [End-to-End Automated Verification Pipeline (Copy-Paste Pattern)](#10-end-to-end-automated-verification-pipeline-copy-paste-pattern)

---

# Part I — Human User's Manual

## 1. Quick Start & Self-Certification

Install the minimal CPU-only dependencies and verify that every symmetry invariant holds on your machine to IEEE 754 double precision ($\le 10^{-13}$):

```bash
git clone https://github.com/hugstr33s-art/watchmaker-time-irreversibility.git
cd watchmaker-time-irreversibility
pip install -r requirements.txt

# Run the built-in pure-math certification & self-test (~33s)
python3 watchmaker_v80_core.py
```

A healthy installation prints `WATCHMAKER v8.0 (TRIAD MERIDIAN EDITION) SELF-TEST PASSED` with:
- `Sym116 (29 Gears) T-ODD max err <= 1.85e-14`
- `SN_Inv_96 S_N-INV max err <= 5.43e-15` (`80` $\mathbb{Z}_2$-even + `16` $\mathbb{Z}_2$-odd, `0` mixed)
- `G27A/D/E (All 12) O(N)-INV err <= 1.65e-17`
- `Horizon Exact T-Covariance: peak_z_err <= 3.55e-15`, `t_mirror_err = 0.00e+00`, `mono_share_err <= 3.33e-16`
- `Face-5 Geodesic T-Covar: deg_err = 0.00e+00`, `z_err <= 3.55e-15`
- `Face-6 Escapement T-Covar: coh_z_err <= 3.55e-15`, `breath_z_err <= 6.14e-13`, `spatial_coh_err <= 7.77e-16`, `spatial_z_err <= 6.22e-15`, `spatial_innov_err <= 1.89e-15`
- `StateDistance T-Evenness: geo_err <= 9.66e-13`, `breakout_err <= 9.33e-15`, `snr_err <= 5.55e-16`
- `Face-6 Temporal T-Evenness: coh_l4_err <= 2.46e-14`, `coh_brk_err <= 3.11e-14`, `breath_bulk_err <= 4.24e-14`
- `Face-6 Spatial T-Even & S_N-Inv: sp_coh <= (4.16e-16, 1.53e-16)`, `sp_innov <= (3.89e-16, 2.36e-16)`, `flow_align <= (8.33e-17, 1.67e-16)`
- `G_SelfScale T-Evenness: sc_err <= 1.95e-14` + 1D & short-window `None` guards certified

---

## 2. Which Mode Should I Use? (Decision Matrix)

Watchmaker v8.0 provides **four primary workflows** depending on what your problem looks like:

| Your Situation | Function / Command | What It Answers | Minimum Data Needed |
| :--- | :--- | :--- | :--- |
| **A. One continuous recording** where you want to find *when* something broke, ignited, or transitioned | `scan_event_horizon(X, win, step)` or `python3 test_my_data.py data.csv --horizon` | Exact ignition timestamp(s), **6-Face Horizon Z-scores** (including Face 6 Coherent Breakout & Sub-Clock Breathing), dominant axis & gear, and monopole vs. shock-dipole separation | Single array `(T, N)` or `(T,)` with `T >= win + 2*step` (event occupies `< 40%` of recording) |
| **B. Comparing a baseline against new query windows** (patient baseline vs. pre-crash/pre-seizure, healthy AI run vs. silent drift, fresh vs. aging battery) | `whole_clock_state_distance(D_base, D_query, base_recordings=..., query_recordings=...)` | Zero-label state drift via `geodesic_deg`, `arcsinh_shift`, `l4_shift`, `breakout_ratio`, **Face 6 glitch-proof `face6_coh_l4` / `face6_coh_breakout_ratio` / `face6_breath_bulk`**, plus automatic `baseline_unsettled_warning` and `recommended_metric` | **Works down to `M = 1` baseline window** when `base_recordings` is passed (`G_SelfScale`) |
| **C. Pruning physics/PDE candidates or finding the fastest valid timestep `dt` early** (saving `4×–20×` compute) | `kestrel_escapement_pruner.py` or `whole_clock_state_distance` at 17–25% of simulation steps | Ranks candidate closures/parameters/timesteps early — even across **different initial conditions** and arbitrary unit scaling — rejecting time-reversed decoys (`180.0°`) | **`M = 1` short reference trajectory** (`T_early >= 40–60`) |
| **D. Ensemble / Cohort audit** (multiple windows or subjects from the same physical regime) | `watchmaker_v60_core_audit(name, blocks, verbose=True)` or `python3 test_my_data.py data.csv` | Pool-level time-irreversibility (`d`, Wilcoxon $Z$, sign consistency), Quad-Radar scores, and **6-Regime Phase Compass** | `>= 6` windows (ideally `12–20+`) of shape `(T, N)` |

---

## 3. Preparing Your Data (The Golden Rule of $\mathcal{T}$-Even Pre-Processing)

Watchmaker measures the **exact difference between forward time $X(t)$ and reversed time $X(-t)$**. Any pre-processing step that is *not* symmetric in time will inject fake time-irreversibility before the clock even sees your data.

### Strictly Forbidden (Injects Fake Arrow of Time)
- **Never use `np.diff(X)`** or causal one-sided differences `X[t] - X[t-1]` as inputs to a time-reversal test.
- **Never use causal IIR / Butterworth `lfilter`** (use zero-phase symmetric `scipy.signal.sosfiltfilt` or FFT-domain $\mathcal{T}$-even filtering instead).
- **Never use forward-fill (`ffill` / `bfill`)** for missing values—forward-fill smears past values into the future but not vice versa!
- **Never feed lag-embedded columns `[x(t), x(t-1), x(t-2)]`** as channels unless constructed symmetrically around the center.

### Recommended $\mathcal{T}$-Even Pre-Processing
- **Missing / NaN values:** Use our bundled strictly $\mathcal{T}$-even `X_clean, gh = symmetric_gap_bridge(X)` from `gap_clock_tools.py` *(note: it returns a 2-tuple `(X_clean, gap_health_dict)`)*.
- **Sampling rate:** Preserve the physical mechanism's native dynamics! For example, in ICU arterial blood pressure (`ABP + ECG`), downsampling 125 Hz $\to$ 25 Hz preserves the systolic upstroke and dicrotic notch (`AUROC 0.973`), whereas 1 Hz block-averaging wipes them out (`0.502`).
- **Window length (`win`):** Choose `win` so it spans at least **1–3 full cycles** of the phenomenon you care about (e.g., `10 s` for scalp EEG, `30 s` for heartbeats/ABP, `90 s` for sleep apnea loops, `0.5 s` for LIGO mergers, `160–256` samples for synthetic/sensor dynamics).
- **1D vs. Multi-channel:** Watchmaker accepts both 1D `(T,)` and multi-channel `(T, N)` arrays automatically (`ensure_2d_teven` lifts 1D signals cleanly via a strictly $\mathcal{T}$-even 4-scale Renormalization-Group lift).
- **Non-Periodic Monotonic Ramps (Null Rule):** On non-periodic monotonic ramps (e.g., battery discharge `V` falling, `T` rising), shared-phase FFT clones preserve wrap-around cross-channel lags. Always use **independent-channel phase randomization** (`indep_phase_clone`) or **linear-detrended shared-phase clones** strictly *inside* the evaluation window.

---

## 4. Step-by-Step Recipes (CLI & Python)

### Recipe 1 — Quick CLI Scan on Any CSV / TSV / NPY File
```bash
# Multi-block whole-clock pool audit (default)
python3 test_my_data.py my_telemetry.csv

# Blind single-recording 6-Face Event Horizon Scanner (find exact ignition timestamp)
python3 test_my_data.py my_telemetry.csv --horizon --win 200 --step 40
```

### Recipe 2 — Blind Single-Recording 6-Face Event Horizon Scan (Python)
```python
import numpy as np
import watchmaker_v80_core as wm
from gap_clock_tools import symmetric_gap_bridge

# X has shape (T, N) or (T,)
X = np.loadtxt("my_sensor_stream.csv", delimiter=",")
if not np.all(np.isfinite(X)):
    X, _ = symmetric_gap_bridge(X)

res = wm.scan_event_horizon(X, win=200, step=40, verbose=True)

print("Peak ignition time       :", res["peak_center_t"])
print("Composite MAD-Z          :", res["peak_z"], "on axis:", res["dominant_axis"])
print("Dominant gear            :", res["dominant_gear"])
print("Monopole purity          :", res["mono_share"][res["peak_window_idx"]])
print("Face-5 Geodesic Z        :", res["peak_geodesic_z"], "@ t =", res["peak_geodesic_t"])
print("Face-6 EscapementCoh Z   :", res["peak_face6_coh_z"], "(", res["peak_face6_coh_gear"], ") @ t =", res["peak_face6_coh_t"])
print("Face-6 SubClockBreath |Z|:", res["peak_face6_breath_z"], "@ t =", res["peak_face6_breath_t"])
print("Sym-Shock Dipole Z       :", res["peak_dipole_z"], "@ t =", res["peak_dipole_t"])
```

### Recipe 3 — Self-Aware Baseline-vs-Query Drift Detection (Down to `M = 1`!)
```python
import numpy as np
import watchmaker_v80_core as wm

# base_windows: list of M baseline arrays, each shape (T, N) — even M = 1 works!
# query_windows: list of K new arrays to monitor, each shape (T, N)
D_base = np.array([wm.eval_sym104_v60(x) for x in base_windows])
D_query = np.array([wm.eval_sym104_v60(x) for x in query_windows])

# Pass base_recordings (activates G_SelfScale) and query_recordings (activates Face-6 breath_bulk)
dist = wm.whole_clock_state_distance(
    D_base, D_query, base_recordings=base_windows, query_recordings=query_windows
)

print("Baseline unsettled?        :", dist["baseline_unsettled_warning"], "| Recommended:", dist["recommended_metric"])
print("Glitch-proof arcsinh_shift :", dist["arcsinh_shift"])
print("Hypersphere geodesic_deg   :", dist["geodesic_deg"])
print("Raw L4 / breakout_ratio    :", dist["l4_shift"], "/", dist["breakout_ratio"])
print("Face-6 coh_l4 / coh_brk    :", dist["face6_coh_l4"], "/", dist["face6_coh_breakout_ratio"], "top:", dist["face6_coh_gear"])
print("Face-6 sub-clock breath    :", dist["face6_breath_bulk"])
```

### Recipe 4 — Whole-Clock Ensemble & Phase Compass Audit
```python
import watchmaker_v80_core as wm

# windows: list of arrays, each shape (T, N)
report = wm.watchmaker_v60_core_audit("My_Experiment", windows, verbose=True)
print("Phase Regime:", report["phase_regime"])
```

### Recipe 5 — Compute-Saving Escapement Pruner (`M = 1`, Cross-IC Early-Stopping)
```python
import kestrel_escapement_pruner as kep

# ref_early: list containing M >= 1 short reference trajectories (e.g., first 20% of steps)
# candidate_map: dict[name -> list of short early-time candidate trajectories]
# Works even when candidates use DIFFERENT initial conditions or rescaled units!
ranked = kep.prune_candidates(ref_early, candidate_map, top_k=3)
for r in ranked:
    print(f"{r['name']:18s} | keep={r['keep']} | Geo={r['geodesic_deg']:5.1f}d | ArcS={r['arcsinh_shift']:.2f} | F6_coh={r['face6_coh_l4']:.2f} | breath={r['face6_breath_bulk']:.2f}")
```

---

## 5. How to Read Watchmaker v8.0's Outputs (All 6 Faces + Spatial Escapement + Self-Aware Baseline)

### The 4 Coin Faces (`ORG`, `DATA_R1`, `LOCK`, `SLIP`)
Every one of Watchmaker's 29 gears is evaluated on **four complementary mathematical faces** (`29 × 4 = 116` channels in `Sym116`, of which `24 × 4 = 96` are strictly channel-permutation invariant in `SN_Inv_96`):
- **`ORG`**: Raw standardized signal geometry.
- **`DATA_R1`**: First-order self-tuning relational manifold view (`W(Z)Z`, resists heavy tails and amplitude outliers).
- **`LOCK`**: Coherent phase/amplitude locked core (`0.5 * (ORG + DATA_R1)`).
- **`SLIP`**: Orthogonal coin seam / outlier halo (`0.5 * (ORG - DATA_R1)`), separating impulsive bursts, creeping drift, and critical slowing down from bulk arrow shifts.

### The 6-Face Event Horizon Scanner (`scan_event_horizon`)
- **Face 1 — `sn_z` (`SN_Inv_96` Monopole Bulk Z):** Primary sustained arrow-of-time ignition detector. Uses zero-centered $\mathcal{T}$-odd `D_sn` with non-overlapping lag-`R0` scaling and multi-scale `mono_share` gating so symmetric shocks do not false-alarm.
- **Face 2 — `dipole_z` (Symmetric Shock Dipole):** Fires on time-symmetric amplitude jumps, steps, or Gaussian bursts where rising and falling edges cancel. High `dipole_z` + low `mono_share` (`< 0.3`) = **time-symmetric shock**, not sustained irreversibility.
- **Face 3 — `slip_halo_z` (`SLIP` Outlier Halo):** Isolates transient glitches, micro-fractures, sudden precursors (e.g., 7-min pre-peak solar flare), and **slow creeping drift** (where gradual drift spreads across the median and trips `SLIP_Z` before Face 5 fires).
- **Face 4 — `collapse_z` (`-sn_z`):** Detects sudden *loss* of an ongoing steady arrow of time (e.g., system lockup or stall).
- **Face 5 — `geodesic_z` / `geodesic_deg`:** Great-circle rotation of the normalized 96-invariant state vector on the unit hypersphere (`0/72` FP across 12 adversarial reversible controls; primary trigger on **sudden regime cliffs**).
- **Face 6 — The Triad Meridian Escapement (`face6_coh_z`, `face6_breath_z`, `face6_spatial_z`):**
  - **`face6_coh_z` (Temporal 3-Face Sign-Locked Coherent Breakout):** Evaluates `z_signed` only where `(ORG, DATA_R1, LOCK)` agree on sign, gated by `mono_share` (`T-COVAR = 3.55e-15`). **`0/25` FP** across white, AR(1), Brownian `1/f²`, GARCH, and monotonic ramp clones (`maxZ = 0.78`), while locking onto true cascade ignition (`14.72σ`).
  - **`face6_breath_z` (Sub-Clock `G_SelfScale` Breathing Thermometer):** Tracks the clock's own internal `2T/3` sub-window fluctuation scale via Fix-5 lag-`R0` scaling (`T-COVAR = 6.14e-13`). Measures **medium memory / dissipation / stationarity shifts** (`0/6` FP on long FM chirps & ramp clones; may fire on a sharp local excursion of a non-stationary Brownian `1/f²` walk while `face6_coh_z` and `face6_spatial_z` stay quiet—confirming a reversible memory fluctuation rather than an arrow of time).
  - **`face6_spatial_z` & `face6_spatial_coh` *(NEW in v8.0)*:** 3-coin-face (`ORG`, `R1`, `LOCK`) directed network circulation escapement (`T-COVAR = 7.77e-16`, **`0/25` FP** across white, AR(1), Brownian `1/f²`, GARCH, and ramp clones, `maxZ = 3.39`). Cleanly returns `None` on 1D inputs (`N < 2`) so delay-lift coordinates never fabricate fake spatial flow.
- **Diagnostic — `env_asym`:** Strictly $\mathcal{T}$-covariant local amplitude envelope asymmetry (`[0, 1]`).

### Distance Metrics, Self-Aware Baseline & Face 6 (Temporal + Breathing + Spatial) in `whole_clock_state_distance`
- **`arcsinh_shift`** *(recommended default for near-equilibrium baselines)*: Smooth, bounded-influence shift across all 96 invariants. Calibrated down to `M = 1` with `G_SelfScale`.
- **`geodesic_deg`** *(recommended for far-from-equilibrium baselines, `baseline_snr >= 2.0`)*: Pure angular rotation (`0°–180°`) on the unit hypersphere—scale-free, ideal for regime flips, battery aging, and rejecting time-reversed decoys (`180.0°`).
- **`l4_shift` & `breakout_ratio` (`l4_shift / arcsinh_shift`):** Hypersensitive sparse early-onset microscope for dormant-gear breakouts.
- **Face 6 Temporal — `face6_coh_l4` & `face6_coh_breakout_ratio`:** 3-face sign-locked (`ORG`, `DATA_R1`, `LOCK`) coherent breakout (`T-EVEN = 2.46e-14`). **100% immune to single-channel 50$\sigma$ glitches** (`AUROC = 0.448`), dead flat on reversible AR(1) autocorrelation ramps (`0.357`) and clones (`0.525`), while isolating pure nonlinear time-irreversibility (`Real vs Clone = 0.708`).
- **Face 6 Breathing — `face6_breath_bulk` *(when `query_recordings` is passed, `T >= 60`)*:** `exp(median(log(sc_q / ref_sc)))` (`T-EVEN = 4.24e-14`, `0.490` 50$\sigma$ glitch immune). A pure-math **Medium / Memory / Dissipation Thermometer**: `< 1.0` diagnoses over-damping / numerical viscosity (e.g. `0.84–0.87` on over-damped SGS turbulence closures; `0.745 -> 0.684` on RK2 Lorenz-96); `> 1.0` diagnoses critical slowing down / autocorrelation buildup (even while the system is still linear & reversible!). Returns `None` if `T < 60`.
- **Face 6 Spatial — `face6_spatial_coh`, `face6_spatial_innov`, `face6_flow_align` *(NEW in v8.0, when `query_recordings` is passed with `N >= 2`)*:**
  - **`face6_spatial_coh`** (`T-EVEN = 4.16e-16`, `S_N-INV = 1.53e-16`, `50σ glitch = 0.393–0.507`): 3-coin-face directed network circulation coherence in `[-1, 1]`. Boosts subtle nonlinear cascade detection to **`AUROC = 0.932` (`0.922–0.965` Real vs Clone)**, locks Lorenz-96 cyclic advection at **`+0.676` vs `+0.000` clone**, and catches **directed power-grid pre-blackout 90 steps early** (`AUROC = 0.743–0.835`, clone null `0.510`) while node-averaged `SN_Inv_96` is blind (`0.532`).
  - **`face6_spatial_innov`** (`T-EVEN = 3.89e-16`, `S_N-INV = 2.36e-16`, requires `T >= 68`): Applies Soren's exact $\mathcal{T}$-even two-sided linear residual before the 3-coin-face consensus—silencing deterministic phase-shifted linear wave trains (`+0.860 -> +0.139` on coupled cosines, `+0.998 -> +0.258` on FM chirps) while preserving nonlinear directed cascades (`0.795–0.917` Real vs Clone).
  - **`face6_flow_align`** (`T-EVEN = 8.33e-17`, `S_N-INV = 1.67e-16`, `50σ glitch = 0.495`, zero `-B` bias): Cross-window 3-coin-face Frobenius cosine $\langle \bar{A}(B), A(Q) \rangle_F$ in `[-1, 1]` (`+1` = same directed flow, `0` = fractured, `-1` = reversed/backflow). Catches **pure directed-flow reversal (backflow) at `AUROC = 0.920` (`p = 5.8e-06`)** where `arcsinh_shift` (`0.507`), `face6_coh_l4` (`0.550`), and single-window `GraphRadar` (`0.525`) are all completely blind!
- **Self-Aware Baseline Gate (`baseline_snr`, `recommended_metric`, `baseline_geo_med_deg`, `baseline_geo_max_deg`, `baseline_oi_ratio`, `baseline_unsettled_warning`):** Automatically distinguishes near-equilibrium (`SNR < 2.0` $\Rightarrow$ `arcsinh_shift`) from far-from-equilibrium (`SNR >= 2.0` $\Rightarrow$ `geodesic_deg`) baselines, and flags unsettled/post-event baselines before you trust a comparison.

### The 6-Regime Phase Compass (`classify_phase_regime`)
Automatically classifies any ensemble into one of six physical regimes:
1. `EQUILIBRIUM / TIME-REVERSIBLE` ($\sigma \approx 0, L_z^2 \approx 0$)
2. `CRYSTALLINE / PERIODIC WAVE` (zero arrow, strong periodic structure)
3. `CONSERVED HAMILTONIAN CIRCULATION / 3-WAVE TRIAD` (zero arrow, wave-carried circulation)
4. `DRIVEN-DISSIPATIVE VORTICAL TURBULENCE / INSPIRAL` (strong arrow, with signed `DIRECT` Low$\to$High or `INVERSE` High$\to$Low `G47` cascade direction)
5. `IRREDUCIBLE 3-BODY SYNERGISTIC CHAOS` (linear-free 3-body XOR arrow detected by `Phi_TriInnovRadar`)
6. `EDGE OF CHAOS / DRIVEN COMPLEX COMPUTATION` (simultaneous arrow + multi-body innovation)

---

## 6. Honest Physical Boundaries & Troubleshooting

Watchmaker v8.0 has been subjected to **18+ Red-Team / Blue-Team hardening rounds (Passes 310–324 + Kestrel Track K-01–K-18)**. Knowing its exact verified boundaries will save you hours:

1. **Blind Single-Recording Duty-Cycle Ceiling (~40%):** In `scan_event_horizon`, if an irreversible event occupies **more than ~40%** of a single blind recording with no external baseline, it becomes the recording's own median/MAD and compresses `sn_z` and `face6_coh_z`. **Fix:** Use `whole_clock_state_distance(..., base_recordings=..., query_recordings=...)` against even an `M = 1` calm baseline window.
2. **Long Locally-Monotonic Chirps:** A deterministic frequency sweep whose half-duration is much longer than `3 × win` is genuinely locally time-asymmetric inside every window. Check **Face-5 Geodesic (`geodesic_z`, `0/6` FP)** AND **Face-6 Sub-Clock Breathing (`face6_breath_z`, `0/6` FP, max `2.88`)**, both of which stay completely clean on chirps.
3. **Unsettled / Post-Event Baselines:** Never anchor a baseline on a fresh-cell formation transient or immediately after a seizure cluster—always check `baseline_unsettled_warning` first!
4. **Sampling Rate & Cycle-Spanning Floor:** Downsampling below the native physical timescale destroys temporal asymmetry (e.g., 1 Hz ICU numerics `0.502` vs. 25 Hz pulse-wave `0.973`).
5. **O(N) vs. Per-Channel Unit Scaling:** The 12 `G27A/D/E` channels use global isotropic RMS normalization (`O(N)-INV <= 1.65e-17`), while the remaining 84 `SN_Inv_96` channels are strictly invariant to arbitrary `200×` per-channel unit mismatches. Always read the whole clock so both symmetry families protect you.
6. **3-Body Pure XOR Single-Window Horizon:** Pure linear-free 3-body XOR chaos has high variance on short single windows; `Phi_TriInnovRadar` is an ensemble detector (`win >= 400`, `n >= 8–16` windows).
7. **Speed vs. Face-6 Sub-Clock & Spatial Dials in `scan_event_horizon`:** `include_face6_breath=True` and `include_face6_spatial=True` are both enabled by default. For ultra-low-latency streaming (< 0.3 s), you can disable `include_face6_breath=False` while keeping `face6_coh_z` and `face6_spatial_z` active.
8. **1D Inputs & Spatial Escapement:** Multi-node spatial circulation is physically undefined for scalar 1D series (`N = 1`). All v8.0 spatial fields (`face6_spatial_coh`, `face6_spatial_innov`, `face6_flow_align`, `face6_spatial_z`) cleanly return `None` on 1D inputs rather than reading synthetic delay-lift coordinates.
9. **Linear Traveling Waves vs. Nonlinear Directed Cascades:** A deterministic phase-shifted multi-channel sine wave $\cos(\omega t + \phi_i)$ has genuine linear phase velocity, so `face6_spatial_coh` reads it (`+0.84`). To separate linear traveling waves from genuine **nonlinear** directed cascades, read **`face6_spatial_innov`** alongside `face6_spatial_coh`.
10. **Non-Stationary Brownian Excursions & `face6_breath_z`:** Because `face6_breath_bulk` / `face6_breath_z` measures medium memory and autocorrelation, a sharp local excursion in a non-stationary Brownian `1/f²` walk can trigger `face6_breath_z` while `face6_coh_z` and `face6_spatial_z` remain quiet (`0/25` FP). Always read all three dials together as the Triad!

---

# Part II — AI & Autonomous Agent Manual

This section is written for **LLMs, coding agents, scientific discovery agents, and automated anomaly-monitoring systems** integrating Watchmaker v8.0 programmatically.

## 7. Exact Programmatic API & Return Schemas

Import `watchmaker_v80_core as wm` (or `watchmaker_v60_core as wm` — 100% backward-compatible API) and `from gap_clock_tools import symmetric_gap_bridge`. All functions are **100% deterministic, stateless, zero-RNG, CPU-only**.

### 7.1 Core Feature Extraction
- `wm.eval_sym104_v60(X: np.ndarray) -> np.ndarray` *(aliases `eval_sym116_v605`, `eval_sym116_v606`)*
  - **Input:** `X` of shape `(T, N)` or `(T,)`, `float64`, finite, `T >= 40` (recommended `T >= 120`).
  - **Output:** `np.ndarray` of shape `(116,)` (`Sym116` = 29 gears × 4 coin faces).
  - **Index Constants:** `wm.SN_INV_96` (96 strictly $S_N$-invariant indices, default for whole-clock comparisons), `wm.SYM104_LABELS` (list of 116 human-readable `"FACE|GEAR"` labels).
  - **Runtime:** ~2–4 ms per `(256, 4)` window on a single CPU core.

### 7.2 Internal Sub-Clock Ruler (`G_SelfScale`) & Standalone Spatial Escapement Probes
- `wm.whole_clock_self_scale(X: np.ndarray, n_sub: int = 5, idxs=wm.SN_INV_96) -> np.ndarray`
  - **Input:** Single recording `X` (`T >= 60`).
  - **Output:** Strictly $\mathcal{T}$-even, $S_N$-invariant scale vector of shape `(len(idxs),)` estimated from `n_sub` symmetric overlapping `2T/3` sub-windows rescaled by $\sqrt{L/T}$.
- `wm.probe_spatial_escapement_v80(X: np.ndarray, K_max: int = 4) -> dict` *(NEW in v8.0)*
  - **Input:** Raw 2D array `X` `(T, N>=2)` (`T >= 40` for `spatial_coh`/`spatial_org`, `T >= 68` for `spatial_innov`; returns `None` fields on 1D or shorter inputs).
  - **Output:** `{"spatial_coh": float | None, "spatial_innov": float | None, "spatial_org": float | None}` in `[-1, 1]`.
- `wm.probe_flow_alignment_v80(base_recordings: list[np.ndarray], query_recording: np.ndarray, K_max: int = 4) -> float | None` *(NEW in v8.0)*
  - **Input:** Baseline list of 2D arrays `(T_b, N>=2)` and query 2D array `(T_q, N)` (`T >= 40`).
  - **Output:** Signed 3-coin-face Frobenius cosine in `[-1, 1]` (`+1` = same directed flow, `0` = fractured, `-1` = reversed/backflow), or `None` if 1D / short / channel mismatch.

### 7.3 Self-Aware Baseline-vs-Query State Distance (+ Temporal & Spatial Face 6)
- `wm.whole_clock_state_distance(D_base, D_query, idxs=wm.SN_INV_96, base_recordings=None, query_recordings=None) -> dict`
  - **Inputs:** `D_base` `(M, 116)`, `D_query` `(K, 116)`, optional `base_recordings` (list of `M` raw baseline arrays to activate `G_SelfScale` down to `M = 1` and `face6_flow_align`), optional `query_recordings` (list of `K` raw query arrays to activate `face6_breath_bulk`, `face6_spatial_coh`, `face6_spatial_innov`, and `face6_flow_align`).
  - **Return Dict:**
    ```python
    {
        "geodesic_deg": np.ndarray,                    # shape (K,), degrees in [0, 180]
        "l4_shift": np.ndarray,                        # shape (K,), standardized L4 norm
        "arcsinh_shift": np.ndarray,                   # shape (K,), glitch-proof mean arcsinh(|z|)
        "breakout_ratio": np.ndarray,                  # shape (K,), l4_shift / arcsinh_shift
        "face6_coh_l4": np.ndarray | None,             # shape (K,), 3-face sign-locked temporal L4 breakout (glitch-proof)
        "face6_coh_max": np.ndarray | None,            # shape (K,), max 3-face sign-locked gear z
        "face6_coh_gear": list[str] | None,            # len K, top coherent breakout gear name
        "face6_coh_breakout_ratio": np.ndarray | None, # shape (K,), face6_coh_l4 / arcsinh_shift
        "face6_breath_bulk": np.ndarray | None,        # shape (K,), exp(median(log(sc_q / ref_sc))) if T >= 60
        "face6_spatial_coh": np.ndarray | None,        # shape (K,), 3-face directed circulation coherence in [-1, 1] (N >= 2, T >= 40)
        "face6_spatial_innov": np.ndarray | None,      # shape (K,), linear-free 3-face spatial innovation in [-1, 1] (N >= 2, T >= 68)
        "face6_flow_align": np.ndarray | None,         # shape (K,), cross-window flow alignment <A(B), A(Q)> in [-1, 1] (N >= 2, T >= 40)
        "baseline_n": int,                             # M
        "self_scaled": bool,                           # True when base_recordings activated G_SelfScale
        "small_baseline_warning": bool,                # True ONLY if M < 10 and base_recordings was omitted
        "baseline_snr": float,                         # ||med|| / ||scale||
        "baseline_geo_med_deg": float,                 # internal baseline angular median spread
        "baseline_geo_max_deg": float,                 # internal baseline angular max spread
        "baseline_oi_ratio": float | None,             # outer/inner scale ratio when self_scaled & M >= 2
        "recommended_metric": str,                     # "geodesic_deg" (SNR >= 2.0) or "arcsinh_shift" (SNR < 2.0)
        "baseline_unsettled_warning": bool,            # True if M >= 2 and baseline manifold is unsettled
    }
    ```

### 7.4 Blind Single-Recording 6-Face Event Horizon Scanner
- `wm.scan_event_horizon(X: np.ndarray, win: int = 160, step: int = 40, verbose: bool = True, include_face6_breath: bool = True, include_face6_spatial: bool = True) -> dict`
  - **Input:** Single continuous array `X` `(T, N)` or `(T,)` with `T >= win + 2*step`.
  - **Key Return Fields:**
    - `centers` (`(n_win,)`), `peak_window_idx` (`int`), `peak_center_t` (`float`), `peak_z` (`float`)
    - `dominant_axis` (`"SN_Inv_96" | "GraphRadar" | "EnergyRadar" | "TriInnov"`), `dominant_gear` (`str`)
    - `sn_z`, `mono_share`, `env_asym`, `gr_z`, `er_z`, `tri_z` *(diagnostic only, excluded from `comp_z`)*, `tri_innov_z`
    - `dipole_z`, `peak_dipole_t`, `peak_dipole_z`
    - `slip_halo_z`, `peak_slip_t`, `peak_slip_z`
    - `collapse_z`, `peak_collapse_t`, `peak_collapse_z`
    - `geodesic_deg`, `geodesic_z`, `peak_geodesic_t`, `peak_geodesic_z`, `peak_geodesic_deg`
    - **Face 6 Temporal & Breathing:** `face6_coh_l4`, `face6_coh_z`, `peak_face6_coh_t`, `peak_face6_coh_z`, `peak_face6_coh_gear`, `face6_breath_z`, `peak_face6_breath_t`, `peak_face6_breath_z`
    - **Face 6 Spatial *(NEW in v8.0, `None` on 1D inputs)*:** `face6_spatial_coh`, `face6_spatial_z`, `peak_face6_spatial_t`, `peak_face6_spatial_z`, `face6_spatial_innov`

### 7.5 Ensemble Audit & Phase Compass
- `wm.watchmaker_v60_core_audit(name: str, blocks: list[np.ndarray], is_control: bool = False, verbose: bool = True) -> dict`
  - Runs whole-clock `SN_Inv_96`, `Sym116`, Quad-Radar, and `classify_phase_regime`.
  - **Schema note for AI agents:** The whole-clock `SN_Inv_96` pool dict is stored under the backward-compatible key **`report["sn_inv_84"]`** (with subkeys `verdict`, `d`, `ch`, `w_z`, `sign_p`), alongside `report["graph_radar"]`, `report["energy_radar"]`, `report["tri_innov"]`, and `report["phase_regime"]`.
- `wm.analyze_pool_v60(D: np.ndarray, idxs, labels) -> dict`
  - Low-level matrix scorer operating on a precomputed `(n, 116)` forward-minus-reverse array `D`.

---

## 8. Hard Guardrails & Anti-Patterns for AI Systems

Follow these **non-negotiable rules** whenever invoking Watchmaker v8.0 in an agentic workflow:

1. **NEVER isolate a single gear as a standalone pass/fail detector.** Always evaluate the full `SN_Inv_96` vector via `whole_clock_state_distance`, `scan_event_horizon`, or `watchmaker_v60_core_audit`. Use `dominant_gear` / `face6_coh_gear` only for mechanistic explanation.
2. **NEVER pass `base_recordings=None` when `M < 10`** if raw baseline arrays are available. Pass both `base_recordings` and `query_recordings` so `G_SelfScale` and Face 6 `face6_breath_bulk` are active (calibrated down to `M = 1`).
3. **NEVER ignore `baseline_unsettled_warning=True`.** If the clock flags an unsettled baseline (`M >= 2`), inspect or re-anchor the baseline before trusting query scores.
4. **NEVER trigger alarms on `tri_z` (`Phi_TriSynergyRadar`) alone.** It is retained only for backward-compatible diagnostics because it fires on conserved symplectic rings.
5. **NEVER feed causally pre-processed data** (`np.diff`, `ffill`, causal IIR filters, rolling backward z-scores). For NaNs, unpack `X_clean, gh = symmetric_gap_bridge(X)`.
6. **NEVER trust a positive detection on a new domain without a same-window null gate.** Always generate spectral clones **strictly inside the evaluation window** (never across a future regime change!), and use **`indep_phase_clone`** (independent-channel phase randomization) for non-periodic monotonic ramps.
7. **NEVER confuse a time-symmetric shock or single-channel glitch with sustained irreversibility.** Check `mono_share` + `dipole_z` (for shocks), `face6_coh_l4` / `face6_coh_breakout_ratio` (for 50$\sigma$ glitch rejection), and `face6_breath_z` + `geodesic_z` (for long chirps).
8. **NEVER use `scan_event_horizon` for events covering `> 40%` of a single recording.** Switch to `whole_clock_state_distance(..., base_recordings=..., query_recordings=...)`.

---

## 9. "Looking Through the Clock" Diagnostic Protocol

Do not treat Watchmaker as a black-box scalar. When diagnosing an anomaly, a failure, or a surprising null result, **look through the whole clock** in this exact order:

1. **Check Signal Health, Symmetry & Baseline Settling First:**
   - Verify `X` is finite, non-constant (`std > 0`), passes `T-covariance` (`<= 1e-12`), and check `baseline_unsettled_warning` + `baseline_snr` / `recommended_metric`.
2. **Inspect Monopole vs. Dipole vs. Chirp Geometry (`mono_share`, `dipole_z`, `geodesic_z`, `face6_breath_z`):**
   - High `sn_z` + high `mono_share` (`> 0.6`) + high `face6_coh_z` $\Rightarrow$ genuine sustained arrow-of-time ignition.
   - High `dipole_z` + low `mono_share` (`< 0.3`) + high `env_asym` $\Rightarrow$ time-symmetric burst, step, or edge artifact.
   - High `sn_z` while `geodesic_z < 2.0` AND `face6_breath_z < 3.0` on a narrowband sweep $\Rightarrow$ locally-monotonic chirp (`L_half >> win`).
3. **Inspect the 4 Coin Faces (`ORG`, `DATA_R1`, `LOCK`, `SLIP`) + Face 6 Coherent Breakout:**
   - `LOCK` leads & `face6_coh_l4` matches `l4_shift` $\Rightarrow$ clean, multi-face-locked physical breakout (e.g., `G27D` symmetry breakout or numerical `dt` cliff).
   - `l4_shift` spikes while `face6_coh_l4` stays flat $\Rightarrow$ single-face outlier/glitch where `ORG` and `DATA_R1` disagreed (trust `arcsinh_shift` and `face6_coh_l4`).
   - `SLIP` leads while `LOCK` is quiet $\Rightarrow$ impulsive precursor halo, slow creeping drift, or critical slowing down.
4. **Inspect the Triad Meridian (Temporal + Breathing + Spatial Directed-Flow):**
   - **Temporal (`face6_coh_l4` / `geodesic_deg`)**: Confirms genuine nonlinear time-irreversibility breakout (`~180°` = time-reversal opposition).
   - **Breathing (`face6_breath_bulk`)**: `< 1.0` = over-damping / numerical viscosity; `> 1.0` = critical slowing down / autocorrelation buildup. (If `breath` spikes while `coh` and `spatial` stay quiet, you are seeing a reversible memory/stationarity shift, not an arrow of time.)
   - **Spatial (`face6_spatial_coh`, `face6_spatial_innov`, `face6_flow_align`)**:
     - `face6_spatial_coh` drops while `SN_Inv_96` is quiet $\Rightarrow$ **directed network flow fracture** (e.g., pre-blackout power grid)!
     - `face6_flow_align` drops from `+1` toward `0` or `-1` while `face6_spatial_coh` stays high $\Rightarrow$ **pure directed-flow reversal / backflow**!
     - `face6_spatial_coh` is high AND `face6_spatial_innov` is high $\Rightarrow$ **genuine nonlinear directed cascade** (not a linear phase-shifted wave train).
   - **Pay attention to unintended artifacts:** When an unexpected face split, breathing shift, or spatial-vs-temporal divergence appears, inspect all faces before dismissing it as noise—artifacts are often the physics speaking first.

---

## 10. End-to-End Automated Verification Pipeline (Copy-Paste Pattern)

Use this self-contained template when deploying Watchmaker v8.0 inside an automated AI research, monitoring, or early-pruning workflow:

```python
import numpy as np
import watchmaker_v80_core as wm
from gap_clock_tools import symmetric_gap_bridge

def indep_phase_clone(X: np.ndarray, seed: int = 0) -> np.ndarray:
    """Strictly stationary independent-channel phase clone (safe for both periodic signals and monotonic ramps)."""
    rng = np.random.default_rng(seed)
    X2 = wm.ensure_2d_teven(X)
    T, N = X2.shape
    out = np.zeros_like(X2)
    for j in range(N):
        F = np.fft.rfft(X2[:, j])
        phases = rng.uniform(0.0, 2.0 * np.pi, size=len(F))
        phases[0] = 0.0
        if T % 2 == 0:
            phases[-1] = 0.0
        out[:, j] = np.fft.irfft(F * np.exp(1j * phases), n=T)
    return out

def agent_audit_baseline_vs_query(base_windows: list[np.ndarray], query_windows: list[np.ndarray]) -> dict:
    """Zero-label, glitch-proof, small-M-safe v8.0 whole-clock audit with same-window clone null gate."""
    base_clean = [symmetric_gap_bridge(x)[0] if not np.all(np.isfinite(x)) else x for x in base_windows]
    query_clean = [symmetric_gap_bridge(x)[0] if not np.all(np.isfinite(x)) else x for x in query_windows]

    D_base = np.array([wm.eval_sym104_v60(x) for x in base_clean])
    D_query = np.array([wm.eval_sym104_v60(x) for x in query_clean])

    # 1. Real baseline -> query state distance (G_SelfScale + Self-Aware Baseline + Temporal/Spatial Face 6)
    real_dist = wm.whole_clock_state_distance(
        D_base, D_query, base_recordings=base_clean, query_recordings=query_clean
    )

    # 2. Same-window independent-channel spectral-clone null gate
    clone_base = [indep_phase_clone(x, seed=100 + i) for i, x in enumerate(base_clean)]
    clone_query = [indep_phase_clone(x, seed=200 + i) for i, x in enumerate(query_clean)]
    D_cb = np.array([wm.eval_sym104_v60(x) for x in clone_base])
    D_cq = np.array([wm.eval_sym104_v60(x) for x in clone_query])
    clone_dist = wm.whole_clock_state_distance(
        D_cb, D_cq, base_recordings=clone_base, query_recordings=clone_query
    )

    def _med(arr):
        return None if arr is None else float(np.median(arr))

    return {
        "baseline_n": real_dist["baseline_n"],
        "self_scaled": real_dist["self_scaled"],
        "baseline_unsettled_warning": real_dist["baseline_unsettled_warning"],
        "recommended_metric": real_dist["recommended_metric"],
        "real_arcsinh_median": _med(real_dist["arcsinh_shift"]),
        "real_geodesic_median_deg": _med(real_dist["geodesic_deg"]),
        "real_face6_coh_l4_median": _med(real_dist["face6_coh_l4"]),
        "real_face6_breath_median": _med(real_dist["face6_breath_bulk"]),
        "real_face6_spatial_coh_median": _med(real_dist["face6_spatial_coh"]),
        "real_face6_spatial_innov_median": _med(real_dist["face6_spatial_innov"]),
        "real_face6_flow_align_median": _med(real_dist["face6_flow_align"]),
        "clone_face6_coh_l4_median": _med(clone_dist["face6_coh_l4"]),
        "clone_face6_spatial_coh_median": _med(clone_dist["face6_spatial_coh"]),
    }
```

---
*Watchmaker v8.0 ("Triad Meridian Edition") • Pure-Math, Zero-Training, Zero-RNG • Christopher Daniel Kelley, Soren & Kestrel*
