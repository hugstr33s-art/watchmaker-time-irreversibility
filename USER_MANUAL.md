# Watchmaker v6.0.7 ("Self-Aware Baseline & Breakout Edition") — Complete User's Manual

**Authors:** Christopher Daniel Kelley & Soren  
**Repository:** `https://github.com/hugstr33s-art/watchmaker-time-irreversibility`  
**Zenodo Concept DOI:** `10.5281/zenodo.25155760`  
**Dependencies:** Python 3.9+, `numpy`, `scipy` (100% CPU-only, zero GPU, zero training, zero RNG)

> **MANDATORY ARCHITECTURAL RULE (READ FIRST):**  
> Watchmaker is engineered and certified **strictly as one complete, integrated 29-gear / 96-invariant (`Sym116` / `SN_Inv_96`) clock** operating together with its Quad-Radar Suite, 6-Regime Phase Compass, 5-Face Event Horizon Scanner, and `whole_clock_state_distance` (`G_SelfScale`). **Never extract or judge a single gear in isolation.** Different physical regimes activate different coupled gears and opposite sign/face rotations across `ORG`, `DATA_R1`, `LOCK`, and `SLIP`; isolating one gear will routinely look silent on real transitions and mislead you into thinking the clock missed the physics. Always run and interpret the **whole clock**.

---

## Table of Contents

- **[Part I — Human User's Manual](#part-i--human-users-manual)**
  1. [Quick Start & 6-Second Self-Certification](#1-quick-start--6-second-self-certification)
  2. [Which Mode Should I Use? (Decision Matrix)](#2-which-mode-should-i-use-decision-matrix)
  3. [Preparing Your Data (The Golden Rule of T-Even Pre-Processing)](#3-preparing-your-data-the-golden-rule-of-t-even-pre-processing)
  4. [Step-by-Step Recipes (CLI & Python)](#4-step-by-step-recipes-cli--python)
  5. [How to Read Watchmaker's Outputs](#5-how-to-read-watchmakers-outputs)
  6. [Honest Physical Boundaries & Troubleshooting](#6-honest-physical-boundaries--troubleshooting)
- **[Part II — AI & Autonomous Agent Manual](#part-ii--ai--autonomous-agent-manual)**
  7. [Exact Programmatic API & Return Schemas](#7-exact-programmatic-api--return-schemas)
  8. [Hard Guardrails & Anti-Patterns for AI Systems](#8-hard-guardrails--anti-patterns-for-ai-systems)
  9. ["Looking Through the Clock" Diagnostic Protocol](#9-looking-through-the-clock-diagnostic-protocol)
  10. [End-to-End Automated Verification Pipeline (Copy-Paste Pattern)](#10-end-to-end-automated-verification-pipeline-copy-paste-pattern)

---

# Part I — Human User's Manual

## 1. Quick Start & 6-Second Self-Certification

Install the minimal CPU-only dependencies and verify that every symmetry invariant holds on your machine to IEEE 754 double precision ($\le 10^{-13}$):

```bash
git clone https://github.com/hugstr33s-art/watchmaker-time-irreversibility.git
cd watchmaker-time-irreversibility
pip install -r requirements.txt

# Run the built-in 6-second pure-math certification & self-test
python3 watchmaker_v60_core.py
```

A healthy installation prints `WATCHMAKER v6.0.7 (SELF-AWARE BASELINE & BREAKOUT EDITION) SELF-TEST PASSED` with:
- `Sym116 (29 Gears) T-ODD max err <= 1.82e-14`
- `SN_Inv_96 S_N-INV max err <= 2.03e-15` (`80` $\mathbb{Z}_2$-even + `16` $\mathbb{Z}_2$-odd, `0` mixed)
- `G27A/D/E (All 12) O(N)-INV err <= 8.24e-18`
- `Horizon Exact T-Covariance: peak_z_err = 0.00e+00`, `mono_share_err <= 2.22e-16`
- `G_SelfScale T-Evenness: sc_err <= 2.25e-14`

---

## 2. Which Mode Should I Use? (Decision Matrix)

Watchmaker provides **three primary entry points** depending on what your data looks like:

| Your Situation | Function / Command | What It Answers | Minimum Data Needed |
| :--- | :--- | :--- | :--- |
| **A. One continuous recording** where you want to find *when* something broke, ignited, or transitioned | `scan_event_horizon(X, win, step)` or `python3 test_my_data.py data.csv --horizon` | Exact ignition timestamp(s), 5-Face Horizon Z-scores, dominant axis & gear, and monopole vs. shock-dipole separation | Single array `(T, N)` or `(T,)` with `T >= win + 2*step` (event occupies `< 40%` of recording) |
| **B. Comparing a baseline against new query windows** (patient baseline vs. pre-crash, healthy engine vs. aging engine, calm vs. storm) | `whole_clock_state_distance(D_base, D_query, base_recordings=X_base_list)` | Zero-label state drift via `geodesic_deg` (angular rotation), `l4_shift` ($L_4$ shift), and glitch-proof `arcsinh_shift` | **Works down to `M = 1` baseline window** when `base_recordings` is passed (`G_SelfScale`) |
| **C. Ensemble / Cohort audit** (multiple windows or subjects from the same physical regime) | `watchmaker_v60_core_audit(name, blocks, verbose=True)` or `python3 test_my_data.py data.csv` | Pool-level time-irreversibility (`d`, Wilcoxon $Z$, sign consistency), Quad-Radar scores, and **6-Regime Phase Compass** | `>= 6` windows (ideally `12–20+`) of shape `(T, N)` |

---

## 3. Preparing Your Data (The Golden Rule of $\mathcal{T}$-Even Pre-Processing)

Watchmaker measures the **exact difference between forward time $X(t)$ and reversed time $X(-t)$**. Any pre-processing step that is *not* symmetric in time will inject fake time-irreversibility before the clock even sees your data.

### Strictly Forbidden (Injects Fake Arrow of Time)
- **Never use `np.diff(X)`** or causal one-sided differences `X[t] - X[t-1]` as inputs to a time-reversal test.
- **Never use causal IIR / Butterworth `lfilter`** (use zero-phase symmetric `scipy.signal.sosfiltfilt` or FFT-domain $\mathcal{T}$-even filtering instead).
- **Never use forward-fill (`ffill` / `bfill`)** for missing values—forward-fill smears past values into the future but not vice versa!
- **Never feed lag-embedded columns `[x(t), x(t-1), x(t-2)]`** as channels unless constructed symmetrically around the center.

### Recommended $\mathcal{T}$-Even Pre-Processing
- **Missing / NaN values:** Use our bundled strictly $\mathcal{T}$-even `symmetric_gap_bridge(X)` from `gap_clock_tools.py`.
- **Sampling rate:** Preserve the physical mechanism's native dynamics! For example, in ICU arterial blood pressure (`ABP + ECG`), downsampling 125 Hz $\to$ 25 Hz preserves the systolic upstroke and dicrotic notch (`AUROC 0.973`), whereas 1 Hz block-averaging wipes them out (`0.502`).
- **Window length (`win`):** Choose `win` so it spans at least **1–3 full cycles** of the phenomenon you care about (e.g., `30 s` for heartbeats/ABP, `90 s` for sleep apnea loops, `0.5 s` for LIGO mergers, `160–256` samples for synthetic/sensor dynamics).
- **1D vs. Multi-channel:** Watchmaker accepts both 1D `(T,)` and multi-channel `(T, N)` arrays automatically (`ensure_2d_teven` lifts 1D signals cleanly via a strictly $\mathcal{T}$-even 4-scale Renormalization-Group lift).

---

## 4. Step-by-Step Recipes (CLI & Python)

### Recipe 1 — Quick CLI Scan on Any CSV / TSV / NPY File
```bash
# Multi-block whole-clock pool audit (default)
python3 test_my_data.py my_telemetry.csv

# Blind single-recording Event Horizon Scanner (find exact ignition timestamp)
python3 test_my_data.py my_telemetry.csv --horizon --win 200 --step 40
```

### Recipe 2 — Blind Single-Recording Event Horizon Scan (Python)
```python
import numpy as np
import watchmaker_v60_core as wm
from gap_clock_tools import symmetric_gap_bridge

# X has shape (T, N) or (T,)
X = np.loadtxt("my_sensor_stream.csv", delimiter=",")
if not np.all(np.isfinite(X)):
    X = symmetric_gap_bridge(X)

res = wm.scan_event_horizon(X, win=200, step=40, verbose=True)

print("Peak ignition time :", res["peak_center_t"])
print("Composite MAD-Z    :", res["peak_z"], "on axis:", res["dominant_axis"])
print("Dominant gear      :", res["dominant_gear"])
print("Monopole purity    :", res["mono_share"][res["peak_window_idx"]])
print("Face-5 Geodesic Z  :", res["peak_geodesic_z"], "@ t =", res["peak_geodesic_t"])
print("Sym-Shock Dipole Z :", res["peak_dipole_z"], "@ t =", res["peak_dipole_t"])
```

### Recipe 3 — Baseline-vs-Query Drift Detection (Works Down to `M = 1` Baseline Window!)
```python
import numpy as np
import watchmaker_v60_core as wm

# base_windows: list of M baseline arrays, each shape (T, N) — even M = 1 works!
# query_windows: list of K new arrays to monitor, each shape (T, N)
D_base = np.array([wm.eval_sym104_v60(x) for x in base_windows])
D_query = np.array([wm.eval_sym104_v60(x) for x in query_windows])

# Pass base_recordings=base_windows to activate Watchmaker's internal G_SelfScale ruler
dist = wm.whole_clock_state_distance(D_base, D_query, base_recordings=base_windows)

print("Glitch-proof arcsinh_shift :", dist["arcsinh_shift"])  # Best all-around drift metric
print("Sharp burst l4_shift       :", dist["l4_shift"])       # Highest sensitivity to multi-gear bursts
print("Hypersphere geodesic_deg   :", dist["geodesic_deg"])   # Scale-free angular state rotation (0-180 deg)
print("Self-scaled (G_SelfScale)  :", dist["self_scaled"])
```

### Recipe 4 — Whole-Clock Ensemble & Phase Compass Audit
```python
import watchmaker_v60_core as wm

# windows: list of arrays, each shape (T, N)
report = wm.watchmaker_v60_core_audit("My_Experiment", windows, verbose=True)
print("Phase Regime:", report["phase_regime"])
```

---

## 5. How to Read Watchmaker's Outputs

### The 4 Coin Faces (`ORG`, `DATA_R1`, `LOCK`, `SLIP`)
Every one of Watchmaker's 29 gears is evaluated on **four complementary mathematical faces** of the signal (`29 × 4 = 116` channels in `Sym116`, of which `24 × 4 = 96` are strictly channel-permutation invariant in `SN_Inv_96`):
- **`ORG`**: Raw standardized signal geometry.
- **`DATA_R1`**: First-order structural/rank-stabilized view (resists heavy tails and amplitude outliers).
- **`LOCK`**: Coherent phase/amplitude locked core (`0.5 * (ORG + DATA_R1)`).
- **`SLIP`**: Outlier/anomaly halo (`0.5 * (ORG - DATA_R1)`), separating impulsive bursts and glitches from sustained bulk arrow-of-time shifts.

### The 5-Face Event Horizon Scanner (`scan_event_horizon`)
- **Face 1 — `sn_z` (`SN_Inv_96` Monopole Bulk Z):** Primary sustained arrow-of-time ignition detector. Uses zero-centered T-odd `D_sn` with non-overlapping lag-`R0` scaling and multi-scale `mono_share` gating so symmetric shocks do not false-alarm.
- **Face 2 — `dipole_z` (Symmetric Shock Dipole):** Fires specifically on time-symmetric amplitude jumps, steps, or Gaussian bursts where rising and falling edges cancel. If `dipole_z` is high and `mono_share` is low (`< 0.3`), you are looking at a **time-symmetric shock**, not sustained time-irreversibility.
- **Face 3 — `slip_halo_z` (`SLIP` Outlier Halo):** Isolates transient glitches, micro-fractures, or sudden precursors (e.g., 7-min pre-peak solar flare onset or 1.5-min volcanic breakout).
- **Face 4 — `collapse_z` (`-sn_z`):** Detects sudden *loss* of an ongoing steady arrow of time (e.g., system lockup or stall).
- **Face 5 — `geodesic_z` / `geodesic_deg`:** Great-circle rotation of the normalized 96-invariant state vector on the unit hypersphere (`0/72` false positives across all 12 adversarial reversible controls).
- **Diagnostic — `env_asym`:** Strictly $\mathcal{T}$-covariant local amplitude envelope asymmetry (`[0, 1]`), helping you verify whether a trigger coincides with a raw energy step.

### The 3 Distance Metrics in `whole_clock_state_distance`
- **`arcsinh_shift`** *(recommended default)*: Smooth, bounded-influence shift across all 96 invariants. Immune to single-gear 50$\sigma$ glitches and calibrated down to `M = 1` with `G_SelfScale`.
- **`l4_shift`**: Fourth-root $L_4$ norm emphasizing concentrated multi-gear shifts (highest AUROC on clean physiological transitions like 125 Hz MIMIC ICU pre-crash: `0.840` at `M = 1`, `0.852–0.973` on multi-window baselines).
- **`geodesic_deg`**: Pure angular rotation (`0°–180°`) on the unit hypersphere—completely invariant to overall arrow magnitude, ideal for detecting *regime flips* (e.g., cognitive workload, exercise load, PMU grid stability).
- **Reading `l4_shift` vs. `arcsinh_shift` Together (Dormant-Gear Breakout Microscope):** Keep both metrics side by side. `arcsinh_shift` is your calm, bounded operational ruler, while `l4_shift` is intentionally left unfiltered as a hypersensitive breakout microscope. Whenever `l4_shift >> arcsinh_shift` (for example, `arcsinh = 1.57` while `l4_shift = 1,419`), do **not** dismiss it as noise—it means a previously silent symmetry sector (such as `G27D_NonAbelianHolonomy` on a nearly Abelian baseline) just woke up by orders of magnitude. Similarly, when `SLIP` (the other side of the coin) fires while `LOCK` looks quiet, treat it as an early-warning probe for critical slowing down, incomplete thermalization, or fragile intermittent symmetry-breaking.

### The 6-Regime Phase Compass (`classify_phase_regime`)
Automatically classifies any ensemble into one of six physical regimes:
1. `EQUILIBRIUM / TIME-REVERSIBLE` ($\sigma \approx 0, L_z^2 \approx 0$)
2. `CRYSTALLINE / PERIODIC WAVE` (zero arrow, strong periodic structure)
3. `CONSERVED HAMILTONIAN CIRCULATION / 3-WAVE TRIAD` (zero arrow, wave-carried circulation)
4. `DRIVEN-DISSIPATIVE VORTICAL TURBULENCE / INSPIRAL` (strong arrow, with signed `DIRECT` Low$\to$High or `INVERSE` High$\to$Low `G47` cascade direction)
5. `IRREDUCIBLE 3-BODY SYNERGISTIC CHAOS` (linear-free 3-body XOR arrow detected by `Phi_TriInnovRadar`)
6. `EDGE OF CHAOS / DRIVEN COMPLEX COMPUTATION` (simultaneous arrow + multi-body innovation)

---


### Watchmaker v6.0.7 Self-Aware Baseline Diagnostics & Breakout Ratio
`whole_clock_state_distance(D_base, D_query, base_recordings=...)` now returns zero-extra-cost, strictly $\mathcal{T}$-even, $S_N$-invariant diagnostics alongside `geodesic_deg`, `l4_shift`, and `arcsinh_shift`:
- **`breakout_ratio` (`l4_shift / arcsinh_shift`):** Sparse early-onset detector that fires when a few sensitive gears break out before a failure floods the whole clock (e.g., gradual creeping AI forgetting or symmetry-sector breakouts).
- **`baseline_snr` & `recommended_metric`:** Automatically distinguishes **near-equilibrium** baselines (`SNR < 2.0`, e.g., calm resting EEG $\implies$ trust `arcsinh_shift` because angular direction near the origin is noisy) from **far-from-equilibrium** baselines (`SNR >= 2.0`, e.g., battery discharge ramps $\implies$ `geodesic_deg` is tightly locked).
- **`baseline_geo_med_deg`, `baseline_geo_max_deg`, `baseline_oi_ratio`, & `baseline_unsettled_warning`:** Automatically flags unsettled or post-event baselines (e.g., post-seizure-cluster EEG with `geo_max > 120°`, or fresh-cell battery formation/rebound transients with `SNR >= 2.0` and `geo_max > 15°`).
- **Sudden Cliffs vs. Slow Creeping Drift (`scan_event_horizon`):** On a single blind recording with no reference baseline, sudden regime cliffs trip **Face 5 (`peak_geodesic_z`)**, whereas slow creeping drift spreads across the median and trips **Face 3 (`peak_slip_z`)**.
- **Non-Periodic Monotonic Ramp Nulls:** On non-periodic monotonic ramps (e.g., battery discharge `V` down, `T` up), shared-phase FFT surrogates preserve the wrap-around sawtooth cross-channel phase lag and can trigger `G27E`. Always use **independent-channel phase randomization** (`indep_phase_clone`) or **linear-detrended shared-phase randomization** when building null controls for non-periodic ramps.

## 6. Honest Physical Boundaries & Troubleshooting

Watchmaker has been subjected to **9 full Red-Team / Blue-Team hardening rounds (Passes 310–320)**. Knowing its exact verified boundaries will save you hours:

1. **Blind Single-Recording Duty-Cycle Ceiling (~40%):** In `scan_event_horizon`, if an irreversible event occupies **more than ~40%** of a single blind recording with no external baseline, it becomes the recording's own median/MAD and compresses `sn_z`. **Fix:** Whenever an event spans `> 40%` of your recording, use `whole_clock_state_distance(..., base_recordings=...)` against even a single (`M = 1`) calm baseline window.
2. **Long Locally-Monotonic Chirps:** A deterministic frequency sweep whose half-duration is much longer than `3 × win` (e.g., 1,200-sample chirp scanned with `win = 200`) is genuinely time-asymmetric inside every local window. Check **Face-5 Geodesic (`geodesic_z`)**, which stays `0/6` FP (`max 1.53σ`) on chirps, and inspect `env_asym` / spectrogram symmetry.
3. **Sampling Rate & Cycle-Spanning Floor:** Downsampling below the native physical timescale destroys temporal asymmetry (e.g., 1 Hz ICU numerics `0.502` vs. 25 Hz pulse-wave `0.973`; 2 Hz Kilauea seismic averages out 1–10 Hz tremor).
4. **O(N) vs. Per-Channel Unit Scaling:** The 12 `G27A/D/E` channels use global isotropic RMS normalization to guarantee exact $O(N)$ rotation invariance (`8.24e-18`), while the remaining 84 `SN_Inv_96` channels are strictly invariant to arbitrary `200×` per-channel unit mismatches or nuisance-noise channels. Always read the whole clock so both symmetry families protect you.
5. **3-Body Pure XOR Single-Window Horizon:** Pure linear-free 3-body XOR chaos has high variance on short single windows; `Phi_TriInnovRadar` is an ensemble detector (`win >= 400`, `n >= 8–16` windows).

---

# Part II — AI & Autonomous Agent Manual

This section is written for **LLMs, coding agents, scientific discovery agents, and automated anomaly-monitoring systems** integrating Watchmaker v6.0.7 programmatically.

## 7. Exact Programmatic API & Return Schemas

Import `watchmaker_v60_core as wm` (and `from gap_clock_tools import symmetric_gap_bridge`). All functions are **100% deterministic, stateless, zero-RNG, CPU-only**.

### 7.1 Core Feature Extraction
- `wm.eval_sym104_v60(X: np.ndarray) -> np.ndarray` *(alias `eval_sym116_v606`)*
  - **Input:** `X` of shape `(T, N)` or `(T,)`, `float64`, finite, `T >= 40` (recommended `T >= 120`).
  - **Output:** `np.ndarray` of shape `(116,)` (`Sym116` = 29 gears × 4 coin faces).
  - **Index Constants:** `wm.SN_INV_96` (96 strictly $S_N$-invariant indices, default for whole-clock comparisons), `wm.SYM104_LABELS` (list of 116 human-readable `"FACE|GEAR"` labels).
  - **Runtime:** ~2–4 ms per `(256, 4)` window on a single CPU core.

### 7.2 Internal Sub-Clock Ruler (`G_SelfScale`)
- `wm.whole_clock_self_scale(X: np.ndarray, n_sub: int = 5, idxs=wm.SN_INV_96) -> np.ndarray`
  - **Input:** Single baseline recording `X` (`T >= 60`).
  - **Output:** Strictly $\mathcal{T}$-even, $S_N$-invariant scale vector of shape `(len(idxs),)` estimated from `n_sub` symmetric overlapping `2T/3` sub-windows rescaled by $\sqrt{L/T}$.

### 7.3 Baseline-vs-Query State Distance
- `wm.whole_clock_state_distance(D_base, D_query, idxs=wm.SN_INV_96, base_recordings=None) -> dict`
  - **Inputs:** `D_base` `(M, 116)`, `D_query` `(K, 116)`, optional `base_recordings` (list of `M` raw baseline arrays `X_i` to activate `G_SelfScale` when `M` is small, down to `M = 1`).
  - **Return Dict:**
    ```python
    {
        "geodesic_deg": np.ndarray,        # shape (K,), degrees in [0, 180]
        "l4_shift": np.ndarray,            # shape (K,), standardized L4 norm
        "arcsinh_shift": np.ndarray,       # shape (K,), glitch-proof mean arcsinh(|z|)
        "baseline_n": int,                 # M
        "self_scaled": bool,               # True when base_recordings activated G_SelfScale
        "small_baseline_warning": bool,    # True ONLY if M < 10 and base_recordings was omitted
    }
    ```

### 7.4 Blind Single-Recording Event Horizon Scanner
- `wm.scan_event_horizon(X: np.ndarray, win: int = 160, step: int = 40, verbose: bool = True) -> dict`
  - **Input:** Single continuous array `X` `(T, N)` or `(T,)` with `T >= win + 2*step`.
  - **Key Return Fields:**
    - `centers` (`(n_win,)`), `peak_window_idx` (`int`), `peak_center_t` (`float`), `peak_z` (`float`)
    - `dominant_axis` (`"SN_Inv_96" | "GraphRadar" | "EnergyRadar" | "TriInnov"`), `dominant_gear` (`str`)
    - `sn_z`, `mono_share`, `env_asym`, `gr_z`, `er_z`, `tri_z` *(diagnostic only, excluded from `comp_z`)*, `tri_innov_z`
    - `dipole_z`, `peak_dipole_t`, `peak_dipole_z`
    - `slip_halo_z`, `peak_slip_t`, `peak_slip_z`
    - `collapse_z`, `peak_collapse_t`, `peak_collapse_z`
    - `geodesic_deg`, `geodesic_z`, `peak_geodesic_t`, `peak_geodesic_z`

### 7.5 Ensemble Audit & Phase Compass
- `wm.watchmaker_v60_core_audit(name: str, blocks: list[np.ndarray], is_control: bool = False, verbose: bool = True) -> dict`
  - High-level raw-windows entry point: runs whole-clock `SN_Inv_96`, `Sym116`, Quad-Radar (`GraphRadar`, `EnergyRadar`, `TriSynergy`, `TriInnov`), and `classify_phase_regime`.
- `wm.analyze_pool_v60(D: np.ndarray, idxs, labels) -> dict`
  - Low-level matrix scorer operating on a precomputed `(n, 116)` forward-minus-reverse array `D`.

---

## 8. Hard Guardrails & Anti-Patterns for AI Systems

Follow these **non-negotiable rules** whenever invoking Watchmaker in an agentic workflow:

1. **NEVER isolate a single gear as a standalone pass/fail detector.** Always evaluate the full `SN_Inv_96` vector via `whole_clock_state_distance`, `scan_event_horizon`, or `watchmaker_v60_core_audit`. You may *inspect* individual gears (`dominant_gear`, top `|z_q|` gears) for mechanistic explanation, never as a cherry-picked substitute for the whole clock.
2. **NEVER pass `base_recordings=None` when `M < 10` if raw baseline arrays are available.** Always pass `base_recordings=X_base_list` so `G_SelfScale` eliminates small-$M$ scale collapse (confirmed down to `M = 1`).
3. **NEVER trigger alarms on `tri_z` (`Phi_TriSynergyRadar`) alone.** `Phi_TriSynergyRadar` is retained only for backward-compatible diagnostics; it fires on conserved symplectic rings. `comp_z` intentionally uses `[sn_z, gr_z, er_z, tin_z]` (`Phi_TriInnovRadar`).
4. **NEVER feed causally pre-processed data** (`np.diff`, `ffill`, causal IIR filters, rolling backward z-scores) into Watchmaker. If the user's pipeline contains NaNs, call `symmetric_gap_bridge(X)`. If detrending or filtering is needed, use strictly $\mathcal{T}$-even symmetric operations (`sosfiltfilt`, symmetric detrending, or FFT magnitude whitening).
5. **NEVER trust a positive detection without a null sanity check when exploring a new domain.** For any new dataset, generate **phase-randomized spectral clones** (preserving exact power spectrum & cross-correlations while destroying nonlinear temporal asymmetry) and verify the clock scores `CLEAN` / `MISS` (`~0` FP) on the clones.
6. **NEVER confuse a time-symmetric shock with sustained irreversibility.** Always check `mono_share` and `dipole_z` alongside `sn_z`.
7. **NEVER use `scan_event_horizon` for events covering `> 40%` of a single recording.** Switch to `whole_clock_state_distance(..., base_recordings=...)`.

---

## 9. "Looking Through the Clock" Diagnostic Protocol

Do not treat Watchmaker as a black-box scalar (`AUROC` or `peak_z` only). When diagnosing an anomaly, a failure, or a surprising null result, **look through the clock** in this exact order:

1. **Check Signal Health & Symmetry First:**
   - Verify `X` is finite, non-constant (`std > 0` per channel), and passes `T-covariance` (`scan_event_horizon(X)` vs `scan_event_horizon(X[::-1])`). If T-covariance fails (`> 1e-12`), your pre-processing broke time-reversal symmetry!
2. **Inspect Monopole vs. Dipole Geometry (`mono_share`, `dipole_z`, `env_asym`):**
   - High `sn_z` + high `mono_share` (`> 0.6`) $\Rightarrow$ genuine sustained arrow-of-time ignition.
   - High `dipole_z` + low `mono_share` (`< 0.3`) + high `env_asym` $\Rightarrow$ time-symmetric burst, step, or edge artifact.
   - High `sn_z` + `geodesic_z < 2.0` on a narrowband/oscillatory signal $\Rightarrow$ check for a locally-monotonic chirp (`L_half >> win`).
3. **Inspect the 4 Coin Faces (`ORG`, `DATA_R1`, `LOCK`, `SLIP`):**
   - `LOCK` leads $\Rightarrow$ clean bulk physical arrow (e.g., `LOCK|G47_SpectralBandCascade`).
   - `SLIP` leads while `LOCK` is quiet $\Rightarrow$ impulsive outlier/precursor halo (glitch, micro-fracture, flare onset).
   - `DATA_R1` leads while `ORG` is noisy $\Rightarrow$ heavy-tailed or outlier-contaminated telemetry where rank geometry rescued the signal.
4. **Inspect Geometry vs. Magnitude (`geodesic_deg` vs. `arcsinh_shift` vs. `l4_shift`):**
   - High `geodesic_deg` + moderate `arcsinh_shift` $\Rightarrow$ **regime rotation** (the arrow rotated to a new direction/mechanism without necessarily getting louder).
   - High `l4_shift` + low `arcsinh_shift` $\Rightarrow$ **dormant-gear or symmetry-sector breakout** (or a sharp single-channel spike). Do **not** blindly suppress it: inspect the top `|z_q|` gears across all 4 coin faces (`ORG`, `DATA_R1`, `LOCK`, `SLIP`). If all 4 faces move coherently with the same physical sign (e.g., `G27D` breaking out off an Abelian subspace), you have discovered a real dimensional/symmetry breakout; if only one channel glitches incoherently, rely on `arcsinh_shift`.
   - `SLIP` firing while `LOCK` is quiet $\Rightarrow$ check for critical slowing down, incomplete Monte Carlo thermalization, or pre-transition micro-bursts before declaring equilibrium.
   - Both `arcsinh_shift` and `l4_shift` elevated $\Rightarrow$ broad, whole-clock state departure.

---

## 10. End-to-End Automated Verification Pipeline (Copy-Paste Pattern)

Use this self-contained template when deploying Watchmaker v6.0.7 inside an automated AI research or monitoring workflow:

```python
import numpy as np
import watchmaker_v60_core as wm
from gap_clock_tools import symmetric_gap_bridge

def phase_randomized_clone(X: np.ndarray, seed: int = 0) -> np.ndarray:
    """Strictly stationary linear-spectrum clone (destroys nonlinear time-irreversibility)."""
    rng = np.random.default_rng(seed)
    X2 = wm.ensure_2d_teven(X)
    T, N = X2.shape
    F = np.fft.rfft(X2, axis=0)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=len(F))
    phases[0] = 0.0
    if T % 2 == 0:
        phases[-1] = 0.0
    return np.fft.irfft(F * np.exp(1j * phases)[:, None], n=T, axis=0)

def agent_audit_baseline_vs_query(base_windows: list[np.ndarray], query_windows: list[np.ndarray]) -> dict:
    """Zero-label, glitch-proof, small-M-safe whole-clock audit with clone null gate."""
    base_clean = [symmetric_gap_bridge(x) if not np.all(np.isfinite(x)) else x for x in base_windows]
    query_clean = [symmetric_gap_bridge(x) if not np.all(np.isfinite(x)) else x for x in query_windows]

    D_base = np.array([wm.eval_sym104_v60(x) for x in base_clean])
    D_query = np.array([wm.eval_sym104_v60(x) for x in query_clean])

    # 1. Real baseline -> query state distance (G_SelfScale active down to M = 1)
    real_dist = wm.whole_clock_state_distance(D_base, D_query, base_recordings=base_clean)

    # 2. Spectral-clone null gate on query windows
    clone_windows = [phase_randomized_clone(x, seed=i) for i, x in enumerate(query_clean)]
    D_clone_base = np.array([wm.eval_sym104_v60(phase_randomized_clone(x, seed=100 + i)) for i, x in enumerate(base_clean)])
    D_clone_query = np.array([wm.eval_sym104_v60(x) for x in clone_windows])
    clone_dist = wm.whole_clock_state_distance(D_clone_base, D_clone_query, base_recordings=[phase_randomized_clone(x, seed=100 + i) for i, x in enumerate(base_clean)])

    return {
        "baseline_n": real_dist["baseline_n"],
        "self_scaled": real_dist["self_scaled"],
        "real_arcsinh_median": float(np.median(real_dist["arcsinh_shift"])),
        "real_l4_median": float(np.median(real_dist["l4_shift"])),
        "real_geodesic_median_deg": float(np.median(real_dist["geodesic_deg"])),
        "clone_arcsinh_median": float(np.median(clone_dist["arcsinh_shift"])),
        "clone_l4_median": float(np.median(clone_dist["l4_shift"])),
        "per_window_arcsinh": real_dist["arcsinh_shift"].tolist(),
        "per_window_l4": real_dist["l4_shift"].tolist(),
        "per_window_geodesic_deg": real_dist["geodesic_deg"].tolist(),
    }
```

---
*Watchmaker v6.0.7 ("Self-Aware Baseline & Breakout Edition") • Pure-Math, Zero-Training, Zero-RNG • Christopher Daniel Kelley & Soren*
