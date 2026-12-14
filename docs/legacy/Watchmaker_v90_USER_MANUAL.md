# Watchmaker v9.0 (*God's Clock Edition*) — Complete Human & AI User Manual

**Core Engine:** `watchmaker_v90_core.py` (100% standalone, pure `numpy` + `scipy`, 86 public functions, 0 weights, 0 training, 0 RNG)  
**Creators & Credits:** **Christopher Daniel Kelley** (Creator, Horologist & Architect), **Soren**, and **Kestrel**  
**Repository:** `https://github.com/hugstr33s-art/watchmaker-time-irreversibility`  
**Zenodo Concept DOI:** `10.5281/zenodo.25155760`

> **MANDATORY ARCHITECTURAL RULE (READ FIRST):**  
> Watchmaker is engineered and certified strictly as **one complete, integrated whole clock**—8 Faces, 11 Pure-Math Pillars, an Integrated Timeline Compass, and the Unified Core Compass. **Never extract or judge a single gear in isolation.** Different physical, physiological, and AI regimes activate different coupled dials (e.g., spatial flow fracture while temporal averages stay flat, or breathing dilation while bulk shift stays modest). Always run and interpret the **whole clock together**.

---

## Table of Contents

- **[Part I — Human User's Manual (Plain-English Guide & Field Tips)](#part-i--human-users-manual)**
  1. [What Watchmaker v9.0 Is (Without the Jargon)](#1-what-watchmaker-v90-is-without-the-jargon)
  2. [Installation & 27-Second Self-Certification](#2-installation--27-second-self-certification)
  3. [Which Mode Should I Use? (Decision Matrix)](#3-which-mode-should-i-use-decision-matrix)
  4. [Preparing Your Data — The Golden Rule of $\mathcal{T}$-Even Pre-Processing](#4-preparing-your-data--the-golden-rule-of-mathcalt-even-pre-processing)
  5. [The 8 Faces & 11 Pure-Math Pillars (Plain-English Map)](#5-the-8-faces--11-pure-math-pillars-plain-english-map)
  6. [How to Read the Clock Like Glasses (Combinations That Matter)](#6-how-to-read-the-clock-like-glasses-combinations-that-matter)
  7. [Battle-Tested Field Tips We Learned the Hard Way](#7-battle-tested-field-tips-we-learned-the-hard-way)
  8. [Step-by-Step Recipes (CLI & Python)](#8-step-by-step-recipes-cli--python)
  9. [Honest Boundaries & Troubleshooting FAQ](#9-honest-boundaries--troubleshooting-faq)
- **[Part II — AI & Autonomous Agent Manual](#part-ii--ai--autonomous-agent-manual)**
  10. [Exact Programmatic API & Return Schemas (`watchmaker_v90_core.py`)](#10-exact-programmatic-api--return-schemas)
  11. [Face 8 Algebraic Reference Manifold ($O(1)$ Streaming & Privacy Pattern)](#11-face-8-algebraic-reference-manifold-o1-streaming--privacy-pattern)
  12. [Hard Guardrails & Anti-Patterns for AI Systems](#12-hard-guardrails--anti-patterns-for-ai-systems)
  13. ["Looking Through the Clock" Diagnostic Protocol](#13-looking-through-the-clock-diagnostic-protocol)
  14. [Copy-Paste End-to-End Verification Pipeline](#14-copy-paste-end-to-end-verification-pipeline)

---

# Part I — Human User's Manual

## 1. What Watchmaker v9.0 Is (Without the Jargon)

Most monitoring tools ask: *"Did this number cross a redline?"* or *"Does this look like a failure my neural network saw during training?"* Both fail when a system breaks in a new way, or when a failure builds silently while simple averages still look normal.

Watchmaker asks a deeper physics question: **"How is time flowing through this system right now, and has that flow changed?"**

- When a physical system is calm and at equilibrium, playing a recording forward or backward looks statistically identical.
- When energy is cascading, a seizure or arrhythmia is organizing, a battery is entering its degradation knee, or an AI model is silently drifting into a shortcut, **the arrow of time tilts, rotates, stiffens, or reverses**—and Watchmaker reads those shifts directly from the raw waveform with **zero training data, zero learned weights, zero GPU, and zero random numbers**.

---

## 2. Installation & 27-Second Self-Certification

```bash
git clone https://github.com/hugstr33s-art/watchmaker-time-irreversibility.git
cd watchmaker-time-irreversibility
pip install -r requirements.txt

# Certify all 8 Faces, 11 Pillars, & Timeline Compass to IEEE 754 double precision (~27s on CPU)
python3 watchmaker_v90_core.py
```

A healthy installation ends with:
`WATCHMAKER v9.0 — GOD'S CLOCK EDITION (8 FACES + 11 PILLARS + TIMELINE COMPASS) SELF-TEST PASSED`
with `Sym116 T-ODD <= 1.82e-14`, `SN_Inv_96 S_N-INV <= 2.03e-15`, `O(N) G27 <= 8.24e-18`, and `0.00e+00` on Pillars 8–11 and the Timeline Compass.

---

## 3. Which Mode Should I Use? (Decision Matrix)

| Your Situation | Best Function / CLI Command | Minimum Data Needed |
| :--- | :--- | :--- |
| **A. One continuous recording — "When did something break or ignite?"** | `scan_event_horizon(X, win, step)` or `python3 test_my_data.py data.csv --horizon` | Single array `(T, N)` or `(T,)` with `T >= win + 2*step` (event occupies `< 40%` of recording). |
| **B. Healthy baseline vs. live stream — "Is my system drifting right now?"** | `prepare_baseline_v86(base_wins)` + `whole_clock_state_distance(..., prepared_baseline=pb)` + `whole_clock_regime_summary_v90(sd)` | Works down to **`M = 1`** baseline window (`M = 3–5` recommended); `T >= 120` unlocks Face 7 & Timeline Compass. |
| **C. Cohort / A-vs-B audit — "Is this process truly time-irreversible?"** | `watchmaker_v60_core_audit(name, blocks)` or `python3 test_my_data.py data.csv --block 180` | `>= 6` windows (ideally `12–20+`) of shape `(T, N)`, paired with phase-randomized spectral clones. |
| **D. Domain-ready streaming monitors** | `watchmaker_ai_monitor.py` (AI telemetry), `research/nightwatch_pediatric/watchmaker_nightwatch_v03.py` (EEG research), `research/heartwatch_cardiac/watchmaker_heartwatch_v01.py` (ECG research) | `M = 3–5` calm/healthy baseline windows (e.g., 50 seconds for EEG/ECG). |

---

## 4. Preparing Your Data — The Golden Rule of $\mathcal{T}$-Even Pre-Processing

Because Watchmaker measures the exact difference between forward time $X(t)$ and reversed time $X(-t)$, **any pre-processing step that is asymmetric in time will inject a fake arrow of time before the clock even sees your data.**

### Strictly Forbidden (Injects Fake Time-Irreversibility)
- **Never** apply causal IIR/EMA/Kalman filters (`scipy.signal.lfilter`, exponential moving averages, one-sided smoothing).
- **Never** use forward-only differences (`np.diff(X, axis=0)` without symmetric centering) or causal rolling z-scores.
- **Never** forward-fill (`ffill`) or backward-fill (`bfill`) missing `NaN` values.

### Safe & Certified ($\mathcal{T}$-Even)
- **Downsampling:** Always use `wm.rg_coarse_grain_teven(X, factor)` (exact symmetric block-averaging; `T-EVEN` error = `0.00e+00`).
- **Missing Values / `NaN`s:** Always use `gap_clock_tools.symmetric_gap_bridge(X)` (exact linear interpolation between symmetric neighbors).
- **Bandpass / Notch Filtering (only if strictly needed):** Use zero-phase `scipy.signal.filtfilt` (forward + backward pass) and trim edge transients symmetrically.
- **Channel Scaling & Order:** You do **not** need to normalize or sort channels—Watchmaker's `SN_Inv_96` and Face 6–8 probes are strictly permutation-invariant ($S_N$-INV) and scale-invariant.

---

## 5. The 8 Faces & 11 Pure-Math Pillars (Plain-English Map)

| Face / Pillar | Core Function(s) | What It Sees in Plain English |
| :--- | :--- | :--- |
| **1. Temporal Escapement (`Sym116` / `SN_Inv_96`) + `RG2/RG4`** | `eval_sym116_v605`, `rg_coarse_grain_teven`, `whole_clock_state_distance` | 29 temporal gears across 3 coin faces (`ORG`, `R1`, `LOCK`) + `SLIP`. `face6_coh_arcsinh` fires only when all 3 faces agree in sign—immune to `50σ` spikes. `face6_coh_concentration = F6_L4 / F6_ArcS` distinguishes sharp single-gear spikes from broad shifts. |
| **2. Breathing Thermometer** | `face6_breath_bulk` | Measures how "stiff" vs. "sluggish" the medium is (damping, viscosity, memory, hypersynchronization, or critical slowing down). |
| **3. Dyadic Spatial Prism + Flow Alignment (`FA`)** | `probe_dyadic_spatial_prism_v81`, `probe_dyadic_flow_alignment_v81` | Tracks which channels lead which across fast/mid/slow dyadic octaves `(1,2)`, `(4,8)`, `(16,32)`. `FA` drops from `+1` toward `0` or `-1` when causal flow fractures or reverses. |
| **4. Dyadic Energy Prism + `EFA`** | `probe_dyadic_energy_prism_v81`, `probe_dyadic_energy_flow_alignment_v81` | Reflection-padded log-energy contagion—catches volatility spillover reversals even when raw signals have random signs. |
| **5. 3-Body Synergistic + `3B-FA`** | `probe_3body_multiscale_v81`, `probe_3body_flow_alignment_v81` | Catches irreducible 3-channel nonlinear wiring (like `XOR` or 3-species cyclic dynamics) where every pair of channels looks completely independent. |
| **6. Cross-Scale Cascade** | `probe_cross_scale_cascade_v81` | `+` = Top-Down direct cascade (3D turbulence, flame fronts); `-` = Bottom-Up inverse cascade (2D superfluids, coarsening, chimera states). |
| **7. Directed PAC + `PAC-FA`** | `probe_pac_v85`, `probe_pac_flow_alignment_v85` | Slow-phase to fast-amplitude coupling (e.g., theta-gamma coupling in brain EEG or respiratory-cardiac modulation). `pac_innov` silences conserved linear waves. |
| **8. Isotropic KPZ (`G_IsoKPZ`)** | `probe_isotropic_kpz_v88` | Spatially isotropic surface growth / roughness-to-velocity flux (`+` upward / `-` downward; `50σ` glitch-immune). |
| **Face 7: Recurrence Lyapunov** | `probe_recurrence_lyapunov_v90` | State-space forward-vs-backward recurrence contraction/expansion—catches aperiodic chaos and attractor destabilization. |
| **9. Resonant 3-Wave Bispectrum** | `probe_resonant_bispectrum_v90` | Linear-bridge-detrended 3-wave frequency triad coupling ($f_1 + f_2 = f_3$); silences conserved rings and `50σ` spikes. |
| **10. Intra-Window Speedometer** | `probe_intra_window_accel_v90` | No-baseline, glitch-proof MAD log-scale acceleration (`accel_mad`) inside a single live window. |
| **Timeline Compass (`TL`)** | `probe_timeline_compass_v90` | Signed geometric-mean consensus of Face 7 (`rec_lyap`) and Pillar 10 (`accel_mad`): `+` entering tipping/emergence, `-` post-event recovery/ringdown. |
| **11. Spectral Chirp (`Chrp11`)** | `probe_spectral_chirp_v90` | Power-weighted log-frequency centroid shift (`+` spin-up / `-` critical slowing-down reddening); immune to volume-knob amplitude gain drift. |
| **Face 8: Algebraic Reference Manifold** | `prepare_baseline_v86`, `encode_clock_state_v90`, `merge_clock_states_v90`, `compare_clock_state_v90` | Compresses any baseline set into an exact $O(1)$ abelian monoid (`0.00e+00` exactness vs. raw), giving `3.9×–6.7×` faster streaming independent of baseline size $M$. |

---

## 6. How to Read the Clock Like Glasses (Combinations That Matter)

Always start with `wm.whole_clock_regime_summary_v90(sd)`, then read how the dials move **together**:

### A. Timeline & False-Alarm Disambiguation: `(FA, TL, Chrp11)`
- **Far Early Warning:** `FA` (Flow Alignment) drops first while `TL ≈ 0` — the coupling geometry between sensors is loosening before amplitude moves.
- **Imminent Tipping / Wave Emergence (`APPROACHING_TIPPING/WAVE_EMERGENCE`):** `TL > +0.05` **AND** `Chrp11 < -0.12` — the attractor is destabilizing, amplitude is growing, and the spectrum is reddening (classic critical slowing down, pre-seizure, or merger emergence).
- **Spin-Up / Resonance (`CHIRP_UP_SPINUP`):** `Chrp11 > +0.12` — frequency is accelerating upward.
- **Post-Event Recovery / Ringdown (`POST_EVENT_RECOVERY/RINGDOWN`):** `TL < -0.05` **AND** `Chrp11 > +0.12` — the system is decaying and re-contracting back into baseline (post-ictal recovery, ringdown, post-outage recovery).
- **Sensor Volume-Knob / Gain Drift (`BROADBAND_GAIN_DRIFT`):** `TL > +0.05` with `|Chrp11| < 0.08` and `sp_ms < 0.15` — someone turned the gain knob up, but the frequency structure and coupling didn't change!

### B. Medium & Rigidity Split: `(Brth, F6_L4, sp_ms)`
- **`HYPERSYNC/RIGID_LOCK`:** `Brth < 0.88` **with** surging `F6_L4 > 2.5` and `sp_ms > 0.25` (pre-seizure rigid locking, coherent scroll vortices).
- **`OVER_DAMPED/VISCOUS`:** `Brth < 0.88` with quiet `F6_L4` (high damping, post-ictal suppression, over-damped eddy viscosity).
- **`SLOWING_DOWN/DILATED`:** `Brth > 1.28` (critical slowing down—e.g., 4D `SU(3)` deconfinement at $\beta_c = 5.70$ hits `Brth = 1.74`—or viscoelastic memory).

### C. Sudden Cliff vs. Creeping Drift vs. Single-Gear Topological Spike
- **Sudden regime cliff:** Trips `geodesic_deg` and `face6_coh_l4` sharply.
- **Slow creeping drift:** Spreads across bulk medians—trips `breakout_ratio = l4_shift / arcsinh_shift` and `SLIP_Z` long before bulk thresholds fire.
- **Topological single-gear spike (`F6_L4 / F6_ArcS > 12.0`):** Pinpoints exact geometry (`G27D_NonAbelianHolonomy` on 3D vortices/magnetic storms; `G27A_CartanTorsion` on phase defects/shear).

---

## 7. Battle-Tested Field Tips We Learned the Hard Way

These are the exact practical lessons from 335+ passes across EEG, ECG, ICU, batteries, transformers, LIGO, volcanoes, turbulence, and lattice gauge theory:

1. **Do NOT over-downsample waveforms (The 1 Hz vs. 25 Hz ICU Lesson):** On PhysioNet `MIMICDB` ICU hypotension, 1 Hz rounded numerics scored `0.502` (blind!) because averaging erased the arterial systolic upstroke and dicrotic notch. Restoring 25 Hz raw `ABP + ECG` lifted the **exact same patients** to `0.973` AUROC (`0.893` unseen LOSO). Keep enough bandwidth to preserve waveform shape!
2. **Your window MUST span the physical cycle (The 30s vs. 90s Apnea Lesson):** On sleep apnea (`SLPDB`), 30-second windows dropped to `0.590` because an apnea-arousal loop takes `45–90` seconds; expanding the window to `90s` lifted AUROC to `0.762`.
3. **Pair native `RG1` with `RG2 = rg_coarse_grain_teven(X, 2)`:** Running the clock at both native rate (`RG1`) and 2× coarse-grained (`RG2`) is our single strongest multi-scale upgrade for physiology—on 14 CHB-MIT pediatric epilepsy patients, `RG2 face6_coh_arcsinh` rose pre-ictally on **6/6 blind unseen children** (`13/14` overall), and on MIT-BIH cardiac arrhythmia it beat spectral clones by `+0.118` across `8/8` patients.
4. **Trust `baseline_unsettled_warning` and `recommended_metric`:**
   - Near-equilibrium baselines (`baseline_snr < 2.0`, like calm scalp EEG) naturally wobble in hypersphere angle, so `recommended_metric` selects `arcsinh_shift` / `face6_coh_arcsinh`.
   - Far-from-equilibrium baselines (`baseline_snr >= 2.0`, like battery discharge ramps) have a crisp arrow direction, so `recommended_metric` locks onto `geodesic_deg`.
   - If `baseline_unsettled_warning == True`, your baseline itself is still shifting (e.g., post-seizure EEG or fresh battery formation cycles `1–15`). Recalibrate on a settled stretch!
5. **Cut continuous false alarms by >50% with a Causal Rolling Quiet-Baseline + 2-Face Quorum:** In Night-Watch v0.2/v0.3 and Heart-Watch v0.1, instead of freezing a static baseline forever (which drifts during sleep stages), keep a rolling buffer (`roll_win = 8`) that **only appends confirmed quiet, non-quorum windows**, require **$\ge 2$ orthogonal faces** to cross `z >= 0.50` simultaneously, and require **persistence $\ge 2$ consecutive windows**. This cut continuous CHB-MIT EEG false alarms from `1.66/hr` down to `0.73/hr` while keeping `13.4 min` median lead time.
6. **Know the universal physiological split:**
   - *Fast electrical/rhythm instability* (Epilepsy, Cardiac Arrhythmia): `rg2_coh_arcsinh` **rises** + Flow Alignment (`flow_align` / `fa_oct0` / `fa_oct1`) **drops**.
   - *Slower cardiorespiratory coupling instability* (Sleep Apnea, NICU Preterm): `pac_innov` **drops** + `rg2_coh_arcsinh` **rises**.
7. **Always validate against same-window spectral clones (and detrended clones when $X[0] \neq X[-1]$):** A real dynamical arrow separates clearly above phase-randomized clones; if clones score just as high as real data, you are looking at a linear spectrum or boundary-ramp artifact.

---

## 8. Step-by-Step Recipes (CLI & Python)

### Recipe 1: Find When Something Broke in a Single CSV/NPY File
```bash
python3 test_my_data.py my_recording.csv --horizon --win 200 --step 40 --skip-header 1
```

### Recipe 2: Fast $O(1)$ Live Streaming Monitor (Face 8 Algebraic Reference Manifold)
```python
import numpy as np
import watchmaker_v90_core as wm

# Calibrate once on M = 3..5 settled baseline windows (each shape T x N, T >= 120)
pb = wm.prepare_baseline_v86(base_windows, idxs=wm.SN_INV_96)

for live_win in stream_of_windows:
    Dq = wm.eval_sym116_v605(live_win)[None, :]
    sd = wm.whole_clock_state_distance(
        pb["D_base"], Dq, idxs=wm.SN_INV_96, prepared_baseline=pb, query_recordings=[live_win]
    )
    print(
        f"arcsinh={sd['arcsinh_shift'][0]:.2f} | geo={sd['geodesic_deg'][0]:.1f} deg | "
        f"F6_coh={sd['face6_coh_arcsinh'][0]:.2f} | Brth={sd['face6_breath_bulk'][0]:.2f} | "
        f"Compass={wm.whole_clock_regime_summary_v90(sd)}"
    )
```

### Recipe 3: Same-Window Phase-Randomized Spectral Clone Null Check
```python
import numpy as np
import watchmaker_v90_core as wm

def phase_clone(X: np.ndarray, seed: int = 0) -> np.ndarray:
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

clones = [phase_clone(w, seed=i) for i, w in enumerate(real_windows)]
wm.watchmaker_v60_core_audit("MyData_Real", real_windows)
wm.watchmaker_v60_core_audit("MyData_SpectralClones", clones, is_control=True)
```

---

## 9. Honest Boundaries & Troubleshooting FAQ

- **Why did `face7_timeline` return `None`?** Windows shorter than `T = 100` samples do not have enough recurrence pairs after the Theiler window (`theiler=12`) to estimate Lyapunov contraction reliably, so v9.0 cleanly returns `None` instead of noisy numbers. Use `T >= 120` when you want `face7_timeline` and `face7_rec_lyap` (`face7_chirp` still works down to `T = 80`).
- **Why did `face6_flow_align`, `face6_spatial_coh`, or `face6_iso_kpz` return `None`?** Those probes measure cross-channel spatial flow and require `N >= 2` channels. On 1D inputs (`N = 1`), Watchmaker intentionally returns `None` rather than fabricating fake spatial flow from delay embeddings, while Temporal Escapement, `RG2/RG4`, Face 7, Bispectrum, Timeline Compass, and Spectral Chirp all operate natively.
- **Why did `baseline_unsettled_warning` fire?** Your baseline windows have either `> 15°` internal drift (for high-SNR systems) or `> 120°` angular flip (for near-equilibrium systems). That usually means your baseline includes a startup transient or post-event recovery—pick a quieter baseline stretch.
- **Are Night-Watch / Heart-Watch approved medical devices?** **No.** They are open-source scientific research prototypes for academic evaluation and algorithm benchmarking only, never substitutes for clinical monitoring or physician care.

---

# Part II — AI & Autonomous Agent Manual

This section gives AI assistants and autonomous research agents the exact programmatic contract, guardrails, and diagnostic workflow for using `watchmaker_v90_core.py` reliably without hallucinating fields or misreading physics.

## 10. Exact Programmatic API & Return Schemas

### Primary Entry Points (Use These — Do Not Call Single `gear_*` Functions Alone)
1. **`prepare_baseline_v86(base_recordings: list, idxs=SN_INV_96) -> dict`**
   - Encodes and merges `M >= 1` baseline arrays `(T, N)` into the Face 8 Algebraic Reference Manifold.
   - Returns keys: `['D_base', 'S_ref', 'base_recordings', 'base_scs', 'idxs']`.
2. **`whole_clock_state_distance(D_base, D_query, idxs=SN_INV_96, base_recordings=None, query_recordings=None, prepared_baseline=None) -> dict`**
   - Always pass `prepared_baseline=pb` (from `prepare_baseline_v86`) and `query_recordings=qw` for $O(1)$ streaming and full v9.0 faces.
   - Exact returned keys (38 keys):
     - **Baseline diagnostics:** `baseline_n`, `baseline_snr`, `baseline_geo_med_deg`, `baseline_geo_max_deg`, `baseline_oi_ratio`, `baseline_unsettled_warning`, `small_baseline_warning`, `self_scaled`, `recommended_metric`.
     - **Temporal distance arrays (length `K`):** `geodesic_deg`, `l4_shift`, `arcsinh_shift`, `breakout_ratio`.
     - **Face 6 Temporal & Breathing (length `K`):** `face6_coh_l4`, `face6_coh_arcsinh`, `face6_coh_max`, `face6_coh_breakout_ratio`, `face6_coh_concentration`, `face6_coh_gear`, `face6_breath_bulk`.
     - **Face 6 Spatial, Energy, 3-Body, Cascade, PAC, Iso-KPZ (length `K`, or `None` when `N < 2`):** `face6_spatial_coh`, `face6_spatial_innov`, `face6_spatial_octaves`, `face6_flow_align`, `face6_flow_align_octaves` (`fa_oct0/1/2`), `face6_energy_octaves`, `face6_energy_flow_align` (`efa_mean`), `face6_3body_multiscale`, `face6_3body_flow_align`, `face6_cross_scale`, `face6_pac` (`pac_innov`), `face6_pac_flow_align`, `face6_iso_kpz`.
     - **Face 7 & Pillars 9–11 (list of `K` dicts, or `None` when `T < 100` for recurrence/timeline):** `face7_rec_lyap` (`rec_lyap`), `face7_bisp` (`bisp_im`), `face7_accel` (`accel_mad`, `accel_arrow`), `face7_timeline` (`timeline_arrow`), `face7_chirp` (`spec_chirp`).
3. **`whole_clock_regime_summary_v90(sd: dict) -> str`**
   - Synthesizes all 8 Faces + 11 Pillars into a pipe-delimited physical diagnosis string (e.g., `MATCHED/CALM`, `APPROACHING_TIPPING/WAVE_EMERGENCE`, `POST_EVENT_RECOVERY`, `SLOWING_DOWN/DILATED | ENERGY_CONTAGION_FLIPPED`, `ISOTROPIC_KPZ_UPWARD | RESONANT_3WAVE`, `SINGLE_GEAR_SPIKE(G27D_NonAbelianHolonomy)`).
4. **`scan_event_horizon(X, win=160, step=40, verbose=True, include_face6_breath=True, include_face6_spatial=True) -> dict`**
   - Blind single-recording scanner with exact $\mathcal{T}$-covariance (`peak_z_err = 0.00e+00`). Key fields: `peak_center_t`, `peak_z`, `dominant_axis`, `dominant_gear`, `peak_dipole_z`, `peak_geodesic_z`, `peak_geodesic_t`, `peak_face6_coh_z`, `peak_face6_breath_z`, `peak_face6_spatial_z`.
5. **`watchmaker_v60_core_audit(name, blocks, is_control=False, verbose=True) -> dict`**
   - Ensemble audit returning `sn_inv_84` (`verdict`, `d`, `ch`), `graph_radar`, `energy_radar`, `tri_synergy`, `tri_innov`, and `phase_regime`.
6. **Direct Standalone v9.0 Probes (for per-window inspection alongside whole-clock audits):**
   - `probe_cross_scale_cascade_v81(X)` -> `{'cs_local', 'cs_nonloc', 'cs_nonloc_coh'}`
   - `probe_isotropic_kpz_v88(X)` -> `{'iso_kpz_flux', 'iso_kpz_abs'}`
   - `probe_recurrence_lyapunov_v90(X)` -> `{'rec_lyap', 'rec_lyap_abs'}`
   - `probe_resonant_bispectrum_v90(X)` -> `{'bisp_im', 'bisp_abs'}`
   - `probe_intra_window_accel_v90(X)` -> `{'accel_arrow', 'accel_mad'}`
   - `probe_timeline_compass_v90(X)` -> `{'timeline_arrow', 'timeline_abs'}`
   - `probe_spectral_chirp_v90(X)` -> `{'spec_chirp', 'spec_chirp_abs'}`

---

## 11. Face 8 Algebraic Reference Manifold ($O(1)$ Streaming & Privacy Pattern)

Face 8 represents any baseline window as a sufficient-statistic state `S = encode_clock_state_v90(X)`. Merging states is an exact **abelian monoid** (`merge_clock_states_v90([S1, S2, ...])` is bit-exact commutative and associative to `0.00e+00`):

```python
import watchmaker_v90_core as wm

# Incremental / distributed baseline merging with zero raw-waveform storage:
states = [wm.encode_clock_state_v90(w, idxs=wm.SN_INV_96) for w in baseline_windows]
S_ref = wm.merge_clock_states_v90(states)

# Compare any new window in O(1) time independent of M:
S_q = wm.encode_clock_state_v90(new_window, idxs=wm.SN_INV_96)
diff = wm.compare_clock_state_v90(S_ref, S_q)
```

For standard streaming with full `whole_clock_state_distance` compatibility, call `pb = wm.prepare_baseline_v86(base_windows)` once and pass `prepared_baseline=pb` on every query.

---

## 12. Hard Guardrails & Anti-Patterns for AI Systems

1. **NEVER isolate a single gear** (`gear_G*`) as a standalone pass/fail detector. Always evaluate the whole clock (`whole_clock_state_distance` + `whole_clock_regime_summary_v90`, or `watchmaker_v60_core_audit` / `scan_event_horizon`).
2. **NEVER apply causal pre-processing** (`lfilter`, causal EMA, `ffill`, causal rolling z-score) before Watchmaker. Always use `rg_coarse_grain_teven` and `symmetric_gap_bridge`.
3. **ALWAYS guard `None` outputs** on `face6_spatial_*`, `face6_flow_align*`, `face6_pac*`, `face6_iso_kpz` (when `N < 2`) and `face7_timeline` / `face7_rec_lyap` (when `T < 100`).
4. **NEVER report a discovery without a null gate:** Always run same-window FFT phase-randomized spectral clones (and detrended clones when `X[0] != X[-1]`) and report the exact real vs. clone comparison.
5. **NEVER frame physiological prototypes as medical devices:** Always state clearly that Night-Watch, Heart-Watch, and clinical benchmarks are open-source research prototypes only.
6. **ALWAYS run `python3 watchmaker_v90_core.py` after any core edit** to verify every symmetry invariant remains `<= 1e-13`.

---

## 13. "Looking Through the Clock" Diagnostic Protocol

When an experiment gives an unexpected result (for example, one patient or one simulation seed inverts below `0.50` AUROC), **do not immediately tune thresholds or discard the outlier—look through the clock:**

1. Check `sd["baseline_unsettled_warning"]`, `sd["baseline_snr"]`, and `sd["baseline_geo_max_deg"]`. (In CHB-MIT `chb03` and `chb10`, the "calm" baseline was actually recorded after a seizure cluster, and the clock flagged it blind!)
2. Check `sd["face6_coh_concentration"]` (`F6_L4 / F6_ArcS`) and `sd["face6_coh_gear"]` to see whether a single topological gear spiked (`> 12.0`) vs. a broad multi-gear shift.
3. Check `(TL, Chrp11)` to distinguish **approaching tipping** (`TL > 0, Chrp11 < 0`) from **post-event recovery** (`TL < 0, Chrp11 > 0`) or **sensor gain drift** (`TL > 0, Chrp11 ≈ 0`).
4. Check `RG2 = rg_coarse_grain_teven(X, 2)`—if `RG1` is quiet but `RG2` lights up, the physical transition lives at a slower timescale than your native sampling rate.

---

## 14. Copy-Paste End-to-End Verification Pipeline

```python
#!/usr/bin/env python3
"""Minimal AI-Agent End-to-End Verification Template for Watchmaker v9.0."""
import numpy as np
from scipy.stats import mannwhitneyu
import watchmaker_v90_core as wm


def auroc(neg, pos):
    u = mannwhitneyu(pos, neg, alternative="two-sided")
    return float(u.statistic / (len(pos) * len(neg))), float(u.pvalue)


def spectral_clone(X, seed=0):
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


def verify_domain(base_wins, calm_wins, event_wins, label="MyDomain"):
    pb = wm.prepare_baseline_v86(base_wins, idxs=wm.SN_INV_96)
    D_calm = np.array([wm.eval_sym116_v605(w) for w in calm_wins], dtype=np.float64)
    D_evt = np.array([wm.eval_sym116_v605(w) for w in event_wins], dtype=np.float64)
    sd_calm = wm.whole_clock_state_distance(pb["D_base"], D_calm, idxs=wm.SN_INV_96, prepared_baseline=pb, query_recordings=calm_wins)
    sd_evt = wm.whole_clock_state_distance(pb["D_base"], D_evt, idxs=wm.SN_INV_96, prepared_baseline=pb, query_recordings=event_wins)

    print(f"=== {label} (Watchmaker v9.0) ===")
    print("  Baseline unsettled?:", sd_evt["baseline_unsettled_warning"], "| Recommended:", sd_evt["recommended_metric"])
    print("  Calm Compass       :", wm.whole_clock_regime_summary_v90(sd_calm))
    print("  Event Compass      :", wm.whole_clock_regime_summary_v90(sd_evt))
    for k in ("arcsinh_shift", "geodesic_deg", "face6_coh_arcsinh", "face6_breath_bulk", "face6_flow_align"):
        if sd_calm.get(k) is not None and sd_evt.get(k) is not None:
            au, p = auroc(sd_calm[k], sd_evt[k])
            print(f"  {k:20s}: AUROC={au:.3f} (p={p:.2e})")

    clones = [spectral_clone(w, seed=i) for i, w in enumerate(event_wins)]
    ca = wm.watchmaker_v60_core_audit(f"{label}_Clones", clones, is_control=True, verbose=False)
    print(f"  Spectral Clone Null : {ca['sn_inv_84']['verdict']} (d={ca['sn_inv_84']['d']:+.2f})")
```
