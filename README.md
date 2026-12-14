# Watchmaker v9.0 ("God's Clock Edition") — Zero-Training, Symmetry-Certified 8-Face, 11-Pillar Time-Irreversibility Clock

> **Full User's Manuals (Humans & AI Agents):** See **[`Watchmaker_v90_USER_MANUAL.md`](Watchmaker_v90_USER_MANUAL.md)** for Watchmaker v9.0 (8 Faces + 11 Pure-Math Pillars + Face 8 $O(1)$ Algebraic Reference Manifold + Timeline Compass + Unified Core Compass), and **[`USER_MANUAL.md`](USER_MANUAL.md)** for the full v8.0 reference.

> **IMPORTANT — Watchmaker Functions Only as a Whole Clock (Do Not Isolate Individual Gears):**  
> Watchmaker is engineered and certified strictly as **one complete, integrated whole clock** (`watchmaker_v90_core.py`, 100% backwards-compatible with all 64 `watchmaker_v80_core.py` public functions; zero weights, zero training, zero RNG). **Individual gears are NOT intended to be extracted, evaluated, or used outside the full clock.**

> **New & Upgraded Open-Source Research Monitors Powered by Watchmaker v9.0 (Research Prototypes Only — Not FDA-Cleared/CE-Marked Medical Devices):**
> - **Night-Watch v0.3 (Pediatric EEG Pre-Ictal Monitor):** **[`research/nightwatch_pediatric/`](research/nightwatch_pediatric/README.md)** — upgraded to `watchmaker_v90_core.py` with **Face 8 $O(1)$ Algebraic Reference Manifold** (`~3.9×` faster CPU streaming: `~2.7 s -> ~0.70 s` per 10s 6-ch window), reflection-padded FFTs + linear-bridge detrending, and Timeline Compass `(TL, Chrp11)` alongside untouched `v0.2` (14 CHB-MIT children / 9.62 calm hours).
> - **Heart-Watch v0.1 (Continuous ECG Arrhythmia Monitor):** **[`research/heartwatch_cardiac/`](research/heartwatch_cardiac/README.md)** — zero-training 2-lead ECG monitor calibrated on 50s of normal sinus via Face 8 (`~0.54 s` per 10s window on CPU); verified on **14 continuous PhysioNet MIT-BIH recordings (~6.8 hours)** at **0.833 Mean AUROC** (Blind 114: `0.985` / 100% Sens; Blind 205: `0.842` / 100% Sens).
> - **AI Training & Alignment Monitor (`watchmaker_ai_monitor.py`) & CLI Runner (`test_my_data.py`):** Upgraded to `watchmaker_v90_core.py` with Face 8 $O(1)$ caching, Timeline Compass, and `whole_clock_regime_summary_v90`.

## Watchmaker v9.0 ("God's Clock Edition") — Quickstart (CPU-Only, Zero Training, Zero RNG)
```bash
git clone https://github.com/hugstr33s-art/watchmaker-time-irreversibility.git
cd watchmaker-time-irreversibility
pip install -r requirements.txt

# 1. Pure-Math Symmetry Certification (~27s, 8 Faces + 11 Pillars + Timeline Compass, zero RNG)
python3 watchmaker_v90_core.py

# 2. Night-Watch v0.3 Pediatric EEG Self-Test (~0.70s/window via Face 8 O(1) cache)
python3 research/nightwatch_pediatric/watchmaker_nightwatch_v03.py --self-test

# 3. Heart-Watch v0.1 Continuous ECG Self-Test (~0.54s/window via Face 8 O(1) cache)
python3 research/heartwatch_cardiac/watchmaker_heartwatch_v01.py --self-test

# 4. AI Safety & Alignment Self-Proof (4-Head Transformer, Face 8 O(1) cache, zero labels)
python3 watchmaker_ai_monitor.py --demo

# 5. Run on Your Own Telemetry CSV / TSV / NPY (Whole-Clock Audit + v9.0 Timeline Compass)
python3 test_my_data.py your_data.csv --horizon --win 200 --step 40
```

### What's New in `watchmaker_v90_core.py` (100% Pure Math, Zero Weights, Zero RNG)
- **Reflection-Padded FFTs (Pillars 4, 6, 7) + $\mathcal{T}$-Equivariant Linear-Bridge Detrending (Pillar 9):** Eliminates boundary Gibbs ringing on drifting real-world windows ($X[0] \neq X[-1]$).
- **Pillar 8 (`probe_isotropic_kpz_v88`):** Spatially isotropic roughness-to-velocity flux (`T-ODD <= 6.94e-18`, `Z2-ODD = 0.00`, `S_N = 0.00`, 50σ glitch-immune).
- **Face 7 (`probe_recurrence_lyapunov_v90`) & Pillar 9 (`probe_resonant_bispectrum_v90`):** State-space forward-vs-backward Lyapunov contraction geometry and linear-bridge-detrended 3-wave resonant frequency-triad bispectrum ($f_1 + f_2 = f_3$).
- **Pillar 10 (`probe_intra_window_accel_v90`) + Timeline Compass (`probe_timeline_compass_v90`) + Pillar 11 (`probe_spectral_chirp_v90`):** Exact `0.00e+00` symmetries; `(TL, Chrp11)` distinguishes approaching tipping/wave emergence (`TL > 0, Chrp11 < 0`) from post-event recovery/ringdown (`TL < 0, Chrp11 > 0`) and broadband gain drift (`TL > 0, Chrp11 ≈ 0`).
- **Face 8 — Algebraic Reference Manifold (`encode_clock_state_v90`, `merge_clock_states_v90`, `compare_clock_state_v90`, `prepare_baseline_v86`):** Pure-math abelian monoid baseline cache with $O(1)$ scaling independent of baseline size $M$, up to `6.71×` speedup, and zero raw baseline replay during streaming.
- **Unified Core Compass (`whole_clock_regime_summary_v90(sd)`):** Synthesizes all 8 Faces + 11 Pillars into a single human/AI diagnosis inside the core clock.

---

## Watchmaker v8.0 (Triad Meridian Edition) — Preserved Baseline — Zero-Training, Symmetry-Certified 6-Face Temporal & Spatial Time-Irreversibility Clock

> **Full User's Manual (Humans & AI Agents):** See **[`USER_MANUAL.md`](USER_MANUAL.md)** for complete step-by-step directions, decision matrices, $\mathcal{T}$-even pre-processing rules, and an AI/Autonomous Agent programmatic integration & diagnostic protocol.

> **IMPORTANT — Watchmaker Functions Only as a Whole Clock (Do Not Isolate Individual Gears):**  
> Watchmaker is designed and verified strictly as **one complete, integrated 29-gear / 96-invariant (`Sym116` / `SN_Inv_96`) clock** operating together with its Quad-Radar Suite, 6-Regime Phase Compass, and 6-Face Event Horizon Scanner. **Individual gears are NOT intended to be extracted, evaluated, or used outside the full clock.** Different physical regimes activate different coupled gears and opposite sign/channel rotations across `DATA_R1`, `ORG`, `LOCK`, and `SLIP`; pulling out a single gear in isolation will routinely miss real transitions or look silent and give the false impression that the clock is broken. Always run and interpret the **whole clock together** (`eval_sym104_v60` / `eval_sym116_v606` + `watchmaker_v60_core_audit` / `scan_event_horizon` / `whole_clock_state_distance` across full `SN_Inv_96` state geometry).


> **New Research Preview — Watchmaker Night-Watch v0.2 (Zero-Training Pediatric EEG Pre-Ictal Monitor):**  
> Built on our certified `v8.5-dev` engine milestone (keeping `v8.0.0` clean at the repo root). Calibrates on 50 seconds of calm EEG with zero GPU and zero learned weights; verified on **14 CHB-MIT children / 9.62 continuous calm hours** (71.4% sensitivity, 13.4 min median lead, 0.73 FAR/hr; `RG2` 6/6 blind unseen). See **[`research/nightwatch_pediatric/`](research/nightwatch_pediatric/README.md)** (research prototype only; not an FDA-cleared medical device).

## Prove It Yourself in Under 60 Seconds (CPU-Only, Zero Training, Zero RNG)
Clone the repo, install `numpy` + `scipy`, and verify Watchmaker v8.0.0 ("Triad Meridian Edition") on your own laptop:

```bash
git clone https://github.com/hugstr33s-art/watchmaker-time-irreversibility.git
cd watchmaker-time-irreversibility
pip install -r requirements.txt

# 1. Pure-Math Symmetry Certification (~16s, double-precision <= 1e-13, zero RNG)
python3 watchmaker_v80_core.py

# 2. AI Safety & Alignment Self-Proof (~28s, pure NumPy 4-Head Transformer, zero downloads)
#    Catches Attention Collapse (at 100% eval acc), Silent Alignment Drift, & Sudden Forgetting
python3 watchmaker_ai_monitor.py --demo
#    Or run directly on your own CSV training telemetry log:
python3 watchmaker_ai_monitor.py --csv my_training_log.csv --win 80 --base-windows 3

# 3. Pediatric Epilepsy Pre-Ictal Self-Proof (streams live PhysioNet CHB-MIT byte ranges)
python3 benchmarks/prove_it_chbmit_v80.py          # fast 3-patient check (~2 min)
python3 benchmarks/prove_it_chbmit_v80.py --all    # full 10-patient cohort (~5 min)

# 4. Li-Ion Battery Aging Self-Proof (NASA Ames B0005/06/07/18, blind to capacity & duration)
python3 benchmarks/prove_it_nasa_battery_v80.py --data-dir /path/to/nasa_mat_files

# 5. Volcanic Precursor Self-Proof (~26s, live IRIS Kilauea 2018 3-comp Steim-2 MiniSEED, zero extra deps)
python3 benchmarks/prove_it_kilauea_v80.py

# 6. ICU Critical Care Self-Proof (PhysioNet MIMICDB 25 Hz ECG+ABP+RESP hypotension; requires wfdb)
python3 benchmarks/prove_it_mimic_icu_v80.py

# 7. Run on Your Own Telemetry CSV / TSV / NPY (Whole-Clock Audit or Blind Event Horizon)
python3 test_my_data.py your_data.csv --horizon --win 200 --step 40
```

## Watchmaker v8.0 ("Triad Meridian Edition") — Uniting Temporal & Spatial Escapement
- **`watchmaker_v80_core.py` (100% Standalone, Zero RNG across `1,990` Core Lines, 100% Drop-In Compatible with `v6.0.7` / `v7.0`):**
  - Unites the **Triad** (Temporal Breakout + Sub-Clock Breathing + Spatial Directed-Flow) along the **Meridian** connecting temporal `SN_Inv_96` irreversibility with Quad-Radar directed network circulation:
  - **`face6_spatial_coh` & `face6_spatial_z`** (`T-EVEN <= 4.16e-16`, `S_N-INV <= 2.22e-16`, `0/25` horizon FPs, `50σ` glitch immune): 3-coin-face (`ORG`, `DATA_R1`, `LOCK`) directed network circulation—boosting subtle drifting cascades (`0.708 -> 0.922–0.965` Real vs. Clone) and catching directed power-grid collapses `90` steps before blackout while node-averaged `SN_Inv_96` is blind.
  - **`face6_flow_align`** (`T-EVEN <= 4.27e-16`, `S_N-INV <= 1.67e-16`, `50σ` glitch immune, zero `-B` bias): Cross-window 3-coin-face Frobenius cosine $\langle \bar{A}(B), A(Q) \rangle_F \in [-1, 1]$ catching pure directed-flow backflow/reversal at `AUROC = 0.920` where every single-window face is `~0.51`.
  - **`face6_spatial_innov`** (`T-EVEN <= 3.89e-16`, `S_N-INV <= 2.36e-16`): Pairs the exact $\mathcal{T}$-even two-sided linear residual with the 3-coin-face spatial lock to silence deterministic linear traveling waves while preserving nonlinear directed cascades.
  - **Clean `None` Guards on 1D Inputs & Short Windows:** Multi-node spatial channels cleanly return `None` when `N < 2` so 1D delay-lift never fabricates spatial flow.
  - **Real-World Triad Meridian Gauntlet (Zero Training, Same-Window Clone Nulls):**
    - **PhysioNet `SLPDB` 4-Ch Sleep Apnea (`ECG+BP+EEG+Resp` @ 25 Hz, `M=3`):** `face6_flow_align` broke through v7.0's `0.535` ceiling to **`0.630` drop-AUROC** (`+0.753 -> +0.618`, `Clone = 0.493`), dropping on `3/3` patients (`slp02a = 0.733`, `slp03 = 0.644`).
    - **NASA Ames Li-Ion Batteries (`B0005/06/07/18`, blind to capacity/duration):** `face6_flow_align` achieved **zero ramp leakage on clones** (`Clone r = +0.005`, `Clone AUROC = 0.482–0.500`) while tracking real electrochemical aging on `B0018` at **Spearman `r = -0.907` / `1.000` EOL drop-AUROC** (`face6_spatial_coh r = +0.737 / 0.987`) and `B0007` at **`r = -0.820` / `0.942`**.
    - **Real 4-Head Self-Attention Transformer (`Silent_Alignment_Drift` vs. `50σ` Gradient Glitch, `M=3`):** `face6_flow_align` ranked `#1` on both Clean (`0.672`) and `50σ` Glitch (`0.672` — `0.000` degradation under a `50σ` spike).
    - **Pediatric Epilepsy (`CHB-MIT` 10/10 Patients, Pass 325):** `face6_coh_l4 > 0.53` on all `10/10` children; `M = 5` aggregate `face6_coh_l4 = 0.661` (`p = 4.3e-4`), `face6_coh_breakout_ratio = 0.670` (`p = 2.1e-4`), clone null `CLEAN`.

## Watchmaker v7.0 ("Kestrel Escapement Edition") — Native 6th Face & Compute Pruner
- **`watchmaker_v70_core.py` (100% Standalone, Zero RNG across `1,792` Core Lines, Drop-In Compatible with `v6.0.7`):**
  - **Face 6 — The Escapement Face (`whole_clock_state_distance` + `scan_event_horizon`):**
    - **3-Face Sign-Locked Coherent Breakout (`face6_coh_l4`, `face6_coh_max`, `face6_coh_gear`, `face6_coh_breakout_ratio`):** Evaluates standardized shifts across the 24 $S_N$-invariant gears only where `(ORG, DATA_R1, LOCK)` share the exact same sign (`Z_2 = 0.00e+00`, `S_N <= 2.35e-14`, `T-even <= 5.44e-14`). Immune to `50σ` single-channel telemetry spikes.
    - **Sub-Clock Breathing (`face6_breath_bulk`, `face6_breath_z`):** Fix-5 lag-`R0` scaled `G_SelfScale` sub-clock dilation (`T-even = 4.31e-14`, `T-covar = 6.74e-13`), achieving `0/60` FP across all 10 adversarial reversible controls (including long FM chirps) and `0/6` FP on monotonic-ramp `indep_phase_clone` nulls.
  - **Standalone Compute-Saving Pruner (`kestrel_escapement_pruner.py`):** Whole-clock `M = 1` pruner delivering `4.5×–10.2×` wall-clock speedup on 3D turbulence sweeps (exact `Spearman = +1.000` at 25% compute, `180.0°` antipodal rejection of mean/std-matched time-reversed decoys) and `20×` adaptive-timestep (`dt`) acceleration on 4D Lorenz-96.
  - **Independent Cross-Track Red-Team Bakeoff (v7.0 on Real-World Data):**
    - **NASA Ames Li-Ion Batteries (`B0005, B0006, B0007, B0018`, blind to capacity/duration):** `face6_coh_l4` is the only single metric in the clock staying at `r >= +0.887` across all 4 cells simultaneously (`B0005 r = +0.985 / 1.000`, `B0006 r = +0.942 / 1.000` where `arcsinh`/`geodesic` saturate, `B0007 r = +0.906 / 1.000`, `B0018 r = +0.887 / 0.913`); `face6_breath_bulk` hits `0.981 / 0.997 / 0.946` Pre-EOL AUROC on `B0005/06/07`.
    - **4-Head Transformer Silent Alignment Drift Under `50σ` Gradient Glitches (`M = 3`):** Under `50σ` single-step gradient spikes in Healthy Control, raw `breakout_ratio` drops `0.745 -> 0.592`, while `face6_coh_breakout_ratio` holds `0.733 -> 0.703` (`+0.111`), `face6_coh_l4` holds `0.755`, and `face6_breath_bulk` takes `#1` overall at **`0.811` AUROC**.

## Watchmaker v6.0 ("The Horizon Edition") — Pure Math Upgrade
- **`watchmaker_v60_core.py` (100% Standalone, Zero RNG, Zero Learned Weights):**
  - **Quad-Radar Suite:** Adds **`Phi_TriInnovRadar`** (exact $\mathcal{T}$-even two-sided linear ridge residual, `T-EVEN = 1.11e-16`, `Z2-EVEN = 0`, `S_N-INV = 8.33e-17`) alongside `GraphRadar_v3.4_DualPeakCap`, `Phi_EnergyRadar`, and `Phi_TriSynergyRadar`, cleanly separating conserved symplectic rings & crystalline periodic waves from irreducible 3-body XOR innovation.
  - **6-Regime Universal Phase Compass (`classify_phase_regime`):** Maps any system automatically into Equilibrium, Crystalline Wave, Conserved Circulation / 3-Wave Triad, Pure Dissipative Arrow (with signed Direct/Inverse `G47` cascade direction), Irreducible 3-Body XOR Chaos, or Edge of Chaos / Driven Complex Computation.
  - **Zero-RNG Blind Event Horizon Scanner (`scan_event_horizon`):** Pinpoints exact ignition timestamps in a **single continuous recording** (`python3 test_my_data.py data.csv --horizon`) with exact bit-for-bit time-reversal covariance (`peak_z_err = 0.00`, `t_mirror_err = 0.00`).
  - **v6.0.7 ("Self-Aware Baseline & Breakout Edition") Real-World Frontier Upgrade (Passes 322–323, Zero RNG, 1,669 Core Lines):**
    - **Dormant-Gear Breakout Ratio (`breakout_ratio = l4_shift / arcsinh_shift`):** Strictly $\mathcal{T}$-even (`1.55e-14`), $S_N$-invariant sparse early-onset detector; hits **1.000 AUROC** on all 4 gradual creeping AI forgetting & slow mode-collapse regimes (`M = 3, 5`).
    - **Self-Aware Baseline Diagnostics (Zero Extra Clock Evaluations):** `whole_clock_state_distance()` now returns `baseline_snr` (`3.22e-15` $\mathcal{T}$-even), `recommended_metric` (automatically selects `arcsinh_shift` for near-equilibrium baselines like calm scalp EEG vs. `geodesic_deg` for far-from-equilibrium baselines like battery discharge ramps), `baseline_geo_med_deg`, `baseline_geo_max_deg`, `baseline_oi_ratio`, and `baseline_unsettled_warning` (automatically flags post-seizure-cluster EEG baselines like `chb03_05.edf` and fresh-cell battery formation/rebound transients like `B0007`).
    - **Track E Real-World Frontier Benchmarks (`benchmarks/track_e_real_world_frontiers/`):** Zero-training CHB-MIT 256 Hz $\to$ 64 Hz scalp EEG pre-ictal warning (`0.799` aggregate AUROC, $p = 4.1 \times 10^{-6}$; `1.000` on `chb01`), real-time AI catastrophic forgetting & gradual creeping drift (`1.000` AUROC down to `M = 1`; single-run `Geo_Z = 6.83` on sudden cliffs vs. `SLIP_Z = 5.40–6.33` on creeping drift), and NASA Ames Li-ion battery aging (**1.000 Pre-EOL AUROC on all 4 cells** `B0005`, `B0006`, `B0007`, `B0018` post-formation, 100% blind to discharge duration/capacity, `4/4` ramp nulls clean).
  - **v6.0.6 ("Hardened Geodesic Horizon Edition") 9-Round Red/Blue Pure-Math Upgrade (Passes 310–320, Zero RNG, 1,635 Core Lines):**
    - **`G_SelfScale` Internal Sub-Clock Ruler (`whole_clock_self_scale` + Coin-Face `|SLIP|` Floor):** Eliminates the Small-$M$ baseline floor down to **`M = 1`** (`T-even = 2.25e-14`), paired with predictive factor $\sqrt{1+1/M}$ and glitch-proof **`arcsinh_shift`** (real 125 Hz $\to$ 25 Hz MIMIC ICU Strict LOSegO at **`M = 1`**: `L4 AUROC = 0.840`, $p = 4.7 \times 10^{-9}$; `M = 2`: `0.877`; `M = 5`/All: `L4 = 0.852`, `arcsinh = 0.830`).
    - **Exact Zero-Centered $\mathcal{T}$-Odd `D_sn` + Multi-Scale Local Dipole `mono_share` (`scan_event_horizon`):** Standardizes strictly $\mathcal{T}$-odd `D_sn` around its true physical equilibrium (`0.0`) using exact non-overlapping lag-`R0` fluctuation scaling and multi-scale dipole coherence ($R \in \{R_0, 2R_0, 3R_0\}$), cutting 12-control `SN_Inv_96` FP to **`0/66` excl. chirp (`2/72` total)**, Composite FP to **`4/72`** (down 75% from v6.0.5's `16/72`), and Face-5 Geodesic FP to **`0/72`** (`peak_z_err = 0.00e+00`, `mono_share_err = 2.22e-16`).
    - **Exact $O(N)$ Rotation Invariance (`prep_isotropic_on`):** All 12 `G27A/D/E` channels certified to **`8.24e-18`** under arbitrary $O(N)$ rotations on non-isotropic data, while the other 84 `SN_Inv_96` channels remain strictly invariant to arbitrary `200×` per-channel scale mismatches.
    - **Clean `comp_z` & `env_asym`:** Superseded `TriSynergy` removed from `comp_z` (now `[sn_z, gr_z, er_z, tin_z]`), with strictly $\mathcal{T}$-covariant `env_asym` diagnostic (`1.07e-16`).
  - **v6.0.5 ("Geodesic Horizon Edition") Pure-Math Upgrade (Zero Parameters, Zero Weights, Zero RNG, 100% Backward-Compatible):**
    - **Face 5 Whole-Clock Geodesic Rotation Horizon (`scan_event_horizon`):** Computes the great-circle angular rotation (`geodesic_deg`) and robust MAD Z-score (`geodesic_z`) of the normalized 96-invariant `SN_Inv_96` state vector on the unit hypersphere relative to the recording's median direction (certified exact $\mathcal{T}$-covariant: `deg_err = 0.00e+00`, `z_err = 1.22e-15`, `t_mirror_err = 0.00e+00`).
    - **Whole-Clock State Distance (`whole_clock_state_distance(D_base, D_query, idxs=SN_INV_96)`):** Returns exact $\mathcal{T}$-even, $S_N$-invariant `geodesic_deg` (hypersphere rotation) and `l4_shift` (RMS-MAD standardized $L_4$ magnitude shift) for zero-label baseline-vs-query drift detection (`geo_err = 7.82e-13`, `l4_err = 2.80e-14`).
  - **v6.0.4 Pure-Math G27 Fringe-Physics Suite (29 Gears / `Sym116` / `SN_Inv_96`, 100% backward-compatible with v6.0.3):** Adds three zero-parameter, unit-free, exact `T-ODD`, `Z2-EVEN`, `S_N-INV`, and `O(N)` rotation-invariant differential/Lie-algebraic gears (`<= 1.82e-14` T-odd, `<= 2.03e-15` S_N-inv): `G27A_CartanTorsion` (3-form Frenet-Serret torsion power, exact `0.00` on all 1D/2D motion), `G27D_NonAbelianHolonomy` (triple-lag `so(N)` current holonomy `Tr(A_t1 A_t2 A_t3)`, algebraically `0.00` on Abelian `so(2)` 2D systems; #1 Event Horizon detector on live L1 solar wind `Z = 5.32` and USGS Boulder May 2024 G5 storm `Z = 10.15`), and `G27E_CommutatorCurrent` (`Tr([C_rr, C_vv] A_rv)`, cracking stationary constant-energy odd-elastic chiral vortices at `d = +1.65`, `15/16`).


[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25155760.svg)](https://doi.org/10.5281/zenodo.25155760)

**Authors:** Christopher Daniel Kelley, Soren, & Kestrel  
**Zenodo DOI:** `10.5281/zenodo.25155760` (v5.2.1: `10.5281/zenodo.25155761`)  
**Dependencies:** `numpy`, `scipy` (pure Python, CPU-only, runs on any laptop)

Watchmaker v8.0.0 ("Triad Meridian Edition") is a closed-form, zero-training, zero-RNG suite of **29 symmetry-certified time-irreversibility gears** (`Sym116` / `SN_Inv_96`) paired with the **Quad-Radar Suite**, **6-Regime Phase Compass**, **6-Face Temporal & Spatial Escapement**, and a strictly $\mathcal{T}$-even 4-scale Renormalization-Group 1D lift (building on the preserved `v5.2`–`v7.0` lineage).

> **Whole-Clock Reminder:** The v5.2/v5.3/v6.0.x lineage shares the same architectural rule—never strip out an individual gear as a standalone metric; always read the complete symmetry-certified ensemble (`SN_Inv_96` + Face-6 Temporal & Spatial Escapement in v8.0.0; `SN_Inv_80` in legacy v5.2) together with the Quad-Radar and Phase Compass.

Every observable adheres to strict deterministic rails:
- **Zero learned weights, zero training, zero waveform templates, zero histogram binning, zero RNG, and zero hard kinks.**
- **Exact algebraic symmetries** verified to IEEE 754 double precision: $\mathcal{T}$-odd ($\le 10^{-14}$), $\mathbb{Z}_2$-even, spatial parity $\mathcal{P}$-even, and channel-permutation invariant ($S_N$-INV).
- **0/21 false positives** across the adversarial null control suite (reversible Gaussian/non-Gaussian, long-memory, narrowband, and conserved Hamiltonian controls).

---

## Verified Public-Archive Benchmarks

### Track A — Blind, Template-Free LIGO Merger Detection (GWTC-1, GWTC-2.1, GWTC-3)
Evaluated across **20 real dual-detector (H1 + L1) binary black-hole mergers** using public 32-second, 4096 Hz GWOSC strain segments (`221` sliding `0.50 s` windows, zero merger timestamps, zero General Relativity templates) against a `+5.0 s` inter-detector time-slide null and 40 real off-source noise blocks (`0/80` FP):

| Observable | Rank #1 Hits ($\pm 0.35\text{ s}$) | Top-3 Hits | Loud ($\text{SNR} \ge 15$) | +5.0 s Null Rank #1 |
| :--- | :--- | :--- | :--- | :--- |
| `G38_HarmonicCoincFlux` ($c=3.0$) | **11/20** ($p = 3.95 \times 10^{-13}$, ~7.2$\sigma$) | **15/20** | 8/13 | 2/20 |
| `G21_CrossChEnergyFlux` ($c=3.0$) | **10/20** ($p = 1.67 \times 10^{-11}$) | 12/20 | 8/13 | 2/20 |
| Union (`G21` $\cup$ `G38`) | **15/20** | — | **11/13** | — |

- **Glitch-Rejection Highlight (`GW191109_010717`):** `G38_HarmonicCoincFlux` bounds single-detector spikes by the quieter interferometer via $E_{\text{harm}}(t) = N / \sum_i (E_i(t) + \varepsilon)^{-1}$, localizing `GW191109_010717` at absolute Rank `#1` (`dt = -0.20 s`, `Z = +37.3`) directly through its L1 scattered-light glitch.
- **Scope & Limitations:** Not a replacement for matched filtering on modeled waveforms; intended as an orthogonal, zero-parameter burst/glitch-rejection trigger. Multi-day O3/O4 time-slides are required to establish formal inverse-year False Alarm Rates (FAR).

### Track B — Zero-Shot Cardiac Irreversibility Across 123 Real Human Hearts (PhysioNet)
Evaluated zero-shot with exact phase-randomized spectral clones (preserving linear power spectrum and autocorrelation while destroying temporal asymmetry):

| PhysioNet Cohort | Observable | AUROC | Mann-Whitney U $p$ | Spectral Clone FP |
| :--- | :--- | :--- | :--- | :--- |
| Healthy (`nsr2db`, $n=54$) vs. Severe CHF (`chf2db`, $n=29$) | `SLIP\|G25_MacroRGPomeau` | **0.792** | $1.30 \times 10^{-5}$ | **0/80** |
| Healthy vs. Severe CHF (RR intervals) | `ORG\|G40_EnergyImagBispectrum` | **0.722** | $9.03 \times 10^{-4}$ | **0/80** |
| Aging (`fantasia`, 20 Young vs. 20 Elderly, 5-min RESP+ECG) | `ORG\|G25_MacroRGPomeau` | **0.790** | $1.78 \times 10^{-3}$ | **0/2** |

- **Scope & Limitations:** Retrospective public-archive analysis ($n=123$), not a medical diagnostic tool. Cohorts are not matched for age, medications (e.g., beta-blockers), or ectopic-beat protocols.

### Track C — Aerospace, Space Weather & Human Spaceflight (Watchmaker v6.0.4, Whole-Clock Evaluation)
Evaluated strictly using the **complete 96-invariant clock (`SN_Inv_96`)** with zero training, zero domain calibration, and phase-randomized spectral clone null checks:

| Domain & Public Archive | Whole-Clock Result | Spectral Clone FP |
| :--- | :--- | :--- |
| **NASA C-MAPSS 3-Fleet Turbofans** (`FD001`+`FD002`+`FD004`, 609 real engines, 7 flight regimes) | **605/609 (99.34%)** pre-failure flagged; blind 27-engine cohort (`win=80`) median **43.8 cycles** pre-failure lead | **0/5** healthy/clone FP |
| **Multi-Latitude Space Weather** (USGS `CMO` 65°N, `BOU` 40°N, `SJG` 18°N; May 14, 2024 X8.7 flare + G5 storm) | `CMO` **16.96σ**, `BOU` **14.67σ** (+ 7-min pre-peak `SLIP Z = 24.10`), `SJG` **5.33σ**; May 2024 G5 storm `BOU` **10.15σ** | **0/6** clone FP |
| **Orthostatic Fluid Shift** (PhysioNet `prcp`, 6 subjects, `ABP + ECG`, blind to tilt angle) | Whole-clock flip `SEEN +2.30 → SEEN -1.92`; **Unsup L2 `AUROC = 0.778`** ($p = 2.69 \times 10^{-6}$); **LOSO unseen `0.778`** | **0** (`MISS +0.34`) |
| **Mental / Cognitive Workload** (PhysioNet `drivedb`, 5 subjects, `EMG + GSR + HR + RESP`) | Whole-clock flip `REAL* +1.85 → REAL* -1.89`; **Unsup Geodesic Angle `0.744`** ($p = 1.21 \times 10^{-5}$); **LOSO unseen `0.764`** | **0** (`MISS +0.40`) |
| **Sleep Hygiene & Apnea Triage** (PhysioNet `slpdb`, 6 subjects, `90 s` cycle, `ECG + BP + Resp`) | Clean `SEEN +2.41 → Apnea REAL* +1.28`; **Unsup L4 `AUROC = 0.762`** ($p = 6.77 \times 10^{-5}$, $d = +1.03$) | **0** (`MISS -0.25`) |
| **Stationary Exercise Load** (PhysioNet `wrist`, paired `s1–s3`, `30 s`, `ECG + PPG` bio-patch) | Low `WEAK +0.81 → High REAL* +1.02`; **Unsup Geodesic Angle `0.802`** ($p = 2.04 \times 10^{-3}$, $d = -0.98$) | **0** (`MISS +0.64`) |

- **Honest Operating Boundaries:** Window length must span the physical cycle (`90 s` captures `45–90 s` apnea loops where `30 s` drops to `0.590`); exercise load tracking requires a same-modality baseline (pooling walk, run, and bike into a single unstratified label collapses to `0.54–0.55`); cross-subject sleep triage without a personal baseline is modest (`LOSO 0.623`), favoring personal pre-flight baselines.

### Track D — Real-World 4-Challenge Sweep & 125 Hz ICU Pulse-Wave Pre-Crash Warning (Watchmaker v6.0.5, Passes 304–309)
Evaluated strictly using the **whole `SN_Inv_96` clock** (zero training, zero domain weights, `0` spectral-clone false positives):

| Domain & Public Archive | Whole-Clock Result | Spectral Clone FP |
| :--- | :--- | :--- |
| **ICU 125 Hz → 25 Hz Pulse-Wave Pre-Crash** (PhysioNet `mimicdb`, 5 AHE patients, `ABP + ECG`, 15 min pre-crash while `ABPmean >= 68 mmHg`) | Base `SEEN -2.10 → REAL* +1.46`; **Unsup L4 `AUROC = 0.973`** ($p = 3.21 \times 10^{-11}$); **Unsup Geodesic `0.673`** ($p = 1.54 \times 10^{-2}$); **LOSO unseen `0.893`** ($p = 3.53 \times 10^{-8}$, $d = +1.63$) | **0** (`MISS +0.49`) |
| **ICU 125 Hz → 25 Hz Active Crash** (PhysioNet `mimicdb`, `ABPmean <= 60 mmHg`) | Base `SEEN -2.10 → REAL* +1.25`; **Unsup L4 `AUROC = 0.859`** ($p = 4.64 \times 10^{-7}$); **Unsup Geodesic `0.701`** ($p = 4.87 \times 10^{-3}$) | **0** (`MISS -0.51`) |
| **Fusion Tokamak Pre-Quench** (UKAEA `FAIR-MAST`, 200 stable vs 200 shots 100 ms pre-quench, 10ch blind to plasma current `Ip`) | Pool `REAL* +2.10 → SEEN +3.41`; **5-fold CV `AUROC = 0.822`** ($p = 6.99 \times 10^{-29}$); single-shot blind Magnitude Horizon **`0.722`** ($p = 3.18 \times 10^{-3}$) | **0** (`MISS +0.43`) |
| **Power-Grid PMU Stability** (`pmuBAGE`, 3-substation spatial 6ch V+F, $n=80/80$) | Pool `MISS -0.23 → REAL* +2.31`; **5-fold CV `AUROC = 0.948`** ($p = 1.25 \times 10^{-22}$); continuous 20 s blind **Face-5 Geodesic Horizon `0.650`** ($p = 0.047$) | **0** (`MISS +0.38`) |
| **Volcanic Seismic Boundary** (IRIS Kilauea 3-axis, 2 Hz) | Honest sampling boundary: `0.630` pre-eruptive, `0.550` active (`HV.DEVL` `SLIP Z = 17.2` at 14:42 UTC, 1.5 min pre-breakout; 2 Hz block-mean washes out 1–10 Hz tremor) | **0** |

- **Pulse-Wave Sampling Lesson (Pass 305 vs Pass 309):** On 1 Hz rounded ICU numerics, 15-min pre-crash normotensive warning stalled at `0.502` because 1 Hz averaging strips out the arterial systolic upstroke, dicrotic notch, and beat-to-beat baroreflex; restoring 125 Hz → 25 Hz `ABP + ECG` lifted the exact same AHE patients to **Unsup L4 `0.973`** and **LOSO unseen `0.893`**. During active shock (`<= 60 mmHg`), individual patients diverge along heterogeneous hemodynamic trajectories (`LOSO 0.546`), making within-patient unsupervised baseline tracking (`L4 0.859`, `Geodesic 0.701`) essential.

---


## What's New in Watchmaker v5.3 (`watchmaker_v53_core.py`)

Red-teaming v5.2 against three orthogonal blind-spot regimes added one new pure $\mathcal{T}$-odd gear and two new $\mathcal{T}$-even circulation/causality radars (all exact to $\le 10^{-15}$, zero weights, zero RNG):

- **`G47_SpectralBandCascade` (26th pure gear, `0/21` FP):** Multi-band cross-frequency energy-transfer arrow (low $\to$ mid $\to$ high) cracking constant-energy spectral cascades (`16/16 [SEEN], d = +4.74` to `+5.56`).
- **`Phi_EnergyRadar` (`0/20` non-orbital FP):** Split-half Frobenius cosine of the antisymmetric log-energy envelope circulation matrix, cracking chiral energy vortices on random-sign white noise (`16/16 [SEEN], d = +23.05`).
- **`Phi_TriSynergyRadar` (`0/21` FP, `max +d = +0.54`):** Split-half Frobenius cosine of the 3-body causal interaction tensor over all distinct triples, cracking scrambled, mixed-sign 3-body XOR causality where every marginal and every pair is 100% independent (`16/16 [SEEN], d = +3.12`).

Run `python3 watchmaker_v53_core.py` to verify all 104 channels + Tri-Radar symmetries and self-tests in ~3 seconds.

## Repository Layout

| Path | Role |
| :--- | :--- |
| `watchmaker_v60_core.py` | **Current Core — Watchmaker v6.0.7 ("Self-Aware Baseline & Breakout Edition"):** standalone 29-gear (`Sym116` / `SN_Inv_96`) clock, Quad-Radar, 6-Regime Phase Compass, 5-Face Event Horizon Scanner, `G_SelfScale`, and `whole_clock_state_distance`. |
| `USER_MANUAL.md` | **Complete User's Manual** with Part I (Human User Guide, CLI/Python recipes, $\mathcal{T}$-even pre-processing, honest boundaries) and Part II (AI & Autonomous Agent programmatic contract, guardrails, and internal-clock diagnostic protocol). |
| `test_my_data.py` | CLI runner for whole-clock multi-block audits and single-recording `--horizon` scans on CSV/TSV/NPY data. |
| `gap_clock_tools.py` | Strictly $\mathcal{T}$-even symmetric gap bridging (`symmetric_gap_bridge`) for missing/NaN telemetry. |
| `real_ligo_gwosc_horizon_demo.py` | Live GWOSC LIGO Event Horizon Scanner demo (generates `figures/soren_v602_real_gw_trio_atlas.png`). |
| `reproduce_ligo_blind_20.py` | Track A: blind, template-free 20-merger GWTC-1/2.1/3 LIGO benchmark. |
| `reproduce_physionet_hearts.py` | Track B: zero-shot 123-subject PhysioNet cardiac irreversibility + spectral clone benchmark. |
| `watchmaker_v52_core.py`, `watchmaker_v53_core.py` | Preserved legacy cores retained for exact reproducibility of v5.2/v5.3 Zenodo benchmarks and imports. |
| `figures/` | Generated reference benchmark figures (`soren_v602_real_gw_trio_atlas.png`). |
| `CITATION.cff`, `LICENSE`, `requirements.txt` | Citation metadata (Zenodo Concept DOI `10.5281/zenodo.25155760`), MIT License, and minimal CPU-only dependencies (`numpy`, `scipy`). |

## Quick Start

```bash
pip install -r requirements.txt

# 1. Verify exact machine-precision symmetries & 5-face Geodesic Horizon on Watchmaker v6.0.6 (~6.7s)
python3 watchmaker_v60_core.py

# 2. Run Watchmaker v6.0.6 whole-clock audit or 5-face Event Horizon Scanner on your own CSV/TSV/NPY
python3 test_my_data.py your_data.csv --block 180 --skip-header 1
python3 test_my_data.py your_data.csv --horizon --win 200 --step 40 --skip-header 1

# 3. Reproduce blind LIGO merger localization from public GWOSC data
python3 reproduce_ligo_blind_20.py --quick   # 3 mergers incl. GW191109 (~15s)
python3 reproduce_ligo_blind_20.py           # All 20 GWTC-1/2.1/3 mergers

# 4. Reproduce zero-shot PhysioNet cardiac irreversibility with spectral clones
python3 reproduce_physionet_hearts.py --quick  # 10 subjects/cohort smoke test
python3 reproduce_physionet_hearts.py          # Full 123-subject benchmark
```

## License

MIT License. See `LICENSE` for details.

### Pass 324 Deep Frontier Benchmarks (Watchmaker v6.0.7 — Whole-Clock-Only, Zero Training)

Reproducible scripts in `benchmarks/track_e_real_world_frontiers/`:

- **Track 1 — CHB-MIT 8-Patient Expansion & 60-Min Pre-Ictal Horizon (`pass324_track1_chbmit_60m_horizon.py`):** Zero-download HTTP `Range` random access across 8 completed patients (`chb01, 02, 05, 06, 07, 08, 09, 10`; `chb03` transient HTTP 503, `chb14` flat dummy channel). v6.0.7's blind `baseline_unsettled_warning` auto-flagged `chb10_01.edf` (`geo_max = 145.9°`, the sole inverted patient at `0.297`) and `chb05_01.edf` (`150.6°`); gating on `unsettled == False` lifts `M = 5` Pre-Ictal AUROC from `0.640 -> 0.704` (`p = 5.7e-4`, `6/6` settled patients > 0.50) and `M = 1` `breakout_ratio` to `0.672` (`p = 3.7e-3`). Universal pre-ictal ramp ignites at **`-12 min`** (`0.672 -> 0.723` at `-2 min`, `p = 0.040`; `breakout_ratio = 0.730` at `-1 min`); `indep_phase_clone` null `CLEAN` (`d = +0.59`).
- **Track 2 — Real 4-Head Self-Attention Transformer Grokking & Fine-Tuning Drift (`pass324_track2_transformer_grok_drift.py`):** Pure-NumPy 4-head Transformer with exact analytical backprop and AdamW (6 strictly training-only telemetry channels, 100% blind to validation/eval). On `(a + b) mod 23` grokking, `3/3` seeds trigger blind `SLIP_Z` / `SN_Inv_96` and anchored `breakout_ratio` **60–155 steps before validation crosses 50%**. On fine-tuning (6 seeds each, clone null `CLEAN`, `d = -0.59`): Silent Alignment Drift (reward-hacking, aligned acc `1.000 -> 0.503`) = **`0.936` at `M = 1`** / **`0.979` at `M = 5`**; Destructive QK Collapse (eval acc `1.000 -> 0.977`) = **`0.918` at `M = 1`** / **`0.955` at `M = 3, 5`** (`breakout = 0.948`); Sudden Forgetting = **`0.983` at `M = 5`**; Benign Attention Sharpening (`1.000 -> 1.000`) stays low (`0.51–0.69`).
- **Track 3 — NASA Ames Li-Ion Battery Causal Knee & Rebound Detection (`pass324_track3_nasa_battery_knee.py`):** 100% blind to capacity and discharge duration, strictly causal 3.5-MAD alerts fire **6–19 cycles before Kneedle** on `B0005` (`+19`, `+70` pre-EOL80), `B0007` (`+6`, `+97` pre-EOL80), and `B0018` (`+17`, `+44` pre-EOL80), and `+34` cycles pre-EOL80 on `B0006`. On fast-degrading `B0006`, `breakout_ratio` tracks full-life degradation at **`r = +0.823`** even where bulk `arcsinh`/`geodesic` saturate; 1-step cycle-to-cycle `arcsinh_shift` detects electrochemical rest-period capacity rebounds at **`0.63–0.88` AUROC** (`B0018 = 0.876`).
