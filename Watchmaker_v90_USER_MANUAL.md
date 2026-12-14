# Watchmaker v9.0 — *God's Clock Edition*
## Complete Human & AI User Manual

**Core Engine:** `watchmaker_v90_core.py` (100% standalone, pure `numpy` + `scipy`)  
**External Workbench Loupe (Optional):** `watchmakers_gear_v90.py`  
**Credits:** Created and developed by **Christopher Daniel Kelley**, **Soren**, and **Kestrel**.

---

## 1. What Watchmaker v9.0 Is

Watchmaker v9.0 (*God's Clock Edition*) is a **100% pure-math, zero-weight, zero-training, zero-RNG** time-irreversibility and non-equilibrium physics instrument. It reads any multivariate (or 1D) time series as **one unified clock** across **8 Faces**, **11 Pure-Math Pillars**, and an **Integrated Timeline Compass Gear** — without ever training on data, fitting parameters, or using machine learning.

### Pure-Math Rails (Certified to Machine Precision)
- **Zero learned weights, zero training data, zero buckets, zero lookup tables.**
- **Zero RNG:** Repeat calls are bit-exact (`0.00e+00`).
- **Bit-Exact Streaming Cache (`prepare_baseline_v86`):** `2.35×` faster whole-clock streaming with `0.00e+00` difference vs. uncached.
- **100% Backwards Compatible:** All 64 public functions from `watchmaker_v80_core.py` are preserved.
- **Glitch- & Drift-Proof:** Reflection-padded FFTs (Pillars 4, 6, 7), exact $\mathcal{T}$-equivariant linear-bridge detrending (Pillar 9), and `arcsinh`/MAD compression protect against `50σ–1000σ` glitches and non-periodic real-world drift (`X[0] != X[-1]`).

---

## 2. The 7 Faces, 11 Pure-Math Pillars, & Timeline Compass

| Pillar / Face | Function in `watchmaker_v90_core.py` | Exact Symmetries ($\mathcal{T}$, $\mathbb{Z}_2$, $S_N$, Affine) | What It Sees |
| :--- | :--- | :--- | :--- |
| **1. Temporal Escapement + `RG2/RG4`** | `eval_sym116_v605`, `rg_coarse_grain_teven`, `whole_clock_state_distance` | `T-ODD = 1.85e-14`, `S_N = 5.43e-15`, `O(N) G27 = 1.65e-17`, `RG2 = 0.00` | 29 temporal gears across 3 coin faces (`ORG`, `R1`, `LOCK`) + `SLIP`; bounded `face6_coh_arcsinh` & spike detector `face6_coh_concentration = F6_L4 / F6_ArcS` |
| **2. Breathing Thermometer** | `face6_breath_bulk` | `T-EVEN`, `S_N-INV` | Medium viscosity, damping, memory, and hypersynchronization |
| **3. Dyadic Spatial Prism + FA** | `probe_dyadic_spatial_prism_v81`, `probe_dyadic_flow_alignment_v81` | `T-EVEN = 5.55e-17`, `Z2-EVEN = 0.00`, `S_N = 1.67e-16` | Directed circulation across dyadic octaves `(1,2)`, `(4,8)`, `(16,32)` + cross-window flow reversal (`+1 -> -1`) |
| **4. Dyadic Energy Prism + EFA** | `probe_dyadic_energy_prism_v81`, `probe_dyadic_energy_flow_alignment_v81` | `T-EVEN = 1.67e-16`, `Z2-EVEN = 0.00`, `S_N = 5.55e-17` | Reflection-padded log-energy contagion & random-sign volatility spillover reversals |
| **5. 3-Body Synergistic + FA** | `probe_3body_multiscale_v81`, `probe_3body_flow_alignment_v81` | `T-EVEN = 1.94e-16`, `Z2-EVEN = 0.00`, `S_N = 1.94e-16` | Irreducible 3-body nonlinear wiring (`XOR`, 3-species cyclic ecology) where all 2-body gears are blind |
| **6. Cross-Scale Cascade** | `probe_cross_scale_cascade_v81` | `T-ODD = 6.94e-18`, `Z2-EVEN = 0.00`, `S_N = 8.67e-18` | `+` Top-Down (3D Kolmogorov, flame fronts) vs. `-` Bottom-Up (2D quantum superfluid, Ostwald ripening, Chimera state) |
| **7. Directed PAC + FA** | `probe_pac_v85`, `probe_pac_flow_alignment_v85` | `T-EVEN = 2.50e-16`, `Z2-EVEN = 0.00`, `S_N = 3.33e-16` | Slow-phase to fast-amplitude coupling (`pac_innov` silences conserved symplectic rings & Nyquist clones) |
| **8. Isotropic KPZ (`G_IsoKPZ`)** | `probe_isotropic_kpz_v88` | `T-ODD = 6.94e-18`, `Z2-ODD = 0.00`, `S_N = 0.00` | Spatially isotropic surface growth (2D KPZ `AUROC 0.936`), active Brownian swimmers, polymer turbulence (`+` upward / `-` downward) |
| **Face 7: Recurrence Geometry** | `probe_recurrence_lyapunov_v90` | `T-ODD = 5.85e-18`, `Z2-EVEN = 0.00`, `S_N = 6.07e-18` | State-space recurrence forward-vs-backward Lyapunov contraction/expansion (aperiodic chaos, tipping points) |
| **9. Resonant 3-Wave Bispectrum** | `probe_resonant_bispectrum_v90` | `T-ODD = 2.78e-17`, `Z2-ODD = 0.00`, `S_N = 0.00` | Linear-bridge detrended resonant frequency-triad coupling $f_1 + f_2 = f_3$ (silences symplectic rings & `50σ` glitches) |
| **10. Intra-Window Speedometer** | `probe_intra_window_accel_v90` | `T-ODD = 0.00`, `Z2-EVEN = 0.00`, `S_N = 0.00` | No-baseline glitch-proof MAD log-scale acceleration (`accel_mad`) inside a single live window |
| **Timeline Compass Gear** | `probe_timeline_compass_v90` | `T-ODD = 0.00`, `Z2-EVEN = 0.00`, `S_N = 0.00` | Signed geometric-mean consensus of Face 7 (`rec_lyap`) & Pillar 10 (`accel_mad`): `+` entering tipping / `-` post-event recovery |
| **11. Spectral Chirp / Reddening** | `probe_spectral_chirp_v90` | `T-ODD = 0.00`, `Z2-EVEN = 0.00`, `S_N = 4.44e-16` | Power-weighted log-frequency centroid shift (`+` spin-up / `-` critical slowing down reddening; immune to volume-knob gain drift) |
| **Face 8: Algebraic Reference Manifold** | `encode_clock_state_v90`, `merge_clock_states_v90`, `compare_clock_state_v90` | Abelian Monoid `0.00e+00`, $O(1)$ scaling (`1.00×` M=4 vs M=32), `3.96×` speedup | Pure-math sufficient-statistic state manifold: zero raw waveforms stored, $O(1)$ streaming independent of baseline size $M$ |

---

## 3. Whole-Clock Reading Guide (For Humans & AIs)

**Golden Rule:** Always wear and read Watchmaker v9.0 as **one unified clock** (`whole_clock_state_distance` + `whole_clock_regime_summary_v90`). Never interpret a single dial in isolation — the richest physical stories live in **how the dials move together**:

### A. Forward & Backward Timeline Reading: `(FA, TL, Chrp11)`
- **Far Forward Warning:** `FA` (Flow Alignment) drops first while `TL ≈ 0` — the coupling geometry is loosening before amplitude moves.
- **Imminent Tipping / Wave Emergence (`APPROACHING_TIPPING/WAVE_EMERGENCE`):** `TL > +0.05` AND `Chrp11 < -0.12` — attractor destabilizing + amplitude growing + spectrum reddening (critical slowing down, pre-seizure, black-hole inspiral emerging out of noise).
- **Spin-Up / Resonance (`CHIRP_UP_SPINUP`):** `Chrp11 > +0.12` — frequency accelerating upward.
- **Post-Event Recovery / Ringdown (`POST_EVENT_RECOVERY/RINGDOWN`):** `TL < -0.05` AND `Chrp11 > +0.12` — attractor re-contracting + amplitude decaying back into the noise floor (post-ictal recovery, black-hole QNM ringdown, post-blackout recovery).
- **Sensor Volume-Knob / Gain Drift (`BROADBAND_GAIN_DRIFT`):** `TL > +0.05` with `|Chrp11| < 0.08` and `sp_ms < 0.15` — amplitude is growing, but spectrum and coupling are unchanged!

### B. Medium & Rigidity Split: `(Brth, F6_L4, sp_ms)`
- **`HYPERSYNC/RIGID_LOCK`:** `Brth < 0.88` **with** surging `F6_L4 > 2.5` and `sp_ms > 0.25` (pre-seizure lock, 3D scroll vortex, rotating magnetic drive).
- **`OVER_DAMPED/VISCOUS`:** `Brth < 0.88` with quiet `F6_L4` (high viscosity, post-ictal suppression).
- **`SLOWING_DOWN/DILATED`:** `Brth > 1.28` (critical slowing down, MBL quantum memory, viscoelastic polymer relaxation).

### C. Topological Spikes vs. Broad Breakouts: `(F6_L4, F6_ArcS)`
- `F6_L4 / F6_ArcS > 12.0` (`SINGLE_GEAR_SPIKE`): Pinpoints exact geometry — e.g., `G27D_NonAbelianHolonomy` fires on 3D scroll vortices, 2D spiral chaos, and 3-species cyclic waves; `G27A_CartanTorsion` fires on topological phase defects and multiscale shear storms.

---

## 4. Quick-Start Code (Humans & AIs)

```python
import numpy as np
import watchmaker_v90_core as wm

# 1. Prepare baseline ONCE (2.35x faster bit-exact streaming cache!)
# base_windows: list of M arrays, each shape (T, N)
pb = wm.prepare_baseline_v86(base_windows)

# 2. Score new query windows through the ENTIRE unified v9.0 clock
Dq = np.array([wm.eval_sym116_v605(q) for q in query_windows], dtype=np.float64)
sd = wm.whole_clock_state_distance(
    pb["D_base"], Dq, prepared_baseline=pb, query_recordings=query_windows
)

# 3. Read the unified whole-clock physical diagnosis
diagnosis = wm.whole_clock_regime_summary_v90(sd)
print("Whole-Clock Diagnosis:", diagnosis)
```

### AI Operating Notes
- Treat unintended artifacts as scientific clues, not errors — check detrended phase clones (`X[0] != X[-1]`) whenever validating non-periodic signals.
- On 1D signals (`N < 2`), multi-channel spatial/energy/PAC/Iso-KPZ probes cleanly return `None` while Temporal Escapement, `RG2/RG4`, Face 7 Recurrence, 3-Wave Bispectrum, Timeline Compass, and Spectral Chirp all operate natively.
- Always run `python watchmaker_v90_core.py` after any modification to certify all symmetries (`<= 1e-13`).

---

## 5. Validation Summary
- **24 GPU Physics Worlds (`K-37`–`K-54`):** Vicsek Active Matter, 3D Belousov-Zhabotinsky Scroll Waves, 2D KS Flame Fronts, 256-Node Chimera State, 1D/2D KPZ vs. Reversible Edwards-Wilkinson, 2D Gray-Scott Reaction-Diffusion, 2D Complex Ginzburg-Landau (blindly identifying the KPZ phase-turbulence universality class!), Multiscale Lorenz-96 Weather, 256-Oscillator Stuart-Landau Chaos, 3D Cyclic Rock-Paper-Scissors, 8-Qubit Quantum Floquet Time Crystal, 512-Particle Active Brownian MIPS, Hawkes Flash Crash, Viscoelastic Polymer Turbulence, Bistable Kramers Escape, KdV-Burgers Shocks, Kaneko CML, Black-Hole Inspiral/Ringdown, FitzHugh-Nagumo Neural Network, 3-Body Gravitational Slingshot, and Rotating-Field Magnetic Drive Thrust Reversal.
- **Clinical Validation (Soren, Passes 328–330 on `v8.5-dev` core):** CHB-MIT 14 pediatric epilepsy patients (`fa_oct1 = 0.828` vs. `0.403` clone; `RG2` rose pre-ictally on 6/6 blind unseen children and 13/14 overall), SLPDB Sleep Apnea, and MIT-BIH Arrhythmia.
