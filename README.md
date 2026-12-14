# Watchmaker v9.0 — *God's Clock Edition*

**A pure-math, zero-training, zero-GPU instrument that listens to any time series and tells you when the underlying physics is breaking, reversing, or drifting.**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25155760.svg)](https://doi.org/10.5281/zenodo.25155760)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Created by:** Christopher Daniel Kelley, Soren, & Kestrel  
**Core Engine:** `watchmaker_v90_core.py` (100% standalone, pure `numpy` + `scipy`, 0 learned weights, 0 training data, 0 RNG)  
**Complete Manuals:** **[Human & AI Master User Manual (`Watchmaker_v90_USER_MANUAL.md`)](Watchmaker_v90_USER_MANUAL.md)** · **[Legacy v8.0 Reference (`USER_MANUAL.md`)](USER_MANUAL.md)**

---

## What Watchmaker Does (In Plain English)

If you film a wine glass shattering and play the video backward, you instantly know it's reversed. Physics has an **arrow of time**—and when a real-world system is about to fail, seize, drift, or change regimes, the shape and direction of that arrow change *before* simple averages or thresholds move.

**Watchmaker v9.0** measures that arrow of time—along with directed spatial flow, multi-scale energy cascades, 3-body nonlinear wiring, state-space recurrence contraction, 3-wave resonance, and frequency chirping—using **100% pure mathematics**:

- **Zero training data & zero learned weights:** Works out of the box on a brand-new subject, engine, battery, or neural network using as little as **1 to 5 short baseline windows**.
- **Zero GPU & laptop-fast:** Runs on any standard CPU (`~0.5–0.7 s` per 10-second multi-channel physiological window via Face 8's $O(1)$ Algebraic Reference Manifold).
- **Zero RNG (100% deterministic):** Every run is bit-exact (`0.00e+00` repeat error), with exact algebraic symmetries certified to IEEE 754 double precision ($\le 10^{-14}$).
- **Glitch- & drift-proof:** Reflection-padded FFTs, $\mathcal{T}$-equivariant linear-bridge detrending, and 3-face sign-locked `arcsinh` compression reject single-channel `50σ` sensor spikes and slow baseline wander (`X[0] != X[-1]`).

> **MANDATORY RULE — Wear the Whole Clock (Never Isolate a Single Gear):**  
> Watchmaker is engineered and certified strictly as **one integrated whole clock** (8 Faces + 11 Pure-Math Pillars + Timeline Compass + Unified Core Compass). Different failures light up different dials: sudden transitions fracture spatial flow (`FA`) and `RG2` coherence, damping/collapse shifts sub-clock breathing (`Brth`), and 3-body nonlinear wiring hides from every 2-body detector until Pillar 5 catches it. Never pull a single gear out as a standalone pass/fail detector.

---

## Which Tool Should I Run? (30-Second Guide)

| What you want to do | Command / Entry Point | What you get |
| :--- | :--- | :--- |
| **Verify the math on your own laptop (~27s)** | `python3 watchmaker_v90_core.py` | Certifies all 8 Faces, 11 Pillars, & Timeline Compass to $\le 10^{-14}$ with zero downloads. |
| **Find WHEN something broke in a CSV / NPY recording** | `python3 test_my_data.py data.csv --horizon --win 200 --step 40` | Blind Event Horizon timestamp, 6-Face Z-scores, and v9.0 Peak-Window Timeline Compass `(TL, Chrp11)`. |
| **Audit a multi-block dataset for genuine irreversibility** | `python3 test_my_data.py data.csv --block 180 --skip-header 1` | Full `SN_Inv_96` + Quad-Radar + 6-Regime Phase Compass + Pillars 6–11 summary. |
| **Monitor AI training / alignment drift (no eval labels!)** | `python3 watchmaker_ai_monitor.py --demo` (or `--csv log.csv`) | Catches Attention Collapse (at 100% acc), Silent Alignment Drift, & Sudden Forgetting via Face 8 $O(1)$ cache. |
| **Pediatric EEG pre-ictal research monitor (Night-Watch v0.3)** | `python3 research/nightwatch_pediatric/watchmaker_nightwatch_v03.py --self-test` | Zero-training 6-ch EEG streaming (`~0.70 s`/10s window, 50s baseline). *Research prototype only.* |
| **Continuous ECG arrhythmia research monitor (Heart-Watch v0.1)** | `python3 research/heartwatch_cardiac/watchmaker_heartwatch_v01.py --self-test` | Zero-training 2-lead ECG streaming (`~0.54 s`/10s window, 50s sinus baseline). *Research prototype only.* |

---

## 5-Line Python Quickstart (Humans & AI Agents)

```python
import numpy as np
import watchmaker_v90_core as wm

# 1. Anchor your healthy/calm baseline ONCE via Face 8 O(1) Algebraic Reference Manifold
#    base_windows: list of M >= 1 arrays, each shape (T, N) — e.g. T >= 120 samples, N >= 2 channels
pb = wm.prepare_baseline_v86(base_windows, idxs=wm.SN_INV_96)

# 2. Score new live or held-out query windows through the ENTIRE unified v9.0 clock
Dq = np.array([wm.eval_sym116_v605(q) for q in query_windows], dtype=np.float64)
sd = wm.whole_clock_state_distance(
    pb["D_base"], Dq, idxs=wm.SN_INV_96, prepared_baseline=pb, query_recordings=query_windows
)

# 3. Read the human & AI unified whole-clock diagnosis
print("Baseline settled?:", not sd["baseline_unsettled_warning"], "| Auto metric:", sd["recommended_metric"])
print("Unified Compass  :", wm.whole_clock_regime_summary_v90(sd))
```

### Three Golden Tips Before You Feed Your Own Data
1. **Never use causal filters or forward-fill (`ffill`) before Watchmaker:** Causal filters (`lfilter`, causal EMA, `np.diff`) inject a fake arrow of time. Use `wm.rg_coarse_grain_teven(X, factor)` for downsampling, `gap_clock_tools.symmetric_gap_bridge(X)` for NaNs, and zero-phase `filtfilt` if filtering is strictly needed.
2. **Match your window to the physics:** Keep enough sampling rate to resolve the waveform (e.g., 25–64 Hz for ECG/EEG/ABP, not 1 Hz averages) and use `T >= 120` samples per window so Face 7 Recurrence Lyapunov and the Timeline Compass (`TL`) are active.
3. **Always run a spectral-clone null check:** Phase-randomize each window's FFT (preserving exact power spectrum while erasing nonlinear time-irreversibility) to prove your signal isn't a linear spectral artifact.

See **[`Watchmaker_v90_USER_MANUAL.md`](Watchmaker_v90_USER_MANUAL.md)** for the full Human Reading Guide, field-tested recipes (rolling quiet-baseline + 2-face quorum, `RG2` multi-scale fusion, troubleshooting FAQ), and the complete AI/Autonomous Agent programmatic contract.

---

## What's New in Watchmaker v9.0 (*God's Clock Edition*)

100% backwards-compatible with all 64 public functions in `watchmaker_v80_core.py` (86 public functions total):

- **Face 8 — Algebraic Reference Manifold (`prepare_baseline_v86`, `encode_clock_state_v90`, `merge_clock_states_v90`, `compare_clock_state_v90`):** Compresses any baseline set into a pure-math abelian monoid (`0.00e+00` commutativity and exactness vs. raw), giving true $O(1)$ scaling independent of baseline size $M$, up to `6.71×` whole-clock speedup (`~3.9×` measured in Night-Watch v0.3 streaming), and zero raw baseline replay during streaming.
- **Reflection-Padded FFTs (Pillars 4, 6, 7) + $\mathcal{T}$-Equivariant Linear-Bridge Detrending (Pillar 9):** Eliminates boundary Gibbs ringing on drifting real-world windows (`X[0] != X[-1]`).
- **Pillar 8 — Isotropic KPZ (`probe_isotropic_kpz_v88`):** Spatially isotropic roughness-to-velocity flux (`T-ODD <= 6.94e-18`, `Z2-ODD = 0.00`, `S_N = 0.00`, `AUROC = 0.936` on 2D KPZ vs. reversible EW, 50σ glitch-immune).
- **Face 7 — Recurrence Lyapunov (`probe_recurrence_lyapunov_v90`) & Pillar 9 — Resonant 3-Wave Bispectrum (`probe_resonant_bispectrum_v90`):** State-space forward-vs-backward Lyapunov contraction geometry and linear-bridge-detrended 3-wave triad coupling ($f_1 + f_2 = f_3$).
- **Pillar 10 (`probe_intra_window_accel_v90`) + Timeline Compass (`probe_timeline_compass_v90`) + Pillar 11 (`probe_spectral_chirp_v90`):** Exact `0.00e+00` symmetries; `(TL, Chrp11)` separates **approaching tipping / wave emergence** (`TL > 0, Chrp11 < 0`) from **post-event recovery / ringdown** (`TL < 0, Chrp11 > 0`) and **broadband sensor gain drift** (`TL > 0, Chrp11 ≈ 0`).
- **Unified Core Compass (`whole_clock_regime_summary_v90(sd)`):** Synthesizes all 8 Faces + 11 Pillars into a single human- and AI-readable physical diagnosis right inside the core clock.

---

## Verified Real-World & Physics Benchmarks (Zero Training, Zero GPU)

> **Medical / Physiological Research Disclaimer:** Night-Watch, Heart-Watch, and all PhysioNet/clinical benchmarks below are **open-source scientific research prototypes ONLY**—they are **NOT** FDA-cleared, CE-marked, or clinically validated medical devices.

| Domain & Public Archive | Tool / Version | Verified Whole-Clock Result | Null / Control Check |
| :--- | :--- | :--- | :--- |
| **Pediatric Epilepsy (CHB-MIT, 14 kids, 9.62 calm hrs, 50s base)** | Night-Watch v0.2 / v0.3 (`v8.5-dev` & `v9.0`) | `71.4%` sens (`10/14`), `13.4 min` median lead, `0.73 FAR/hr` (56% FAR cut); `RG2` rose on `6/6` blind unseen (`13/14` total); v0.3 Face 8 runs in `~0.70 s`/win | Same-window clone null `CLEAN` (`fa_oct1 0.828 vs 0.403`) |
| **Continuous Cardiac Arrhythmia (MIT-BIH, 14 patients, ~6.8 hrs, 50s base)** | Heart-Watch v0.1 (`v9.0`) | **Mean AUROC `0.833`** (Blind `114`: `0.985`/100% Sens; Blind `205`: `0.842`/100% Sens; `201`: `0.964`/100% Spec; `119`: `0.949`/100% Spec); `~0.54 s`/win | Pass 333 `rg2_coh` `+0.118` above spectral clones (`8/8`) |
| **AI Safety & Alignment (4-Head Transformer, 6 internal telemetry ch)** | `watchmaker_ai_monitor.py` (`v9.0`) | Silent Alignment Drift `Brth = 0.938`, `geo = 0.836`; Attention Collapse (100% acc) `Brth = 0.785`; Sudden Forgetting `geo = 0.945`, `F6_coh = 0.883` | Same-window clone null `CLEAN` (`d = +0.64`) |
| **Li-Ion Battery Aging (NASA Ames `B0005/06/07/18`, blind to capacity)** | `benchmarks/prove_it_nasa_battery_v80.py` | **1.000 Pre-EOL AUROC on all 4 cells**; causal knee warning `6–19` cycles before Kneedle; `B0018 flow_align r = -0.907` | `4/4` ramp clones `CLEAN` (`Clone r = +0.005`) |
| **ICU Critical Care (PhysioNet `MIMICDB` 25 Hz `ABP + ECG`)** | `benchmarks/prove_it_mimic_icu_v80.py` | 15-min normotensive pre-crash `L4 AUROC = 0.973` (`LOSO 0.893`); `M = 1` `0.840`; `face6_breath_bulk` drop `0.694` (`3/3`) | `0` clone FP (`MISS +0.49`) |
| **Volcanic Precursor (IRIS Kilauea 2018 `HV.BYL`, 3-comp Steim-2)** | `benchmarks/prove_it_kilauea_v80.py` | `G27D` Horizon `Z = 25.91`; spatial escapement peaks `10.7 min` before M5.0 rupture (bit-exact `2,559/2,559` records) | Clone null `CLEAN` |
| **LIGO Blind BBH Mergers (GWTC-1/2.1/3, 20 real H1+L1 mergers)** | `reproduce_ligo_blind_20.py` | `G38` `11/20` Rank `#1` (`p = 3.95e-13`), `15/20` Top-3; localizes `GW191109` `#1` right through an L1 glitch | `0/80` off-source & `+5.0 s` null FP |
| **Aerospace, Fusion & Grid (`C-MAPSS`, `FAIR-MAST`, `pmuBAGE`, USGS)** | `v6.0.4–v6.0.7` | C-MAPSS `605/609 (99.34%)` pre-failure; MAST pre-quench `0.822`; PMU `0.948`; USGS `CMO` G5 storm `16.96σ` | `0` spectral-clone FP across all 4 archives |
| **Sister Physics & Math Repos (Second-Look v9.0 Audits)** | `turbulence-cascade-invariants`, `yang-mills-lattice-invariants`, `neumann-weil-lift` | 3D SGS 3-wave bispectrum fidelity (`GI-Vreman-SVS-Boost` `-0.408` vs DNS `-0.334`); 4D `SU(3)` critical slowing down peak at $\beta_c = 5.70$ (`Brth = 1.74`); Sato-Tate & PNT-unfolded prime gaps verified `EQUILIBRIUM` | All reversible & detailed-balance controls `CLEAN` |

---

## Repository Layout

| Path | Role |
| :--- | :--- |
| **`watchmaker_v90_core.py`** | **Current Core — Watchmaker v9.0 (*God's Clock Edition*):** 8 Faces, 11 Pure-Math Pillars, Timeline Compass, Face 8 $O(1)$ Algebraic Reference Manifold, and Unified Core Compass (86 public functions; 100% drop-in compatible with `v8.0`–`v6.0`). |
| **`Watchmaker_v90_USER_MANUAL.md`** | **Complete Human & AI Master Manual (v9.0):** Plain-English intuition, $\mathcal{T}$-even data prep, field-tested tips, reading guide, troubleshooting FAQ, and full AI/Agent programmatic contract. |
| **`watchmaker_ai_monitor.py`** | Zero-training AI training & alignment drift monitor (v9.0 + Face 8 $O(1)$ cache + built-in 4-Head Transformer `--demo`). |
| **`test_my_data.py`** | One-command CLI runner for whole-clock multi-block audits and `--horizon` scans on any CSV/TSV/NPY file. |
| **`research/nightwatch_pediatric/`** | **Night-Watch v0.3** (`watchmaker_nightwatch_v03.py`, v9.0 + Face 8 `~3.9×` faster) & preserved Pass 330 **v0.2** (`watchmaker_nightwatch_v02.py`, `Pass330_14Child_Validation_Report.html`). |
| **`research/heartwatch_cardiac/`** | **Heart-Watch v0.1** (`watchmaker_heartwatch_v01.py`, `README.md`) — zero-training continuous 2-lead ECG arrhythmia research monitor on Watchmaker v9.0. |
| **`benchmarks/`** | One-command public-archive self-proof scripts (`prove_it_chbmit_v80.py`, `prove_it_kilauea_v80.py`, `prove_it_mimic_icu_v80.py`, `prove_it_nasa_battery_v80.py`, and `track_e_real_world_frontiers/`). |
| **`gap_clock_tools.py`**, **`kestrel_escapement_pruner.py`** | Strictly $\mathcal{T}$-even symmetric gap bridging (`symmetric_gap_bridge`) and whole-clock `M = 1` compute-saving pruner (`4.5×–20×` simulation speedup). |
| **`reproduce_ligo_blind_20.py`**, **`reproduce_physionet_hearts.py`**, **`real_ligo_gwosc_horizon_demo.py`** | Reproducible LIGO GWTC-1/2.1/3 and 123-subject PhysioNet cardiac irreversibility benchmarks. |
| **`watchmaker_v80_core.py`** (and `v70`, `v60`, `v53`, `v52`) | Preserved published baselines retained untouched for exact Zenodo reproducibility. |
| **`CITATION.cff`**, **`LICENSE`**, **`requirements.txt`** | Citation metadata (`v9.0.0`, Zenodo Concept DOI `10.5281/zenodo.25155760`), MIT License, and minimal CPU-only deps (`numpy`, `scipy`). |

---

## Sister Invariant-Pillar Repositories (All v9.0 Second-Look Audited)
- **[`turbulence-cascade-invariants`](https://github.com/hugstr33s-art/turbulence-cascade-invariants)** (`10.5281/zenodo.25108947`) — 3D Navier-Stokes SGS closures & `audits/watchmaker_v90_sgs_second_look_audit.py`
- **[`yang-mills-lattice-invariants`](https://github.com/hugstr33s-art/yang-mills-lattice-invariants)** (`10.5281/zenodo.25108949`) — 4D `SU(3)` lattice gauge invariants & `audits/watchmaker_v90_mc_second_look_audit.py`
- **[`neumann-weil-lift`](https://github.com/hugstr33s-art/neumann-weil-lift)** (`10.5281/zenodo.25108871`) — Arithmetic spectral invariants & `audits/watchmaker_v90_unfolding_second_look_audit.py`

## License & Citation
MIT License — see [`LICENSE`](LICENSE). If you use Watchmaker v9.0 in research or engineering, please cite via [`CITATION.cff`](CITATION.cff) (Zenodo Concept DOI `10.5281/zenodo.25155760`).
