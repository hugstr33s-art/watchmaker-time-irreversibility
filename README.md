# Watchmaker v9.2 — *God's Clock Edition*

**A 100% pure-math, zero-training, zero-RNG instrument for measuring time-irreversibility, regime transitions, and physical flow across any multivariate or 1D time series.**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25155760.svg)](https://doi.org/10.5281/zenodo.25155760)

> **What does Watchmaker actually do (in plain English)?**  
> Imagine watching a movie clip of a heartbeat, a child's brainwaves, a turbulent fluid, a power grid, or an AI model's hidden activations — and then playing it **backward**. Pure noise and equilibrium look the same backward as forward; living, driven, or destabilizing systems do not. Watchmaker measures *how*, *where*, *at what scale*, and *in which direction* that hidden arrow of time is moving across **8 Faces and 12 Pure-Math Pillars** — with **zero training data, zero neural weights, zero randomness, `50σ` glitch immunity, and zero raw waveform storage**.

**Creators & Credits:** **Christopher Daniel Kelley**, **Soren**, and **Kestrel**.  
**Full Guide (Humans + AI Agents):** Read **[`Watchmaker_v92_USER_MANUAL.md`](Watchmaker_v92_USER_MANUAL.md)** for the complete plain-English tour, field tips, 39-key API contract, and copy-paste verification pipeline.
**Repository map:** See **[`REPOSITORY_MAP.md`](REPOSITORY_MAP.md)** for current engine files, compatibility modules, research tools, benchmarks, and legacy versions.

**Companion Repositories (Start Here for Compiled v2.3 & Clinical-Research Monitors):**
- **[Chronostic Astrarium v4 — Helic Edition (`4.0.0rc1`, 4,032 Clocks)](https://github.com/hugstr33s-art/chronostic-astrarium-v4)** — Coupled tetrahedral 4,032-clock Linux CPU release (`helic-field-2`) built directly on unmodified Astrarium v2.3.0 and Watchmaker v9.2.
- **[Chronostic Astrarium v2.3 (Public Compiled Binaries)](https://github.com/hugstr33s-art/chronostic-astrarium-v2)** — Fast, ready-to-run 84-clock 7-Sphere engine for Linux & Windows (cleanly separated from legacy v1).
- **[Guardian-Angel v1.1.0 Research Suite](https://github.com/hugstr33s-art/guardian-angel)** — Dedicated biomedical research focus build of Astrarium v2.3.0 (2-Tier Meta-Supervisor, Perinatal/NICU, Night-Watch, Heart-Watch, Breath-Watch, Sepsis-Watch) plus open-source Watchmaker v9.2 subtools *(research prototypes only, not medical devices)*.

---

## Which Tool Should I Run? (30-Second Router)

| Goal | Command |
| :--- | :--- |
| **Verify exact machine-precision symmetries (~26 s)** | `python watchmaker_v92_core.py` |
| **Test your own CSV / NPY / TXT time series** | `python test_my_data.py your_data.csv` |
| **Pediatric Epilepsy EEG Monitor (Research Prototype)** | `python research/nightwatch_pediatric/watchmaker_nightwatch_v03.py --self-test` |
| **Continuous Cardiac Arrhythmia Monitor (Research Prototype)** | `python research/heartwatch_cardiac/watchmaker_heartwatch_v01.py --self-test` |
| **Guardian-Angel Perinatal Womb-to-Birth Monitor (Research Prototype)** | `python research/guardian_angel_perinatal/watchmaker_guardian_angel_v04.py --self-test` |
| **AI Model / Activation Drift Monitor** | `python watchmaker_ai_monitor.py --demo` |

Only `numpy` and `scipy` are required (`pip install numpy scipy`).

---

## 5-Line Python Quickstart (v9.2 + Face 8 $O(1)$ Baseline)

```python
import numpy as np
import watchmaker_v92_core as wm

# 1. Anchor your healthy/calm baseline ONCE via Face 8 O(1) Algebraic Reference Manifold
#    base_windows: list of M >= 1 arrays, each shape (T, N) — e.g. T >= 120 samples, N >= 2 channels
pb = wm.prepare_baseline_v86(base_windows, idxs=wm.SN_INV_96)

# 2. Score new live or held-out query windows through the ENTIRE unified v9.2 clock
Dq = np.array([wm.eval_sym116_v605(q) for q in query_windows], dtype=np.float64)
sd = wm.whole_clock_state_distance(
    pb["D_base"], Dq, idxs=wm.SN_INV_96, prepared_baseline=pb, query_recordings=query_windows
)

# 3. Read the human & AI unified whole-clock diagnosis (8 Faces + 12 Pillars)
print("Baseline settled?:", not sd["baseline_unsettled_warning"], "| Auto metric:", sd["recommended_metric"])
print("Unified Compass  :", wm.whole_clock_regime_summary_v92(sd))
```

### Three Golden Tips Before You Feed Your Own Data
1. **Never use causal filters or forward-fill (`ffill`) before Watchmaker:** Causal filters (`lfilter`, causal EMA, `np.diff`) inject a fake arrow of time. Use `wm.rg_coarse_grain_teven(X, factor)` for downsampling, `gap_clock_tools.symmetric_gap_bridge(X)` for NaNs, and zero-phase `filtfilt` if filtering is strictly needed.
2. **Always read the whole clock — never isolate one gear:** `whole_clock_regime_summary_v92(sd)` combines all 8 Faces and 12 Pillars so `(FA, TL, Chrp11)` distinguishes approaching tipping (`TL > 0, Chrp11 < 0`), post-event ringdown (`TL < 0, Chrp11 > 0`), and volume-knob gain drift (`TL > 0, Chrp11 ≈ 0`), while `SpNR12` catches sparse localized pair-chasing (e.g., focal seizures).
3. **Always verify with an endpoint-bridged spectral clone null:** Phase-randomize your detrended signal and confirm the clock returns `[CLEAN]` — full copy-paste template in [`Watchmaker_v92_USER_MANUAL.md`](Watchmaker_v92_USER_MANUAL.md).

---

## What's New in v9.2 — *God's Clock Edition*
- **Pillar 12 — Sparse Non-Reciprocal Pairs (`probe_sparse_nonrecip_v91` / `SpNR12`):** Isolates a few localized pairs strongly chasing each other (breaking Newton's 3rd law) inside a mostly noisy network (`T-EVEN = 2.50e-16`, `Z2-EVEN = 0.00e+00`, `S_N-INV = 2.22e-16`, `AUROC = 0.879` on sparse non-reciprocal spin-glasses; built for focal seizures & localized drive).
- **Unified Core Compass (`whole_clock_regime_summary_v92(sd)`):** Synthesizes all **8 Faces + 12 Pillars** into one human/AI physical regime readout.
- **Face 8 — Algebraic Reference Manifold (`encode_clock_state_v90`, `merge_clock_states_v90`, `compare_clock_state_v90`):** Pure-math abelian monoid (`0.00e+00` commutativity, `0.00e+00` exactness vs. raw, true $O(1)$ scaling independent of baseline size $M$, `6.71×` speedup, **zero raw waveforms stored**).
- **Face 7 Recurrence + Timeline Compass (`TL`) + Pillars 8–11 (`iKPZ`, `Bisp9`, `Acc10`, `Chrp11`):** Reflection-padded FFTs + $\mathcal{T}$-equivariant linear-bridge detrending eliminate boundary Gibbs ringing on drifting continuous streams (`X[0] != X[-1]`).
- **100% Backwards-Compatible:** All 102 v9.0 public symbols (and all 64 v8.0 functions) remain intact (`watchmaker_v92_core.py` exports 104 public symbols).

---

## Verified Real-World & Physics Benchmarks (Zero Training)

| Domain / Dataset | Setup | Key Verified Result |
| :--- | :--- | :--- |
| **40 GPU & Math Physics Worlds (`K-13`–`K-63`)** | Navier-Stokes, MHD, QCD, KPZ, BZ Scrolls, Black-Hole Ringdown, Spin-Glass, etc. | `<= 1e-13` exact symmetries; `AUROC 0.936` on 2D KPZ vs. EW; `0.879` on Sparse Non-Recip Spin-Glass |
| **MIT-BIH Continuous Arrhythmia** | 14 patients (~6.8 hrs), 50s sinus baseline, zero training | Mean AUROC `0.833` (Blind 114: `0.985` / 100% Sens; Blind 205: `0.842` / 100% Sens; 201: `0.964` / 100% Spec) |
| **CHB-MIT Pediatric Epilepsy EEG** | 14 children (`RG2` + dyadic spatial `fa_oct1`) | `fa_oct1 = 0.828` vs. `0.403` clone; `RG2` rose pre-ictally on `6/6` blind children (`13/14` overall) |
| **NICU Preterm Infants & Sleep Apnea** | Directed PAC (`pac_innov`) | Dropped on `10/10` NICU preterm infants and `3/3` borderline apnea patients |
| **Guardian-Angel Perinatal (CTU-UHB / NIFEADB / NICU)** | 89 full-length deliveries + 26 fetal ECGs, zero training | Birth-Watch 2-Stage **`AUROC 0.750 (p=5.65e-05)`** vs. Clone `0.448` (beats FHR Std `0.685`; 32–16 min metabolic lead `0.740`); fetal arrhythmia 8-win `iKPZ 0.747 (p=0.0349)` vs. `K=5` clone `0.529 ± 0.092`; Helsinki 19-ch NICU EDF EEG seizures (`n=32` full cohort, Pass 340B) Face 6 `spatial_coh 0.782 (p=3.46e-05, 23/32 paired Wilcoxon p=2.70e-05)` vs. clone `0.521` (`p=0.770`) |

---

## Repository Layout

- **`watchmaker_v92_core.py`** — Current standalone v9.2 *God's Clock Edition* pure-math engine (8 Faces + 12 Pillars).
- **`Watchmaker_v92_USER_MANUAL.md`** — Complete Human & AI User Manual (plain-English guide, field tips, 39-key API, guardrails, verification template).
- **`test_my_data.py`** — Zero-code CLI to run Watchmaker v9.2 on any `.csv`, `.npy`, or `.txt` file.
- **`watchmaker_ai_monitor.py`** — AI model / latent-stream drift & regime monitor powered by v9.2 + Face 8.
- **`research/nightwatch_pediatric/`** — `watchmaker_nightwatch_v03.py` (pediatric EEG seizure-watch research prototype).
- **`research/heartwatch_cardiac/`** — `watchmaker_heartwatch_v01.py` (continuous ECG arrhythmia research prototype).
- **`research/guardian_angel_perinatal/`** — `watchmaker_guardian_angel_v03.py`, `reproduce_guardian_angel_benchmarks.py` (one-command PhysioNet & Zenodo reproduction), and `generate_trajectory_report.py` (interactive HTML trajectory explorer).
- **`gap_clock_tools.py`** — $\mathcal{T}$-equivariant symmetric gap bridging for missing timestamps / NaNs.
- **`watchmaker_v90_core.py` / `Watchmaker_v90_USER_MANUAL.md` / `watchmaker_v80_core.py` / `USER_MANUAL.md`** — Preserved v9.0 & v8.0 releases for exact reproducibility.


## Clean Repository Layout

- **Root (Active Engine):** `watchmaker_v92_core.py` (current v9.2.0 God's Clock engine + required core dependencies `watchmaker_v60_core.py`, `watchmaker_v52_core.py`, `gap_clock_tools.py`), `Watchmaker_v92_USER_MANUAL.md`, `test_my_data.py`, `watchmaker_ai_monitor.py`, `kestrel_escapement_pruner.py`.
- **`research/guardian_angel_perinatal/`:** `watchmaker_guardian_angel_v04.py` (latest — adds Pass 343 unclamped Pillar 7 PAC + 5-lobe anatomical 10-20 cortical decomposition), `watchmaker_guardian_angel_v03.py`, `reproduce_guardian_angel_benchmarks.py`, `generate_trajectory_report.py`, and `legacy/` (`v01`, `v02`).
- **`research/nightwatch_pediatric/`:** `watchmaker_nightwatch_v03.py`, `Pass330_14Child_Validation_Report.html`, and `legacy/` (`v02`, `watchmaker_v85_dev.py`).
- **`research/heartwatch_cardiac/`:** `watchmaker_heartwatch_v01.py`.
- **`benchmarks/`:** Real-world validation scripts, `track_e_real_world_frontiers/`, and `demos/` (LIGO GWOSC & PhysioNet heart demos).
- **`legacy/` & `docs/legacy/`:** Preserved earlier core versions (`v53`, `v70`, `v80`, `v90`) and historical manuals for exact reproducibility.

## Cross-Repo Pure-Math Research Suite

| Repository | Focus | Zenodo Concept DOI |
| :--- | :--- | :--- |
| [`watchmaker-time-irreversibility`](https://github.com/hugstr33s-art/watchmaker-time-irreversibility) | Watchmaker v9.2.0 (8 Faces + 12 Pillars) + Night-Watch, Heart-Watch & Guardian-Angel v0.3 | [`10.5281/zenodo.25155760`](https://doi.org/10.5281/zenodo.25155760) |
| [`turbulence-cascade-invariants`](https://github.com/hugstr33s-art/turbulence-cascade-invariants) | 3D Navier-Stokes LES SGS closures (`GI-Vreman-SVS`, Canonical Cartesian Split) & Operator Senses | [`10.5281/zenodo.25108947`](https://doi.org/10.5281/zenodo.25108947) |
| [`yang-mills-lattice-invariants`](https://github.com/hugstr33s-art/yang-mills-lattice-invariants) | 3D/4D $SU(N)$ Lattice Yang-Mills Monte Carlo suite, complex mobility hysteresis & Operator Senses | [`10.5281/zenodo.25108949`](https://doi.org/10.5281/zenodo.25108949) |
| [`neumann-weil-lift`](https://github.com/hugstr33s-art/neumann-weil-lift) | Neumann-Weil explicit-formula spectral lift, BSD ranks & Quantum Phase Compass | [`10.5281/zenodo.25108871`](https://doi.org/10.5281/zenodo.25108871) |

---

## Mandatory Scientific & Medical Boundaries
- **Whole-Clock Operation Only:** Watchmaker functions strictly as one unified clock (8 Faces + 12 Pillars). Do not extract or evaluate individual gears in isolation.
- **Research Prototypes Only:** Watchmaker and its physiological monitors (Night-Watch, Heart-Watch, Guardian-Angel / NICU-Watch) are **open-source mathematical research instruments**, not FDA-cleared or CE-marked medical devices, and must never be used for clinical diagnosis or patient care without formal clinical validation and regulatory approval.

### Companion Update — Chronostic Astrarium v4 — Helic Edition (`4.0.0rc1`)
Watchmaker v9.2.0 (`12` clocks) → Astrarium v2.3.0 (`84` clocks) now nests cleanly inside **[Chronostic Astrarium v4 — Helic Edition](https://github.com/hugstr33s-art/chronostic-astrarium-v4)** (`4,032` coupled tetrahedral clocks; `9,072` clocks in the Guardian-Angel `12 + 1` regular grouping), verified live on Linux CPU across PhysioNet BIDMC ICU and industrial SKAB fault benchmarks.
