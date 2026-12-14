# Watchmaker Guardian-Angel v0.2 — Zero-Training Womb-to-Birth Research Prototype

**Engine:** `watchmaker_v92_core.py` (*God's Clock Edition* — 8 Faces + 12 Pure-Math Pillars + Face 8 $O(1)$ Algebraic Reference Manifold)  
**Creators & Credits:** **Christopher Daniel Kelley**, **Soren**, and **Kestrel**.  
**Zenodo Concept DOI:** `10.5281/zenodo.25155760`

> **RESEARCH PROTOTYPE ONLY — NOT A MEDICAL DEVICE:** Guardian-Angel v0.2 is an open-source pure-mathematics research instrument designed strictly for retrospective scientific benchmarking and biomarker discovery on de-identified physiological recordings. It is **not** FDA-cleared or CE-marked and must **never** be used for clinical diagnosis, labor management, or patient care without formal clinical validation and regulatory clearance.

---

## Why This Matters to Perinatal & NICU Researchers
Standard intrapartum CTG and fetal monitoring rely heavily on visual pattern reading or black-box models trained on site-specific cohorts. **Guardian-Angel v0.2** takes a completely orthogonal approach: **100% pure-math time-irreversibility** (zero training data, zero learned weights, zero randomness, `50σ` spike immunity, and zero raw patient waveforms stored in its Face 8 baseline manifold). Every patient is anchored to **their own** calm/early-labor baseline, and every claim is falsification-tested against **endpoint-bridged phase-randomized spectral clones** (preserving linear power spectra and drift while destroying nonlinear time-asymmetry).

---

## Verified Clone-Null-Proofed Clinical Benchmarks (Passes 331–338)

| Perinatal Stage & Mode | Open PhysioNet Benchmark | Cohort & Signal | Lead Watchmaker v9.2 Signal | Real AUROC ($p$-value) | Spectral Clone Null |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Birth-Watch (Intrapartum Acidemia)** | `ctu-uhb-ctgdb` (Chudáček et al., 2014) | **ALL 39 full-length severe acidemic** (`pH <= 7.05`; **15 strict metabolic** `pH <= 7.05 & BDecf >= 12`) vs. **50 healthy** (`pH >= 7.30`), 4 Hz `(FHR, UC)` | **Zero-Training Two-Stage Index** (Stage 1 `32–16 min` pre-birth `f7_lead`/`tl_lead` + Stage 2 `f7_snap`/`pac_fa`/`Brth`) | **`0.750`** (`p = 5.65e-05`) / **Metabolic `0.730`** (`p = 0.0074`) | **`0.448`** *(beats classic FHR Mean `0.607` & FHR Std `0.685` [clone `0.614`])* |
| **1b. Birth-Watch Stage 1 Early Warning (`32–16 min` BEFORE birth)** | `ctu-uhb-ctgdb` | Same `n = 89` cohort, strictly `32–16 min` before delivery | **Face 7 (`f7_lead` attractor contraction)** + **Stage 1 $\to$ 2 Snap (`f7_snap`)** | **`0.696`** (`p = 0.00156`; **Metabolic `0.740`**) / Snap **`0.678`** (`p = 0.0042`; **Metabolic `0.719`**) | `0.525` / `0.475` |
| **2. Womb-Arrhythmia (In-Utero Fetal ECG)** | `nifeadb` (Behar et al., 2019) | **All 12 arrhythmia (`ARR`)** vs. **14 normal (`NR`)** fetuses, raw 5-ch chest + abdominal ECG *(zero fetal-QRS extraction!)* | **Pillar 8 (`iKPZ`)** + **Pillar 2 (`Brth`)** + **Pillar 7 (`PAC`)** | **`0.741`** (`p = 0.0396`) / `0.711` / `0.705` | `0.476` / `0.381` / `0.536` |
| **3. NICU-Watch (Newborn Preterm & Apnea)** | Preterm NICU / Sleep Apnea (Passes 331–333) | Cardiorespiratory streams | **Pillar 7 (`pac_innov`)** | Dropped on **`10/10` preterm NICU infants** & **`3/3` borderline apnea patients** | Verified against phase clones |

### Honest Null Audit Note (SUFHSDB Fetal PCG, Pass 338B)
On all `n = 108` mapped fetal heart-sound WAVs (`26–41w`, PhysioNet `sufhsdb`), Pillar 11 (`Chrp11`) separated preterm (`<= 34w`, `n = 23`) from full-term (`>= 38w`, `n = 59`) at `AUROC = 0.695 (p = 0.0064)`, **but** endpoint-bridged spectral clones achieved `0.681`—indicating that this specific acoustic maturation shift is driven primarily by linear spectral/envelope differences rather than nonlinear time-irreversibility. We report this transparently and keep Guardian-Angel v0.2 focused on the three clone-null-proofed nonlinear benchmarks above.

---

## Quick Start for Researchers

```bash
# 1. Verify all three modes + 50-sigma spike immunity (~1 sec)
python3 research/guardian_angel_perinatal/watchmaker_guardian_angel_v02.py --self-test

# 2. Run on your own (FHR, UC) CSV or NPY recording with built-in spectral clone null check
python3 research/guardian_angel_perinatal/watchmaker_guardian_angel_v02.py \
    --input your_ctg_4hz.csv --mode birth_watch --fs 4 --verify-null
```
