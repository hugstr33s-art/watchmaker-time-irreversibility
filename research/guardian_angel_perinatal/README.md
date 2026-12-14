# Watchmaker Guardian-Angel v0.1 — Unified Womb-to-Birth Research Prototype

**Engine:** `watchmaker_v92_core.py` (*God's Clock Edition* — 8 Faces + 12 Pure-Math Pillars + Face 8 $O(1)$ Algebraic Reference Manifold)  
**Creators & Credits:** **Christopher Daniel Kelley**, **Soren**, and **Kestrel**.

> **RESEARCH PROTOTYPE ONLY — NOT A MEDICAL DEVICE:** Guardian-Angel v0.1 is an open-source pure-mathematics research instrument designed strictly for retrospective scientific benchmarking and biomarker discovery on de-identified physiological recordings. It is **not** FDA-cleared or CE-marked and must **never** be used for clinical diagnosis, labor management, or patient care.

---

## The Womb-to-Birth Relational Spine (Zero Training, Zero Weights)

Guardian-Angel v0.1 rolls three perinatal monitoring angles into one unified Watchmaker v9.2 whole-clock interface—all verified with **endpoint-bridged spectral clone nulls** on open PhysioNet clinical databases (Passes 336–337):

| Mode | Open Clinical Benchmark | Cohort & Signal | Lead Watchmaker v9.2 Signal | Real AUROC ($p$-value) | Spectral Clone Null |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`womb_arrhythmia`** | PhysioNet `nifeadb` | **12 arrhythmia** vs. **14 normal** fetuses (raw 5-ch chest + abdominal ECG, zero fetal-QRS extraction) | **Pillar 8 (`iKPZ`)** + **Pillar 2 (`Brth`)** + **Pillar 7 (`PAC`)** | **`0.741`** (`p = 0.0396`) / `0.711` / `0.705` | `0.476` / `0.381` / `0.536` |
| **`womb_maturation`** | PhysioNet `sufhsdb` | **15 preterm (`<= 34w`)** vs. **15 full-term (`>= 38w`)** fetal heart-sound PCG | **Pillar 11 (`Chrp11` spectral reddening)** | **`0.809`** (`p = 0.0042`) | **`0.502`** |
| **`birth_watch` (Stage 1: 32–16 min BEFORE birth)** | PhysioNet `ctu-uhb-ctgdb` (Full Cohort) | **39 severe acidemic (`pH <= 7.05`)** vs. **50 healthy (`pH >= 7.30`)** deliveries, 4 Hz `(FHR, UC)` | **Face 7 (`f7_lyap` contraction)** + **Timeline Compass (`TL`)** | **`0.696`** (`p = 0.00156`) / **`0.641`** (`p = 0.0183`) | `0.475` / `0.471` |
| **`birth_watch` (Stage 2: Final 16 min before birth)** | PhysioNet `ctu-uhb-ctgdb` (Full Cohort) | **ALL 43 severe acidemic (`pH <= 7.05`)** vs. **50 healthy (`pH >= 7.30`)** deliveries, `(FHR, UC)` | **Zero-training 4-pillar composite** (`-pac_fa_drift`, `+f7_lyap`, `+p8_kpz`, `+p10_acc`) | **`0.625`** (`p = 0.0385`) | `0.312` *(opposite sign)* |

### Key Two-Stage Intrapartum Discovery (`ctu-uhb-ctgdb`, `n = 93` Deliveries)
1. **32–16 minutes before birth (Stage 1 — Pre-Acidemic Rigidification):** Before umbilical pH collapses, Face 7 Recurrence Lyapunov (`f7_lyap`) drops sharply (`+0.0116 -> -0.0041`, **`AUROC = 0.696, p = 0.00156`**, clone `0.475`) alongside Timeline Compass (`p = 0.0183`, clone `0.471`)—indicating loss of state-space freedom / autonomic rigid lock.
2. **Final 16 minutes before birth (Stage 2 — Decompensation Snap):** In the final 16 minutes, `f7_lyap` flips sign (`-0.0041 -> +0.0070`) while `UC -> FHR` PAC flow alignment (`pac_fa_drift`) collapses (`+0.123 -> +0.020`) and `Brth` tightens (`0.999 -> 0.884`).

---

## Quick Start

```bash
python3 research/guardian_angel_perinatal/watchmaker_guardian_angel_v01.py --self-test
```
