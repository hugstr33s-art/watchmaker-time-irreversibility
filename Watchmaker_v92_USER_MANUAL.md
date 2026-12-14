# Watchmaker v9.2 — *God's Clock Edition*
## The Complete Human & AI User Manual

**Standalone Pure-Math Engine:** `watchmaker_v92_core.py` (Python + `numpy` + `scipy` only)  
**Optional External Workbench Loupe:** `watchmakers_gear_v92.py`  
**Creators & Credits:** **Christopher Daniel Kelley**, **Soren**, and **Kestrel**.  
**Zenodo Concept DOI:** `10.5281/zenodo.25155760`

---

## Part I — For Humans: What This Clock Is and How to Understand It

### 1. The Big Idea (No PhD Required)
Imagine you are watching a short movie clip of a river, a heartbeat, a brainwave, a power grid, or a swirling storm. If someone played that movie **backward**, could you tell?

- A pendulum swinging in a vacuum, or pure random static, looks the **same** forward and backward. Physicists call that **time-reversible** (or *equilibrium*).
- A living heart, a brewing seizure, a storm building energy, a black hole spiraling into a merger, or a magnetic drive pushing plasma forward looks **completely different** forward vs. backward. Physicists call that **time-irreversible** (or *out of equilibrium*).

**Watchmaker v9.2 (*God's Clock Edition*)** is a **pure-math instrument** that measures *how*, *where*, *at what scale*, and *in which direction* time is flowing through any stream of numbers (from a single sensor up to dozens of channels) — **without any AI training, without any neural networks, without any learned weights, and without ever having seen your data before.**

Because it is **100% pure mathematics**, it obeys exact laws of nature:
- **Zero training required:** Hand it 50 seconds of a child's calm EEG or a patient's normal heartbeat, and it immediately knows what "calm" looks like for *that specific person*.
- **Zero randomness:** Run it twice on the same data and you get the exact same answer down to `0.00e+00` (every single bit identical).
- **Immune to sensor glitches:** A sudden `50σ` or `1000σ` electrode pop or sensor spike will not fool it into a false alarm.
- **Privacy-preserving by design:** Its **Face 8 Algebraic Reference Manifold** summarizes a patient's calm baseline as a pure geometric object — storing **zero raw medical waveforms**.

### 2. Why We Call It a "Clock" (And How to Read It)
A cheap alarm only has one red light: *ON* or *OFF*. It can't tell you *why* it went off, whether a crisis is **approaching** or **already fading**, or whether someone just bumped a volume knob.

Watchmaker v9.2 is built like a **grand astronomical timepiece** with **8 Faces** and **12 Pure-Math Pillars** that all turn together on the exact same data:

1. **The Golden Rule of Reading the Clock:** *Never stare at just one dial.* Always read the **whole clock**. Two very different events can move one dial the same way — it is the **combination** of dials that tells you the true physical story.
2. **Expect surprises in the places you weren't looking:** Often the most important clue shows up on a dial you didn't expect (for example, a chaotic fluid suddenly lighting up the *Isotropic Surface-Growth* dial, or a 3D vortex firing the *Non-Abelian Holonomy* gear). Treat unexpected readings as **clues**, not bugs.

### 3. Which Mode Do I Need? (30-Second Decision Matrix)

| What You Have & What You're Asking | Which Entry Point to Use | Minimum Data Needed |
| :--- | :--- | :--- |
| **A. Single dataset — "Does this signal have a real arrow of time, or is it equilibrium / noise?"** | `watchmaker_v60_core_audit(name, blocks)` or `python test_my_data.py data.csv` | `>= 4` windows, `T >= 40`, `N >= 2` (1D supported via CLI) |
| **B. Healthy baseline vs. live stream — "Is my system drifting or changing regime right now?"** | `prepare_baseline_v86(base_wins)` + `whole_clock_state_distance(..., prepared_baseline=pb)` + `whole_clock_regime_summary_v92(sd)` | Works down to **`M = 1`** baseline window (`M = 3–5` recommended); `T >= 120` unlocks Face 7 & Timeline Compass |
| **C. Long recording — "Where did the event / transition happen in this timeline?"** | `scan_event_horizon(X, win=200, step=40)` | Single continuous array `(T, N)` with `T >= 600` |
| **D. Live high-rate streaming with anchor + rolling velocity** | `encode_clock_state_v90` + `merge_clock_states_v90` + `compare_clock_state_v90` | Any stream of `(T, N)` windows; $O(1)$ per window regardless of $M$ |

### 4. Preparing Your Data Safely ($\mathcal{T}$-Even Pre-Processing Dos & Don'ts)
Watchmaker's symmetry guarantees assume **you did not inject a fake arrow of time before handing it the array**.

- **DO** shape your array as `(T, N)` — **time on axis 0 (rows), channels on axis 1 (columns)** (`float64`).
- **DO** downsample with `wm.rg_coarse_grain_teven(X, factor)` (exact $\mathcal{T}$-even block averaging).
- **DO** bridge missing samples / NaNs with `gap_clock_tools.symmetric_gap_bridge(X)` (linear endpoint bridge, $\mathcal{T}$-equivariant).
- **DO** use zero-phase `scipy.signal.filtfilt` if bandpass filtering is strictly required by your hardware.
- **NEVER** apply causal IIR/FIR filters (`lfilter`, causal EMA, one-sided moving averages) before Watchmaker — causal filters smear past into future and fabricate a fake arrow of time even on pure white noise.
- **NEVER** forward-fill (`ffill`) missing values — forward-fill creates asymmetric flat-then-jump staircases.
- **NEVER** use one-sided `np.diff` as a pre-processor; Watchmaker builds its own exact $\mathcal{T}$-antisymmetric differences internally.

### 5. Plain-English Tour of the 8 Faces & 12 Pillars

#### The Foundation: 3 Coin Faces (`ORG`, `R1`, `LOCK`) + `SLIP`
Every signal is viewed through three exact symmetry lenses:
- **`ORG` (Original):** The raw, glitch-compressed trajectory.
- **`R1` (Relational / Attention):** How each channel moves relative to its neighbors.
- **`LOCK` (Consensus):** What *both* `ORG` and `R1` agree on (filtering out noise and artifacts).
- **`SLIP`:** The difference between local and global motion.

#### The 12 Pure-Math Pillars (What Each Dial Tells You in Plain English)
| # | Pillar Name | Plain-English Meaning | Real-World Example |
| :-: | :--- | :--- | :--- |
| **1** | **Temporal Escapement + `RG2 / RG4`** | *"Is the overall arrow of time changing — both fast and zoomed-out (`RG2`, `RG4`)?"* | Pre-seizure buildup in pediatric EEG (13/14 children on `RG2`), bearing fatigue cracks. |
| **2** | **Breathing Thermometer (`Brth`)** | *"Is the medium tightening up (`< 0.88`) or slowing down / stretching out (`> 1.28`)?"* | `< 0.88` + surging rhythm = **Hypersync / Rigid Lock** (seizure); `< 0.88` + quiet = **Over-Damped / Viscous**; `> 1.28` = **Slowing Down / Memory** (critical slowing down, polymer relaxation). |
| **3** | **Dyadic Spatial Prism (`oct0/1/2`) + Flow Alignment (`FA`)** | *"Which timescale (`fast`, `mid`, `slow`) is carrying directed flow — and did the flow reverse direction (`FA: +1 -> -1`)?"* | Cardiac arrhythmia (`FA` drops `0.906`), power-grid pre-blackout warning, Magnetic Drive thrust reversal (`+0.33 -> -0.44`). |
| **4** | **Dyadic Energy Prism (`en_oct0/1/2`) + Energy Flow (`EFA`)** | *"Even if the signs flip randomly, is **energy / volatility** spilling from one channel to another?"* | Financial volatility contagion, 3D MHD dynamo turbulence. |
| **5** | **3-Body Synergistic (`tri_mid`) + `tri_fa`** | *"Are three channels locked in a nonlinear triad (`A` + `B` $\to$ `C`) that no pair of channels can see alone?"* | Scrambled 3-body XOR chaos, 3-species cyclic Rock-Paper-Scissors ecosystems. |
| **6** | **Cross-Scale Cascade (`csNL`)** | *"Is energy flowing **Top-Down** (`+`, big waves breaking into small ripples) or **Bottom-Up** (`-`, small bursts building big waves)?"* | `+` = 3D Navier-Stokes turbulence & flame fronts; `-` = 2D Quantum Superfluid, Ostwald ripening, Chimera states. |
| **7** | **Directed Phase-to-Amplitude (`PAC` + `pac_innov`)** | *"Is a slow wave steering the amplitude of fast bursts?"* | Brain Theta-Gamma coupling, sleep apnea & NICU cardiorespiratory coupling (`10/10` preterm infants). |
| **8** | **Isotropic Growth (`iKPZ`)** | *"Is the system growing/roughening irreversibly **equally in all directions** (no preferred flow direction)?"* | 2D KPZ surface growth (`AUROC 0.936`), active Brownian swimmers, sandpile avalanches, viscoelastic polymer turbulence. |
| **9** | **Resonant 3-Wave Bispectrum (`Bisp9`)** | *"Are three frequencies locked in a resonant triad ($f_1 + f_2 = f_3$)?"* | Nonlinear ocean/plasma solitons, cardiac Period-2 alternans (`+1.000`), black-hole chirp & ringdown. |
| **10** | **Intra-Window Speedometer (`Acc10`)** | *"Inside this single live window (with NO baseline!), is the amplitude accelerating or decaying?"* | Sudden tipping-point onset or post-event collapse. |
| **11** | **Spectral Chirp / Reddening (`Chrp11`)** | *"Is the frequency spinning **UP** (`+`) or reddening / slowing **DOWN** (`-`) inside this window?"* | `-` = Critical Slowing Down before a tipping point; `+` = spin-up or ringdown into noise; `≈ 0` = pure volume-knob gain drift! |
| **12** | **Sparse Non-Reciprocal Pairs (`SpNR12`)** | *"Are a few localized pairs strongly chasing each other (breaking Newton's 3rd law) inside a mostly noisy network?"* | Sparse non-reciprocal spin-glasses (`AUROC 0.879`), focal seizures in multi-channel EEG. |

#### The Two New Master Faces of v9.2
- **Face 7 — Recurrence / Attractor-Contraction Geometry (`Rec7`) + Integrated Timeline Compass (`TL`):**
  Instead of looking at fixed time lags, Face 7 watches how trajectories approach and depart when they revisit the same neighborhood in state space. Combined with `Acc10`, it forms the **Timeline Compass (`TL`)**:
  - **`TL > +0.05`:** You are **ENTERING** a transition (attractor destabilizing + amplitude growing).
  - **`TL < -0.05`:** You are **EXITING / RECOVERING** from an event (attractor re-contracting + amplitude decaying).
  - **`TL ≈ 0.00`:** You are **stationary** or **locked** on an attractor.
- **Face 8 — The Algebraic Reference Manifold (`encode_clock_state_v90`, `merge_clock_states_v90`, `compare_clock_state_v90`):**
  Replaces software caching with a **100% pure-math abelian monoid**. Any number of calm baseline windows ($M = 5$ or $M = 50,000$) merge by pure tensor addition into **one fixed-size geometric object**, giving **`0.00e+00`** bit-exactness, **`O(1)`** streaming speed independent of $M$, **`6.71×`** speedup, and **zero raw waveform storage**.

### 6. Practical "How to Read the Clock" Walkthroughs (Real Examples!)

| What You See Across the Whole Clock | What Is Actually Happening |
| :--- | :--- |
| **`FA` slipping (`+0.7 -> +0.2`), `TL ≈ 0`, `Chrp11 ≈ 0`** | **Far Forward Early Warning:** Coupling geometry is loosening long before amplitude moves (seen `700–1,100` steps before power-grid blackouts & seizures). |
| **`TL > +0.05` + `Chrp11 < -0.12` + `Brth > 1.28`** | **`APPROACHING_TIPPING/WAVE_EMERGENCE`:** Critical slowing down or a coherent wave rising out of noise — a transition is imminent! |
| **`TL < -0.05` + `Chrp11 > +0.12`** | **`POST_EVENT_RECOVERY/RINGDOWN`:** The event has passed and the system is relaxing back into the noise floor (black-hole ringdown, post-ictal recovery, Ising domain aging). |
| **`TL > +0.05` + `|Chrp11| < 0.08` + `sp_ms < 0.15`** | **`BROADBAND_GAIN_DRIFT`:** Someone turned up a sensor volume knob — amplitude grew, but spectrum and coupling did NOT change! |
| **`Brth < 0.88` + `F6_L4 > 2.5` + `sp_ms > 0.25`** | **`HYPERSYNC/RIGID_LOCK`:** Pathological rigid locking (ictal seizure, 3D scroll vortex, rotating magnetic drive). |
| **`Brth < 0.88` + quiet `F6_L4`** | **`OVER_DAMPED/VISCOUS`:** High viscosity or post-ictal suppression. |
| **`F6_L4 / F6_ArcS > 12.0` (`SINGLE_GEAR_SPIKE`)** | **Exact Geometric Signature:** `G27D_NonAbelianHolonomy` = 3D scroll / 2D spiral vortex; `G27A_CartanTorsion` = topological phase defects or shear storms. |
| **`SpNR12` spiking while `FA` / bulk `sp_ms` stay muted** | **Localized Non-Reciprocal Chase:** A handful of pairs broke Newton's 3rd law inside an otherwise quiet network (focal seizure onset, sparse spin-glass drive). |

### 7. Seven Battle-Tested Field Tips (What We Learned Across Passes 1–335)
1. **Window length `T` matters:** `T >= 40` runs the temporal escapement; **`T >= 120`** unlocks Face 7 Recurrence (`face7_rec_lyap`) and the Timeline Compass (`face7_timeline`). If `T < 100`, those two keys cleanly return `None` — always check for `None` before formatting or plotting.
2. **Baseline size `M`:** Watchmaker works down to **`M = 1`** via `whole_clock_self_scale`, but **`M = 3–5`** calm windows gives a rock-solid geodesic baseline. Above `M = 5`, Face 8's abelian monoid keeps streaming speed strictly **$O(1)$**.
3. **Trust `baseline_unsettled_warning` and `recommended_metric`:** If your baseline itself was noisy or drifting, `baseline_unsettled_warning=True` fires and `recommended_metric` automatically switches from `geodesic_deg` to `arcsinh_shift`. Don't override it blindly.
4. **Always run a phase-randomized spectral clone null:** Before celebrating a detection on a brand-new dataset, phase-randomize your signal (preserving its power spectrum, destroying phase coupling) and run it through the same clock. On non-periodic or drifting windows (`X[0] != X[-1]`), detrend with a linear endpoint bridge before FFT phase-randomizing so wrap-around jumps don't create fake high-frequency ghosts.
5. **Zoom out with `RG2` and `RG4`:** Fast-sampled physiological or turbulent streams often hide slow precursors inside high-frequency jitter. Passing `wm.rg_coarse_grain_teven(X, 2)` or `(X, 4)` through the clock uncovered pre-ictal buildup in `13/14` pediatric EEG patients.
6. **Check `SpNR12` on high-channel networks:** When only 2–3 pairs out of 20+ channels are driving a transition (focal epilepsy, sparse financial contagion, localized grid faults), global averages dilute the signal — Pillar 12 (`face7_sparse_nr`) isolates the sparse non-reciprocal chase.
7. **Look at *unexpected* dials:** When a dial you didn't anticipate lights up (`iKPZ` on fluid turbulence, `Bisp9` on cardiac alternans, `G27D_NonAbelianHolonomy` on a 3D vortex), treat it as a physical discovery rather than noise.

### 8. Troubleshooting FAQ
- **Q: Why is `face7_timeline` or `face7_rec_lyap` returning `None`?**  
  Your window length `T` is `< 100` samples. Increase window length to `T >= 120` (e.g., 5–10 seconds at 25–250 Hz) to unlock Face 7 Recurrence and the Timeline Compass.
- **Q: Why are `face6_spatial_coh`, `face6_pac`, `face6_iso_kpz`, or `face7_sparse_nr` returning `None`?**  
  Your input has `N < 2` channels (or `N < 3` for 3-body `face6_3body_multiscale`). Temporal Escapement, `RG2/RG4`, Face 7 Recurrence, Pillar 9 Bispectrum, Timeline Compass, and Pillar 11 Chirp all work natively on 1D signals.
- **Q: My spectral clone null came back `[FP!!!]` — is Watchmaker broken?**  
  Check two things: (1) did you apply a causal filter or `ffill` before cloning? (2) did you FFT-clone a drifting window (`X[0] != X[-1]`) without endpoint-bridged linear detrending? Fixing either eliminates the wrap-around artifact.
- **Q: Why did `geodesic_deg` stay noisy while `arcsinh_shift` was crisp?**  
  Your baseline was near equilibrium (tiny arrow vector, so angle has low SNR). That is exactly why `recommended_metric` automatically tells you whether to read `geodesic_deg` or `arcsinh_shift`.

---

## Part II — Quick-Start Code (Copy & Run)

### 1. Standard Whole-Clock Workflow (With Face 8 $O(1)$ Speed!)
```python
import numpy as np
import watchmaker_v92_core as wm

# base_windows: list of M calm baseline arrays, each shape (T, N)
# query_windows: list of Q new live arrays, each shape (T, N)

# Step 1: Build the Face 8 Algebraic Reference Manifold ONCE (zero raw replay!)
pb = wm.prepare_baseline_v86(base_windows, idxs=wm.SN_INV_96)

# Step 2: Score new windows through the ENTIRE unified v9.2 clock
Dq = np.array([wm.eval_sym116_v605(q) for q in query_windows], dtype=np.float64)
sd = wm.whole_clock_state_distance(
    pb["D_base"], Dq, idxs=wm.SN_INV_96, prepared_baseline=pb, query_recordings=query_windows
)

# Step 3: Read the unified whole-clock physical diagnosis
print("Baseline settled?:", not sd["baseline_unsettled_warning"], "| Auto metric:", sd["recommended_metric"])
print("Whole-Clock Diagnosis:", wm.whole_clock_regime_summary_v92(sd))
```

### 2. Dual-Manifold Live Streaming (Anchor + Rolling Velocity)
```python
# Track BOTH your calm home manifold AND a rolling recent manifold in O(1) time!
S_home = pb["S_ref"]
S_recent = wm.merge_clock_states_v90([wm.encode_clock_state_v90(w) for w in recent_windows])
S_now = wm.encode_clock_state_v90(live_window, include_temporal=False)

vs_home = wm.compare_clock_state_v90(S_home, S_now)     # Absolute drift from calm
vs_recent = wm.compare_clock_state_v90(S_recent, S_now) # Instantaneous wiring turn!
```

### 3. Self-Test Certification (Run After Any Edit)
```bash
python watchmaker_v92_core.py
```

---

## Part III — For AIs & Mathematicians: Exact Symmetry, API Contract & Guardrails

### 1. Certified Machine-Precision Symmetries (All `<= 1e-13`)
| Pillar / Face | $\mathcal{T}$ (Time-Reversal) | $\mathbb{Z}_2$ (Sign-Flip) | $S_N$ (Permutation) | Affine ($aX+b$) |
| :--- | :--- | :--- | :--- | :--- |
| **1. `Sym116 / SN_Inv_96`** | `T-ODD = 1.85e-14` | 80 even + 16 odd (0 mixed) | `5.43e-15` (`O(N) G27 = 1.65e-17`) | `3.66e-15` |
| **1b. `RG2 / RG4`** | `0.00e+00` / `2.22e-16` | Exact | Exact | Exact |
| **3. Dyadic Spatial (`oct0..2`)** | `T-EVEN = 5.55e-17` | `Z2-EVEN = 0.00e+00` | `1.67e-16` | `7.22e-16` |
| **4. Dyadic Energy (`en_oct0..2`)** | `T-EVEN = 1.67e-16` | `Z2-EVEN = 0.00e+00` | `5.55e-17` | `3.55e-15` |
| **5. 3-Body Synergistic (`tri_mid`)** | `T-EVEN = 1.94e-16` | `Z2-EVEN = 0.00e+00` | `1.94e-16` | `8.74e-16` |
| **6. Cross-Scale (`cs_nonloc_coh`)** | `T-ODD = 6.94e-18` | `Z2-EVEN = 0.00e+00` | `8.67e-18` | `1.91e-17` |
| **7. Directed PAC (`pac_innov`)** | `T-EVEN = 2.50e-16` | `Z2-EVEN = 0.00e+00` | `3.33e-16` | `8.33e-17` |
| **8. Isotropic KPZ (`iso_kpz_flux`)** | `T-ODD = 6.94e-18` | `Z2-ODD = 0.00e+00` | `0.00e+00` | `5.31e-15` |
| **Face 7 Recurrence (`rec_lyap`)** | `T-ODD = 5.85e-18` | `Z2-EVEN = 0.00e+00` | `6.07e-18` | `3.51e-17` |
| **9. 3-Wave Bispectrum (`bisp_im`)** | `T-ODD = 2.78e-17` | `Z2-ODD = 0.00e+00` | `0.00e+00` | `2.69e-14` |
| **10. Speedometer (`accel_mad`)** | `T-ODD = 0.00e+00` | `Z2-EVEN = 0.00e+00` | `0.00e+00` | `5.49e-13` |
| **Timeline Compass (`timeline_arrow`)** | `T-ODD = 0.00e+00` | `Z2-EVEN = 0.00e+00` | `0.00e+00` | `0.00e+00` |
| **11. Spectral Chirp (`spec_chirp`)** | `T-ODD = 0.00e+00` | `Z2-EVEN = 0.00e+00` | `4.44e-16` | `7.59e-14` |
| **12. Sparse Non-Recip (`sparse_nr`)** | `T-EVEN = 5.55e-17` | `Z2-EVEN = 0.00e+00` | `1.11e-16` | `2.33e-15` |
| **Face 8 Monoid (`S_ref`)** | Abelian `0.00e+00` | Exact vs. Raw `0.00e+00` | $O(1)$ (`0.98×` M=4 vs M=32) | `6.71×` speedup |

### 2. Complete Return Dictionary of `whole_clock_state_distance` (39 Keys)
- **Baseline Health & Auto-Routing (8):** `baseline_n`, `baseline_snr`, `baseline_oi_ratio`, `baseline_geo_med_deg`, `baseline_geo_max_deg`, `baseline_unsettled_warning`, `small_baseline_warning`, `recommended_metric`, `self_scaled` (9 keys).
- **Temporal Distance & Breakout (4):** `geodesic_deg`, `l4_shift`, `arcsinh_shift`, `breakout_ratio`.
- **Face 6 Sign-Locked Temporal Escapement & Breathing (7):** `face6_coh_l4`, `face6_coh_arcsinh`, `face6_coh_max`, `face6_coh_breakout_ratio`, `face6_coh_concentration`, `face6_coh_gear`, `face6_breath_bulk`.
- **Pillars 3–8 Spatial, Energy, 3-Body, Cross-Scale, PAC & Iso-KPZ (13):** `face6_spatial_coh`, `face6_spatial_innov`, `face6_flow_align`, `face6_spatial_octaves`, `face6_flow_align_octaves`, `face6_energy_octaves`, `face6_energy_flow_align`, `face6_3body_multiscale`, `face6_3body_flow_align`, `face6_cross_scale`, `face6_pac`, `face6_pac_flow_align`, `face6_iso_kpz`.
- **Face 7 & Pillars 9–12 Recurrence, Bispectrum, Accel, Timeline, Chirp & Sparse Non-Reciprocal (6):** `face7_rec_lyap`, `face7_bisp`, `face7_accel`, `face7_timeline`, `face7_chirp`, `face7_sparse_nr`.

### 3. Six Hard AI Agent Guardrails
1. **NEVER isolate a single gear** (`gear_G*`) as a standalone pass/fail detector. Always evaluate the whole clock (`whole_clock_state_distance` + `whole_clock_regime_summary_v92`, or `watchmaker_v60_core_audit` / `scan_event_horizon`).
2. **Always guard `None` on short/1D windows:** `face7_timeline` and `face7_rec_lyap` return `None` when `T < 100`; spatial, energy, 3-body, PAC, Iso-KPZ, and `face7_sparse_nr` return `None` when `N < 2` (or `N < 3` for 3-body).
3. **Always run an endpoint-bridged spectral clone null:** On non-periodic or drifting trajectories (`X[0] != X[-1]`), detrend with a linear endpoint bridge before FFT phase-randomization so wrap-around jumps don't fabricate false positives.
4. **Always check `baseline_unsettled_warning` and `recommended_metric`:** Report the auto-selected metric alongside `whole_clock_regime_summary_v92(sd)`.
5. **Keep pre-processing strictly $\mathcal{T}$-even:** Reject causal filters, `ffill`, and one-sided differences upstream of Watchmaker.
6. **Maintain clinical/regulatory honesty:** Watchmaker v9.2 is a pure-math scientific and engineering research instrument; any medical/physiological application (Night-Watch, Heart-Watch, NICU-Watch) is an open-source research prototype, never an FDA-cleared or CE-marked medical device.

### 4. End-to-End AI Verification Template (Copy & Run)
```python
#!/usr/bin/env python3
"""Minimal AI-Agent End-to-End Verification Template for Watchmaker v9.2."""
import numpy as np
from scipy.stats import mannwhitneyu
import watchmaker_v92_core as wm


def auroc(neg, pos):
    u = mannwhitneyu(pos, neg, alternative="two-sided")
    return float(u.statistic / (len(pos) * len(neg))), float(u.pvalue)


def spectral_clone_bridged(X, seed=0):
    """T-equivariant endpoint-bridged phase-randomized null surrogate."""
    rng = np.random.default_rng(seed)
    X2 = wm.ensure_2d_teven(X)
    T, N = X2.shape
    t = np.linspace(0.0, 1.0, T)[:, None]
    bridge = (1.0 - t) * X2[0:1] + t * X2[-1:]
    detr = X2 - bridge
    out = np.zeros_like(detr)
    for j in range(N):
        F = np.fft.rfft(detr[:, j])
        ph = rng.uniform(0.0, 2.0 * np.pi, size=len(F))
        ph[0] = 0.0
        if T % 2 == 0:
            ph[-1] = 0.0
        out[:, j] = np.fft.irfft(F * np.exp(1j * ph), n=T)
    return out + bridge


def verify_domain(base_wins, calm_wins, event_wins, label="MyDomain"):
    pb = wm.prepare_baseline_v86(base_wins, idxs=wm.SN_INV_96)
    D_calm = np.array([wm.eval_sym116_v605(w) for w in calm_wins], dtype=np.float64)
    D_evt = np.array([wm.eval_sym116_v605(w) for w in event_wins], dtype=np.float64)
    sd_calm = wm.whole_clock_state_distance(
        pb["D_base"], D_calm, idxs=wm.SN_INV_96, prepared_baseline=pb, query_recordings=calm_wins
    )
    sd_evt = wm.whole_clock_state_distance(
        pb["D_base"], D_evt, idxs=wm.SN_INV_96, prepared_baseline=pb, query_recordings=event_wins
    )

    print(f"=== {label} (Watchmaker v9.2) ===")
    print("  Baseline unsettled?:", sd_evt["baseline_unsettled_warning"], "| Recommended:", sd_evt["recommended_metric"])
    print("  Calm Compass       :", wm.whole_clock_regime_summary_v92(sd_calm))
    print("  Event Compass      :", wm.whole_clock_regime_summary_v92(sd_evt))
    for k in ("arcsinh_shift", "geodesic_deg", "face6_coh_arcsinh", "face6_breath_bulk", "face6_flow_align"):
        if sd_calm.get(k) is not None and sd_evt.get(k) is not None:
            au, p = auroc(sd_calm[k], sd_evt[k])
            print(f"  {k:20s}: AUROC={au:.3f} (p={p:.2e})")

    clones = [spectral_clone_bridged(w, seed=i) for i, w in enumerate(event_wins)]
    ca = wm.watchmaker_v60_core_audit(f"{label}_Clones", clones, is_control=True, verbose=False)
    print(f"  Spectral Clone Null : {ca['sn_inv_84']['verdict']} (d={ca['sn_inv_84']['d']:+.2f})")
```

---

## Part IV — Empirical Validation (40 Physics Worlds + Real Clinical Data)
- **40 GPU & Mathematical Physics Worlds (`K-13`–`K-63`):** Verified across 3D Navier-Stokes, 3D MHD Dynamo, 2D Quantum Superfluid, 4D $SU(3)$ Lattice QCD, 1D/2D KPZ vs. Reversible EW, 3D Belousov-Zhabotinsky Scroll Waves, 2D Gray-Scott Reaction-Diffusion, 2D Complex Ginzburg-Landau (blindly identifying the KPZ phase-turbulence universality class), 2D Kuramoto-Sivashinsky Flame Fronts, Multiscale Lorenz-96 Weather, 256-Node Chimera State, 256-Oscillator Stuart-Landau, 3D Cyclic Rock-Paper-Scissors, 8-Qubit Quantum Floquet Time Crystal, 512-Particle Active Brownian MIPS, Hawkes Flash Crash, Viscoelastic Polymer Turbulence, Bistable Kramers Escape, KdV-Burgers Shocks, Kaneko CML, Black-Hole Inspiral/Ringdown, FitzHugh-Nagumo Neural Network, 3-Body Gravitational Slingshot, Rotating-Field Magnetic Drive Thrust Reversal, Non-Reciprocal XY Spin-Glass, 2D SOC Sandpile Avalanches, 1D DNLS Rogue Waves, 2D Sine-Gordon Kink-Antikink, 2D Brusselator Turing-Hopf, Mackey-Glass Hyperchaos, 2D Ising Quench Aging, Rössler-Lorenz Sync, Fractional Gaussian Noise, 2D Toner-Tu Flocking, Hamiltonian Double-Pendulum Chaos, Stochastic Resonance, Cyclic Markov Chains, Josephson Junction Arrays, Cardiac Alternans, and Pomeau-Manneville Intermittency.
- **Real Human Clinical Benchmarks:**
  - **MIT-BIH Continuous Arrhythmia (14 patients, ~6.8 hrs, zero training, 50s sinus baseline):** Mean AUROC `0.833` (Blind `114`: `0.985` / `100%` Sens; Blind `205`: `0.842` / `100%` Sens; Discovery `201`: `0.964` / `100%` Spec; `119`: `0.949` / `100%` Spec; `106`: `0.939` / `97.9%` Sens).
  - **CHB-MIT Pediatric Epilepsy (14 children, Soren Pass 330):** `fa_oct1 = 0.828` vs. `0.403` clone; `RG2` rose pre-ictally on `6/6` blind unseen children (`13/14` overall).
  - **Overnight Sleep Apnea & NICU Preterm Infants (Soren Passes 331–333):** `pac_innov` dropped on `10/10` NICU preterm infants and `3/3` borderline apnea patients.
