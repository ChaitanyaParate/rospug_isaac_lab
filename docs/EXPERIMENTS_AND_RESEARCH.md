# Experiments, Benchmarks, and Research Summary

Detailed empirical results across the Stage 1 omnidirectional controller, the Phase 2 sim-to-real latency/observer study, and Stage 1/Stage 2B hardware validation.

---

## 1. Phase 2 Sim-to-Real Factorial Matrix (`N = 4` Seeds × 4 Arms)

Trained across `4,096` parallel environments in Isaac Lab (`seeds = 42, 101, 2026, 31415`; ~2 hours per run, ~32 hours total, 16/16 converged with zero failures). All arms enforce `observer_receives_delayed_target = False`.

### Aggregate Simulation Metrics (Mean ± SD over 4 Seeds)

| Arm | Condition | Plant Delay | Software Observer | Total Reward | Forward Track ($v_x$) | Straight Yaw Rate (rad/s) | Yaw P90 Rate (rad/s) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Arm 1** | Nominal Baseline | $\mathcal{U}[16.5, 40.0]\text{ ms}$ | Nominal 40 ms 1st-order | $907.94 \pm 19.83$ | $4.701 \pm 0.079$ | $0.2299 \pm 0.0058$ | $0.4224 \pm 0.0075$ |
| **Arm 3** | Matched Plant Delay | Fixed `50 ms` | Nominal 40 ms 1st-order | $874.86 \pm 40.02$ | $4.736 \pm 0.125$ | $0.2210 \pm 0.0089$ | $0.4278 \pm 0.0055$ |
| **Arm 4** | **Fully Matched Treatment** | Fixed `50 ms` | Calibrated 2nd-order ($\omega_n=22.492, \zeta=0.889$) | $\mathbf{902.79 \pm 26.27}$ | $\mathbf{4.756 \pm 0.122}$ | **$\mathbf{0.2083 \pm 0.0130}$ (-9.4%)** | **$\mathbf{0.4108 \pm 0.0076}$** |
| **Arm 5** | Broad Delay DR | $\mathcal{U}[20.0, 80.0]\text{ ms}$ | Nominal 40 ms 1st-order | $846.42 \pm 9.77$ | $4.710 \pm 0.097$ | $0.2333 \pm 0.0106$ | $0.4254 \pm 0.0050$ |

<details>
<summary>All 16 Individual Training Runs (Seeds 42, 101, 2026, 31415)</summary>

| # | Arm | Seed | Duration | Final Reward | Speed $v_x$ | Foot Drag | Yaw Penalty |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | Arm 1 | 42 | 2:00:00 | 926.3 | 0.187 m/s | -0.908 | -0.991 |
| 2 | Arm 3 | 42 | 2:04:08 | 805.6 | 0.184 m/s | -0.935 | -0.976 |
| 3 | Arm 4 | 42 | 2:04:08 | 906.3 | 0.187 m/s | -0.915 | -1.008 |
| 4 | Arm 5 | 42 | 2:01:48 | 845.6 | 0.186 m/s | -0.918 | -1.032 |
| 5 | Arm 1 | 101 | 2:00:27 | 920.3 | 0.187 m/s | -0.913 | -1.040 |
| 6 | Arm 3 | 101 | 1:59:28 | 894.9 | 0.187 m/s | -0.901 | -0.995 |
| 7 | Arm 4 | 101 | 1:59:58 | **929.9** | **0.188 m/s** | **-0.888** | **-0.849** |
| 8 | Arm 5 | 101 | 2:00:34 | 861.9 | 0.186 m/s | -0.934 | -1.087 |
| 9 | Arm 1 | 2026 | 2:01:31 | 875.1 | 0.186 m/s | -0.913 | -1.050 |
| 10 | Arm 3 | 2026 | 2:02:04 | 900.6 | 0.187 m/s | -0.922 | -1.058 |
| 11 | Arm 4 | 2026 | 2:06:18 | 915.2 | 0.187 m/s | -0.923 | -0.927 |
| 12 | Arm 5 | 2026 | 2:01:13 | 843.2 | 0.186 m/s | -0.942 | -1.100 |
| 13 | Arm 1 | 31415 | 2:01:07 | 910.1 | 0.187 m/s | -0.912 | -1.058 |
| 14 | Arm 3 | 31415 | 2:01:21 | 898.3 | 0.187 m/s | -0.914 | -0.949 |
| 15 | Arm 4 | 31415 | 2:02:38 | 859.7 | 0.187 m/s | -0.922 | -0.966 |
| 16 | Arm 5 | 31415 | 2:00:42 | 835.0 | 0.185 m/s | -0.915 | -0.980 |

</details>

---

## 2. Benchtop Observer Evaluation & Physical Runway Paradox

### Immediate-Poll Benchtop MAE (Held-Out Profiles, 20 Hz)
Evaluated across five held-out profiles per calf (`0.5–3.0 Hz` waves and gait replay) when the test script polls `q_meas` immediately (`+14 ms`) after sending $u_k$:

| Calf Joint | Nominal 40 ms MAE | Per-Calf 2nd-Order MAE | Shared 2nd-Order ($\omega_n=22.492$) MAE | Reduction vs. Nominal |
| :--- | :---: | :---: | :---: | :---: |
| **FL** (ID 6) | $1.851^\circ$ | $0.907^\circ$ | $0.915^\circ$ | **50.6%** |
| **FR** (ID 3) | $1.850^\circ$ | $0.719^\circ$ | $0.702^\circ$ | **62.1%** |
| **BL** (ID 12) | $1.922^\circ$ | $0.916^\circ$ | $0.921^\circ$ | **52.1%** |
| **BR** (ID 9, outlier) | $2.447^\circ$ | $0.804^\circ$ | $1.197^\circ$ | **51.1%** |

### Why Benchtop Gains Did Not Transfer to 36 Runway Trials (`N = 4` Seeds)
Across `36` physical 20 s walks (`Arms 1, 3, 4` × `4` seeds × `3` reps @ `0.20 m/s`), every run achieved **100% survival**, but no body metric showed a statistically significant controller improvement (`p = 0.083–0.846`):
1. **Bench-to-Deploy Phase Trap:** During walking, `obs[12:36]` at tick `k` reads the observer updated from `u[k-1]` — `50 ms` after dispatch, not `+14 ms`. Re-scoring 40 Hz traces at the true `+50 ms` deployment instant shows an unshifted 2nd-order filter fitted to immediate bench polls double-counts the 50 ms tick, letting the nominal 40 ms filter beat it in air on `FL`, `FR`, and `BL` (while all differences `<= 0.39°` sit inside `3°–5°` four-bar linkage play).
2. **Rear Safety Clamp Pinning:** Post-hoc command audits over 12,240 active steps revealed tight 35-PWM rear knee limits pinning `BR`/`BL` on **84.0%–85.5%** of ticks, compressing `-29.3%` policy smoothing (`||Δa||`) down to only `-1.1%` in post-clamp `|ΔPWM|`.
3. **Between-Seed Variance & ABBA Follow-Up:** Between-seed heading drift spread (`σ_between ∈ [9.6°, 18.4°]`) ran `1.4–3.0×` wider than within-seed repeatability (`σ_within ∈ [6.1°, 6.8°]`). Under relaxed rear limits, a fixed BR curve, post-clamp observer input, and aligned IMU axes (`8`-walk counterbalanced `ABBA` suite), observer effects remained undetectable (`p = 0.44–0.92`, `N = 4` seeds).

---

## 3. Stage 1 Omnidirectional Benchmark (`model_1200.pt`) & Asymmetric Hardware Walk (`model_2000.pt`)

### Multi-Regime Simulation Benchmark (160 Envs, 20 s)

| Regime | Commanded $[v_x, v_y, \omega_z]$ | Achieved Rate / Vel | Survival |
| :--- | :---: | :--- | :---: |
| **Forward Trot** | `[+0.20, 0.00, 0.00]` | `vx = +0.190 m/s`, `ωz = -0.012 rad/s` | **20/20** |
| **Arc Left / Right** | `[+0.15, 0.00, ±0.30]` | `ωz = +0.247 / -0.260 rad/s` | **40/40** |
| **Pivot Left / Right** | `[0.00, 0.00, ±0.30]` | `ωz = +0.218 / -0.219 rad/s` (`<0.5%` asym) | **40/40** |
| **Crab Left / Right** | `[+0.15, ±0.06, 0.00]` | `vy = +0.060 / -0.056 m/s` | **40/40** |
| **Fast Arc Left** | `[+0.15, 0.00, +0.45]` | `ωz = +0.379 rad/s`, `vx = +0.138 m/s` | **20/20** |

### Physical Hardware Validation (`v183–v192`, `model_2000.pt`)
- **IMU Axis Rotation Fix:** Corrected the `+90° CCW` XY swap on `Board.get_imu()`, eliminating a phantom `+12.56°` static roll bias (`-0.06°` mean static roll post-fix).
- **Closed-Loop + Feedforward Yaw Control:** Startup gyro-Z zeroing, heading-hold (`k_yaw_heading = 0.80`), `yaw_trim = -0.07`, and `0.45 s`-LPF rate damping (`k_yaw_rate = 0.40`) held a **30.0 s physical walk** (`600` steps) to **`+1.36°` final heading error** (`roll -0.22° ± 2.75°`, `pitch -3.01° ± 2.38°`, `50.00 ms` loop dt, `0` falls/saturations).

---

## 4. Literature Positioning

- **Dowdy & Chagas Vaz (arXiv:2607.18135 / IEEE CASE 2025):** Adapted reward kernel structure, `ActuatorNetMLP` (3×64 `Softsign`), and torque limits; replaced LSTM with a memoryless `[256, 128, 64]` MLP + Hopf phase inputs and replaced `ContactSensor` with geometric calf-transform clearance.
- **GPO — Liao et al. (arXiv:2601.20668):** Implemented smooth Gompertz `tanh` action bounding $\tilde{a}_t = \beta_t \tanh(a_t/\beta_t)$ to eliminate hard-clip Gaussian boundary NaNs while supporting position-based CPG modulation.
- **Hsu et al. (arXiv:2009.10897):** Applied insights on Gaussian action saturation and entropy collapse (`init_std = 1.0`, `desired_kl` tuning) for bounded continuous action spaces.

