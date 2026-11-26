# Stage 1 — Omnidirectional CPG-RL Locomotion (`Template-Rospug-Direct-v0`)

This directory implements the low-level **20 Hz** ($\Delta t = 50\text{ ms}$, `decimation = 6` at `120 Hz` PhysX) locomotion environment (`RospugEnv` / `RospugEnvCfg`) and RSL-RL PPO configuration (`PPORunnerCfg`).

---

## 1. Observation Contract (60D Actor / +20D Privileged Critic)

The actor receives **hardware-available observations only**, matching the Jetson Nano deployment pipeline (`pug_rl_node.py`):

| Sub-Vector | Slice | Dims | Source in Isaac Lab (`rospug_env.py`) | Parity / Notes |
| :--- | :---: | :---: | :--- | :--- |
| `velocity_command` | `obs[0:3]` | 3 | Setpoint $[v_x^\text{cmd}, v_y^\text{cmd}, \omega_z^\text{cmd}]$ | Maps directly to ROS `/cmd_vel` |
| `base_linear_velocity` | `obs[3:6]` | 3 | Command proxy $[v_x^\text{cmd}, 0.0, 0.0]$ | Keeps training & open-loop hardware proxy identical |
| `base_angular_velocity` | `obs[6:9]` | 3 | Body gyroscope + noise ($\sigma=0.01$) | Raw IMU angular rate on hardware |
| `projected_gravity` | `obs[9:12]` | 3 | $R_b^\top [0,0,-1]$ + persistent Y-bias (`+0.07 rad`) | Reflects physical IMU static Y accel bias (`+0.730 m/s^2`) |
| `joint_position` | `obs[12:24]` | 12 | Software observer $\tilde{q}_k - q_0$ | **Never reads ground-truth encoder** during walking |
| `joint_velocity` | `obs[24:36]` | 12 | Observer finite-difference $\dot{\tilde{q}}_k$ | $(\tilde{q}_k - \tilde{q}_{k-1}) / \Delta t$ |
| `previous_action` | `obs[36:52]` | 16 | Latched 16D PMTG action $a_{k-1}$ | Previous step setpoints |
| `cpg_phase` | `obs[52:60]` | 8 | $[\sin\theta_i, \cos\theta_i]_{i=1..4}$ | Pure Trot Hopf phase state |

Privileged **Critic state (`state_space = 20`)**: `true_lin_vel (3) + true_height (1) + applied_torque (12) + foot_vertical_speed (4)`. Play mode (`num_envs < 100`) disables observation noise.

> **Why command proxy for `obs[3:6]`:** Enabling an unvalidated neural velocity estimator introduces OOD covariate shift into a policy trained with $[v_x^\text{cmd}, 0, 0]$. Keeping proxy parity isolates actuator latency and observer effects cleanly.

---

## 2. 16D PMTG + Hopf CPG & Kinematic Steering Prior

### Hopf Oscillator & Rectified Calf Formula
Each leg `i` maintains a 2D limit-cycle oscillator (`cpg.py`) with $\theta_i = \text{atan2}(y_i, x_i)$, `period = 1.25 s`, `CPG_TROT_DUTY_FACTOR = 0.60`, and zero phase warp/extra lead:

$$q^{\ast}_{\text{thigh},i} = \sigma_i^t \cdot \left(s_{\text{thigh},i} \cdot A^t_i \sin(\theta_i) + \Delta_{\text{thigh},i}\right)$$
$$q^{\ast}_{\text{hip},i} = \sigma_i^h \cdot A^h_i \cdot \theta_{\text{hip},i} + q^{\ast}_{\text{hip\_yaw},i} + q^{\ast}_{\text{hip\_crab},i} + \text{roll}_{\text{comp}}$$
$$q^{\ast}_{\text{calf},i} = \sigma_i^c \cdot \max\!\left(-L_{\text{stance}},\ A^c_i \cdot \theta_i - c_{\text{offset}}\right)$$

- **Asymmetric Calf Envelope:** Front calves (`pmtg_calf_amp_max_front = 0.46`, swing clip `0.30 rad`) avoid nose bounce while rear calves (`pmtg_calf_amp_max_rear = 0.75`, swing clip `0.50 rad`, stance clip `0.20 rad`) increase rear foot clearance within hardware-safe servo limits.
- **Alphabetical Joint Indexing:** Isaac Lab sorts matching joint regexes alphabetically (`lb_calf`, `lb_joint`, ...). `rospug_env.py` builds a dynamic lookup dictionary from `joint_names.index()` at init so CPG indices never mismatch physics joints.

### Analytical Kinematic Steering & Lateral Crabbing Prior
To overcome lateral rubber foot friction without collapsing PPO entropy, turning and crabbing kinematics are injected directly into `_cpg_to_joints()` while maintaining **100% action symmetry regularization** on the RL policy:

- **Differential Thigh Stride:** $v_{\text{turn}} = k_{\text{yaw\_thigh}} \cdot \omega_z^{\text{cmd}} \cdot (v_{x,\text{cmd}} / v_{x,\text{nom}})$, with $\mathbf{s}_{\text{thigh}} = [1 - v_{\text{turn}}, 1 - v_{\text{turn}}, 1 + v_{\text{turn}}, 1 + v_{\text{turn}}]$ for `[LF, LB, RF, RB]`.
- **Oncilla Hip Yaw Sweep:** $\mathbf{q}^{\ast}_{\text{hip\_yaw},i} = -k_{\text{yaw\_hip}} \cdot \omega_z^{\text{cmd}} \cdot \theta_{\text{thigh},i}$.
- **Lateral Crabbing Prior:** $\mathbf{q}^{\ast}_{\text{hip\_crab},i} = +k_{\text{crab\_hip}} \cdot v_y^{\text{cmd}} \cdot \theta_{\text{thigh},i}$.
- **Calibrated Gains:** $k_{\text{yaw\_thigh}} = 0.11$, $k_{\text{yaw\_hip}} = 0.08$, $k_{\text{crab\_hip}} = 1.50$, $v_{x,\text{nom}} = 0.20\text{ m/s}$.
- **Symmetry Contract:** Full `thigh_lateral_asym`, `hip_lateral_asym`, and `action_diag_asym` penalties remain active across all commands so the residual RL policy learns posture leveling and stabilization cleanly.

---

## 3. Plant Delay Buffer & Software Observers (`Arm 1`–`Arm 5`)

- **Observer Routing Invariant:** `observer_receives_delayed_target = False` — observers always consume the immediate command $u_k$ (matching hardware `pug_rl_node.py`).
- **Circular Multi-Step Delay Buffer:** Supports fractional continuous delays across steps ($s = \lfloor d \rfloor$, $f = d - s \in [0, 1)$):
  $$\text{delayed\_target} = (1 - f)\,\mathbf{u}[k - s] + f\,\mathbf{u}[k - s - 1]$$
  Used across `nominal` ($\mathcal{U}[16.5, 40.0]\text{ ms}$), `matched_50ms` (`50 ms` fixed 1-step delay), and `broad_randomized` ($\mathcal{U}[20.0, 80.0]\text{ ms}$).
- **Nominal 1st-Order Observer:** Exponential filter with $\tau = 40\text{ ms}$.
- **Tustin 2nd-Order Observer (`Arm 4`):** Exact bilinear discretization of $H(s) = \frac{\omega_n^2}{s^2 + 2\zeta\omega_n s + \omega_n^2}$ at $20\text{ Hz}$ ($\omega_n = 22.492\text{ rad/s}, \zeta = 0.889$):
  $$\tilde{q}[k] = b_0 u[k] + b_1 u[k-1] + b_2 u[k-2] - a_1 \tilde{q}[k-1] - a_2 \tilde{q}[k-2]$$
  with $b_0 = b_2 = 0.1365233$, $b_1 = 0.2730467$, $a_1 = -0.5905296$, $a_2 = 0.1366229$.

---

## 4. Optimization (PPO + GPO) & Reward Function

### PPO & GPO Configuration (`agents/rsl_rl_ppo_cfg.py`)
- **Networks:** Actor & Critic are `[256, 128, 64]` ELU MLPs with `EmpiricalNormalization`.
- **PPO Settings:** `num_steps_per_env = 24`, 5 epochs, 4 mini-batches, $\gamma = 0.99$, $\lambda = 0.95$, `clip_param = 0.2`, `desired_kl = 0.013`, `learning_rate = 3e-4`, `init_std = 1.0`.
- **GPO Action Growth:** Applies $\tilde{a}_t = \beta_t \tanh(a_t / \beta_t)$ via a Gompertz growth curve $\beta_t \in [\beta_{\min}, 1.0]$ to prevent Gaussian tail NaN explosions early in training. Note: play/eval mode (`num_envs < 100`) forces $\beta_t = 1.0$.

### Reward Terms & Terminations
- **Contact-Free Geometric Foot Sensing:** Foot clearance and near-ground contact gates are computed analytically via `quat_apply` from calf link transforms against $Z = 0$ (flat ground assumption), avoiding noisy PhysX contact sensors.
- **Direct vs. Tier 3 Soft-Clip:** Primary tracking/behavioral shaping (`lin_vel_x`, `lin_vel_y`, `ang_vel_z`, `yaw_drift`, `action_rate`, symmetry, `foot_height`, `foot_clearance`, `foot_drag`, `calf_excursion`, `action_l2`, `hip_indiv`) enters directly; secondary regularizers (`torque`, `base_orientation`, `joint_deviation`, `joint_pos_err`, `swing_overtime`) pass through $f(x) = x / (1 - x)$ for $x \le 0$ to bound extreme penalties.

| Category | Key Terms (see `rospug_env_cfg.py` for exact weights) | Purpose |
| :--- | :--- | :--- |
| **Velocity & Heading** | `lin_vel_x (+6.0)`, `lin_vel_y (-6.0)`, `ang_vel_z (+2.0)`, `yaw_drift (-8.0)` | Track forward/lateral/yaw commands and stop uncommanded spin |
| **Symmetry & Posture** | `thigh_lateral_asym (-8.0)`, `hip_lateral_asym (-0.8)`, `action_diag_asym (-1.2)`, `base_height (+1.0)`, `base_orientation (-12.0)` | Prevent limping trots and keep chassis ~15 cm upright |
| **Swing & Foot Slip** | `foot_height (+2.0)`, `foot_clearance (+1.5)`, `foot_drag (-2.0)`, `swing_overtime (-0.15)` | Encourage >2.5 cm swing clearance and penalize stance slip only |
| **Hardware Safety** | `action_rate (-0.05)`, `torque (-0.0005)`, `knee_collision (-20.0)`, `terminated (-200.0)` | Respect servo slew/torque limits and stop knee-walking |

**Terminations:** Any of `roll/pitch > 20°` (`0.3491 rad`), `base_height < 0.07 m`, `|ω_z| > 2.5 rad/s` (after 0.60 s landing grace), `knee_height < 0.02 m`, or `400 steps` (`20 s`).

