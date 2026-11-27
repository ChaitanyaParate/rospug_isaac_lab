# Stage 2B — Hierarchical LiDAR Navigation & U-Trap Escape (`Template-Rospug-Nav-Direct-v0`)

This module implements an end-to-end **4 Hz High-Level Neural Navigator** (`RospugNavEnv` / `RospugNavEnvCfg`) that steers a **frozen 20 Hz Stage 1 Omnidirectional CPG-RL policy** through cluttered OpenUSD warehouses and tight 3-sided dead-end U-traps.

---

## 1. Control Hierarchy & Timing Parity

| Level | Rate | Decimation (at 120 Hz PhysX) | Inputs | Outputs |
| :--- | :---: | :---: | :--- | :--- |
| **Physics Simulation** | 120 Hz | 1 step (`8.33 ms`) | Torques from `ActuatorNetMLP` | Rigid-body & joint state |
| **Frozen Stage 1 Policy** | 20 Hz | 6 physics steps (`50 ms`) | 60D locomotion obs + `[vx, vy, wz]` | 16D PMTG $\to$ 12 joint targets |
| **Stage 2B High-Level PPO** | 4 Hz | 5 Stage-1 steps (`250 ms`, total `30`) | 48D nav obs (LiDAR + IMU + cmds) | Continuous $[v_x, v_y, \omega_z]$ commands |

---

## 2. Observation Space (48D Actor / 57D Asymmetric Critic)

Designed to match the physical **Oradar MS200 2D LiDAR + IMU** pipeline in the companion ROS stack (`pug_highlevel_controller.py`, `laser_filter.yaml`):

- **`norm_lidar` (36D):** 180 simulated `RayCaster` rays spanning $[-100^\circ, +100^\circ]$ min-pooled into 36 sectors (`5 rays/sector`), clipped to `[0.12 m, 2.50 m]` with `0.02 m` Gaussian range noise and `3%` beam dropout (`update_period = 0.24`).
- **`regional_clr` (3D):** Minimum clearance in right flank (`sectors 0:14`), front cone (`sectors 14:22`, $[-22.2^\circ, +22.2^\circ]$), and left flank (`sectors 22:36`).
- **`imu_attitude` (3D):** Chassis roll, pitch, and yaw angular velocity ($\omega_z$).
- **`current_cmd` (3D) & `prev_cmd` (3D):** EMA-filtered ($\alpha = 0.65$) $[v_x, v_y, \omega_z]$ velocity commands at step $t$ and $t-1$.
- **Privileged Asymmetric Critic (`state_space = 57`):** Appends 9D ground-truth body linear velocity, angular velocity, and privileged clearances during training.

---

## 3. Safety Envelopes & Velocity Shaping

Both simulation (`rospug_nav_env.py`) and hardware deployment enforce shared kinematic envelopes:
1. **Cruising Floor:** When front clearance $d_\text{front} \ge 0.50\text{ m}$, $v_x$ maps into `[0.12, 0.22] m/s`. Below `0.50 m`, the floor drops to `0.0 m/s` to permit pure in-place pivoting.
2. **Speed-Turn Coupling Cap:**
   $$v_{x,\text{cap}} = v_{x,\text{max}} \cdot \left(1.0 - 0.45 \cdot \frac{|\omega_z|}{\omega_{z,\text{max}}}\right), \quad v_{x,\text{max}} = 0.22\text{ m/s}, \quad \omega_{z,\text{max}} = 0.35\text{ rad/s}$$
3. **Front-Obstacle Braking Gate:** Linearly scales `front_vx_cap` from `0.22 m/s` down to `0.0 m/s` as $d_\text{front}$ shrinks from `0.65 m` to `0.42 m`, preventing nose-first wall impacts.

---

## 4. OpenUSD Warehouse + 3-Sided U-Trap Curriculum (`ROSPUG_NAV_TERRAIN_CFG`)

| Terrain Type | Share | Description |
| :--- | :---: | :--- |
| `industrial_usd_warehouse` | **0.45** | 26 solid collision assets from NVIDIA Industrial Assets Pack (`Cardbox`, `WoodenCrate`, `MetalFencing` with 0.55 m LiDAR kickplates) + outer U-traps |
| `three_sided_trap_arena` | **0.25** | Primary 3-sided dead-end (`1.45 -> 1.15 m` width, `0.58 m` walls) around/ahead of spawn + outer U-traps to force $180^\circ$ escape turns |
| `repeated_boxes` | **0.15** | Procedural dense rectangular obstacle fields |
| `repeated_pillars` | **0.15** | Procedural dense cylindrical pillar fields |

---

## 5. Un-Hackable 40-Second Reward Shaping & Running Commands

- **Horizon & Terminations:** 40.0 s (`160` high-level steps) per episode; terminates on collision ($d_\text{min} < 0.22\text{ m}$, `-20.0` penalty), collapse ($z < 0.07\text{ m}$), or tilt ($> 0.40\text{ rad}$).
- **Key Shaping Principles:**
  - *Forward Cruise (`+12.0`)* & *Corridor Alive (`+0.40`)*: Awarded only while actively moving in open space (`lin_vel_x > 0.04 & cmd_vx > 0.14 & d_front >= 0.65`), blocking stationary survival exploits.
  - *Trap Escape Potential (`+2.5`), Trap Urgency (`-1.2`), Hesitation (`-2.0` / `-1.2`)*: Constant cost inside 3-sided traps prevents spin-farming, while potential-based progress on $\Delta d_\text{front}$ rewards turning cleanly toward open exits.
  - *Corridor Discipline & Proximity Safety*: Suppresses unnecessary yaw (`-1.5`), crabbing (`-0.50`), close proximity (`-3.0` inside `0.60 m`), and forward hazards (`-3.5` inside `0.65 m`).

```bash
# Train from scratch (2,048 parallel envs):
$ISAAC_PY scripts/run_stage2b_nav_training.py --headless --num_envs 2048 --max_iterations 2000 --seed 2026

# Visualize in 3D Newton viewer (with optional --no_collision_reset or --no_reset):
$ISAAC_PY scripts/visualize_nav_policy.py --viz newton --num_envs 4 --run <run_name>

# Export ONNX + TorchScript (highlevel_nav_policy.onnx, 48 -> 3):
python3 scripts/export_nav_onnx.py
```

