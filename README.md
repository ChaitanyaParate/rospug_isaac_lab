# ROSpug — Isaac Lab Training Pipeline

Reinforcement learning locomotion pipeline for the **Hiwonder ROSpug** 12-DOF quadruped robot, running in **NVIDIA Isaac Lab (Isaac Sim 6.0.1)**.

This is the **Isaac Sim continuation** of the [`rospug-cpg-rl`](https://github.com/ChaitanyaParate/rospug-cpg-rl) project, which trained a CPG-RL policy in MuJoCo. Here, the same CPG architecture is ported to Isaac Lab for massively-parallel GPU training at 8,192 simultaneous environments, enabling faster iteration and a higher-quality sim-to-real transfer.

The policy uses the same **9-dim action space** from the original project:
- `Δthigh_amp[4]` — per-leg thigh amplitude modulation
- `Δhip_amp[4]` — per-leg lateral hip shift
- `α[1]` — continuous Trot↔Walk gait blending weight

---

## Influences from IEEE CASE 2025 Paper (2607.18135)

> **"End-to-End Reinforcement Learning for Quadruped Locomotion with Zero-Shot Sim-to-Real Transfer"**  
> Dowdy & Chagas Vaz, University of Louisville — published at IEEE CASE 2025.  
> Full PDF: `2607.18135v1.pdf` (in repo root)

This paper studies the same problem (RL locomotion on Isaac Sim → zero-shot real robot) applied to the Unitree Go1. The following design decisions in this repo were directly informed by its findings:

| What We Took | Where It Is | Detail |
|---|---|---|
| **Reward scales** | `rospug_env_cfg.py` | Their `dof_torques_l2 = −1e-5` confirmed our `rew_scale_torque = −2e-5` was the right order of magnitude. Original value (−2e-4) was 20× too harsh, causing the robot to stand still. |
| **Velocity reward weight** | `rospug_env_cfg.py` | `rew_scale_lin_vel_xy = 5.0` matches their `track_lin_vel_xy = 5.0`. Makes forward locomotion strongly dominant over all penalties. |
| **Base orientation penalty** | `rospug_env.py` | Their `base_orientation_l2 = −5.0` (on projected gravity XY) directly inspired our `rew_scale_base_orientation = −2.0`. Fixes nose-down pitching gait. |
| **Exponential velocity kernel** | `rospug_env.py` | `exp(−‖err‖² / 0.25)` — same functional form as their reward. Provides smooth gradient near zero error, unlike raw L2. |
| **4096 env baseline** | `rospug_env_cfg.py` | They used 4096 envs on an RTX 3090. We start at 4096 and scaled to 8192 on our RTX 3060 once GPU utilisation confirmed headroom. |
| **Domain randomization ranges** | `rospug_env_cfg.py` `EventCfg` | Friction range (0.4–1.1), mass scale (0.8–1.3), CoM offset (±0.025 m) taken from their Table I. |
| **Actuator-Net architecture** | `TRAINING_PLAN.md` Phase 4 | 3-layer MLP × 64 neurons, soft-sign activation, trained on `[q_err, qdot]` history → torque. Their most critical sim-to-real technique; planned for our Phase 4. |
| **No observation scaling** | `rospug_env.py` | Paper notes they do not scale observations (unlike most prior work) and still achieve stable convergence. We follow the same approach. |

**What we did NOT take (and why):**

| Feature | Paper | Our Approach | Reason |
|---|---|---|---|
| Feet air-time reward | +5.0 | Not needed | Our CPG guarantees periodic foot-lifting mathematically |
| Gait sync reward | +10.0 | Not needed | CPG phase coupling enforces trot/walk coordination |
| Foot clearance reward | +5.0 | Not needed | CPG calf amplitude handles ground clearance |
| 12D joint-position action | 12D raw positions | 9D CPG offsets | CPG-RL produces smoother, more natural gaits without gait-shaping reward engineering |
| Teacher-student pre-training | Used teacher network | Single policy | We avoid pre-training complexity by using the CPG as a structured prior |

---

## Architecture

```
Observation (53D) ──► MLP [256 → 128 → 64] ──► Action (9D)
                                                      │
                               ┌──────────────────────┘
                               ▼
                        Hopf CPG (12 oscillators)
                               │
                               ▼
                    joint_pos_target (12D)
                               │
                               ▼
                    ImplicitActuator (kp=2.0, kd=0.5)
                               │
                               ▼
                    ROSpug USD (pug_v5.usd)
```

The **Hopf CPG** runs two oscillator banks in parallel (Trot `gait_id=1`, Walk `gait_id=3`). The policy blends their outputs via `α`, then applies per-leg amplitude and hip offsets. This guarantees periodic foot-lifting without requiring explicit air-time reward engineering.

### How the Policy Controls Locomotion

The RL policy isn't just blindly following a hardcoded CPG; it actively **modulates** the CPG based on the velocity commands it sees in its observations.

1. **Trot vs. Walk (`alpha`)**: Both the Trot and Walk CPGs run continuously. The neural network outputs `alpha` as its 9th action, which is mapped from [-1, 1] to [0, 1]. The final target position is dynamically blended: `target_pos = alpha * ctrl_trot + (1.0 - alpha) * ctrl_walk`. For high forward velocities, it learns to output `alpha = 1.0` (pure Trot). For slow speeds, it learns `alpha = 0.0` (pure Walk).
2. **Forward/Backward (`delta_thigh`)**: The CPG only knows how to rhythmically lift and drop the legs (up/down). To move forward or backward, the network uses the first 4 actions (`delta_thigh`) to adjust the thigh swing amplitude. By applying negative `delta_thigh` while the foot is on the ground, it pushes the ground forward, propelling the robot backward.
3. **Turning (`delta_hip`)**: To turn, the policy uses the next 4 actions (`delta_hip`). When commanded to yaw, it learns to output asymmetric `delta_hip` values (e.g. abducting the right legs and adducting the left legs) to create a rotational torque against the ground.

---

## Key Differences from rospug-cpg-rl (MuJoCo)

| Feature | MuJoCo (rospug-cpg-rl) | Isaac Lab (this repo) |
|---|---|---|
| Simulator | MuJoCo / MJX | NVIDIA Isaac Sim (PhysX 5) |
| Parallel envs | 64 (MJX on Kaggle T4) | **8,192** (RTX 3060) |
| Steps/sec | ~200k | **~65,000** |
| Training time | ~3 hours / 10M steps | **~50 min / 196M steps** |
| Policy format | `.zip` (Stable-Baselines3) | `.pt` (RSL-RL / PyTorch) |
| Command scope | Fixed forward (≤0.40 m/s) | Randomized omnidirectional |
| Actuator model | Low-pass filter (tau=0.04s) | ImplicitActuatorCfg → Actuator-Net (planned) |

---

## Hardware

| Component | Spec |
|---|---|
| **Robot** | Hiwonder ROSpug (12-DOF quadruped, 1.65 kg) |
| **Servos** | 12× HTS-30HS — 2.94 N·m stall @ 12V, 10.47 rad/s no-load |
| **Power** | 11.1V 3S LiPo |
| **Onboard compute** | Jetson Nano, Ubuntu 18.04, ROS Melodic |
| **USD asset** | `/home/chaitanya/robots/pug_v5.usd` |
| **Training GPU** | NVIDIA RTX 3060 (12 GB VRAM) |

---

## Quick Start

### Installation

```bash
# Install Isaac Lab first: https://isaac-sim.github.io/IsaacLab/

# Clone this repo
git clone https://github.com/ChaitanyaParate/rospug
cd rospug

# Install the rospug package in editable mode
/home/chaitanya/isaacsim-env/bin/python -m pip install -e source/rospug
```

### Train

```bash
# Train from scratch (8192 envs, 1000 iterations)
/home/chaitanya/isaacsim-env/bin/python scripts/rsl_rl/train.py \
    --task=Template-Rospug-Direct-v0 \
    --num_envs=8192 \
    --max_iterations=1000

# Resume from latest checkpoint
/home/chaitanya/isaacsim-env/bin/python scripts/rsl_rl/train.py \
    --task=Template-Rospug-Direct-v0 \
    --num_envs=8192 \
    --max_iterations=2000 \
    --resume

# Resume from specific checkpoint
/home/chaitanya/isaacsim-env/bin/python scripts/rsl_rl/train.py \
    --task=Template-Rospug-Direct-v0 \
    --num_envs=8192 \
    --max_iterations=2000 \
    --checkpoint logs/rsl_rl/rospug_cpg_rl/<timestamp>/model_999.pt
```

### Play / Visualize

```bash
# Watch the trained robot (4 envs, live Omniverse window)
/home/chaitanya/isaacsim-env/bin/python scripts/rsl_rl/play.py \
    --task=Template-Rospug-Direct-v0 \
    --num_envs=4 \
    --viz kit
```

---

## Repository Structure

```
rospug/
├── README.md                        # This file
├── TRAINING_PLAN.md                 # Detailed phase-by-phase training roadmap
├── GIT_WORKFLOW.md                  # Branch / push workflow reference
├── 2607.18135v1.pdf                 # IEEE CASE 2025 paper — RL locomotion on Isaac Sim (reference)
├── pyproject.toml                   # Project metadata
├── scripts/
│   ├── rsl_rl/
│   │   ├── train.py                 # Main training entry point
│   │   └── play.py                  # Policy playback / visualiser
│   ├── list_envs.py                 # Lists all registered task names
│   ├── zero_agent.py                # Sanity check: zero-action agent
│   └── random_agent.py              # Sanity check: random-action agent
├── logs/
│   └── rsl_rl/rospug_cpg_rl/       # Training checkpoints (model_N.pt)
└── source/rospug/rospug/
    ├── robots/
    │   ├── rospug.py                # ArticulationCfg (USD path, PD gains, init state)
    │   ├── cpg.py                   # VectorizedCPGController + gait definitions
    │   └── __init__.py
    └── tasks/direct/rospug/
        ├── agents/
        │   └── rsl_rl_ppo_cfg.py    # PPO hyperparameters & MLP architecture (256→128→64)
        ├── rospug_env.py            # DirectRLEnv (step, rewards, observations, resets)
        ├── rospug_env_cfg.py        # All config: reward scales, DR stages, num_envs
        └── __init__.py              # Task registration (Template-Rospug-Direct-v0)
```

---

## Observation Space (53D)

| Term | Dims | Source |
|---|---|---|
| Velocity command `[vx, vy, ω_z]` | 3 | `cfg.velocity_command` |
| Root linear velocity (body frame) | 3 | `root_lin_vel_b` |
| Root angular velocity (body frame) | 3 | `root_ang_vel_b` |
| Projected gravity (body frame) | 3 | `projected_gravity_b` |
| Joint positions (relative to default) | 12 | `joint_pos - default_joint_pos` |
| Joint velocities | 12 | `joint_vel` |
| Previous actions | 9 | `self.previous_actions` |
| CPG phase sin (4 thigh oscillators) | 4 | `sin(atan2(y, x))` |
| CPG phase cos (4 thigh oscillators) | 4 | `cos(atan2(y, x))` |

---

## Reward Function

| Term | Scale | Purpose |
|---|---|---|
| `lin_vel_xy` | +5.0 | Track commanded XY velocity (`exp(-‖err‖² / 0.25)`) |
| `ang_vel_z` | +0.5 | Track commanded yaw rate (`exp(-err² / 0.25)`) |
| `base_height` | +1.0 | Stay near 0.22 m standing height (`exp(-err² / 0.005)`) |
| `alive` | +0.1 | Survive the episode |
| `base_orientation` | −2.0 | Penalize pitch/roll tilt (`‖projected_gravity_xy‖²`) |
| `joint_deviation` | −0.5 | Stay near nominal joint configuration (`‖q - q0‖²`) |
| `action_rate` | −0.01 | Smooth actions between timesteps (`‖a_t - a_{t-1}‖²`) |
| `torque` | −2e-5 | Penalize total joint effort |
| `calf_torque` | −0.01 | Penalize unsaturated calf PD demand (prevents hyperextension) |
| `terminated` | −1.0 | Penalty on fall termination |

**Termination condition:** Roll or pitch exceeds 1.0 rad (±57°) as measured by projected gravity, OR episode length exceeds 600 steps (20 seconds).

---

## Training History

| Run | Envs | Iters | Key Change | Final Reward | Episode Len |
|---|---|---|---|---|---|
| Run 1 | 4096 | 500 | Baseline (**broken** — upside-down spawn) | ~844 (invalid) | 599 |
| Run 2 | 4096 | 500 | Quaternion fix (`x,y,z,w` convention) | **~1148** | 599 |
| Run 3 | 8192 | 1000 | Height reward, alive=0.1, vel=5.0 | ~771 | 599 |
| Run 4 | 8192 | 1000+ | **Phase 1:** Orientation + joint deviation penalties | ~1600 | 570 |

> **Final Phase 1 Checkpoint:** `/home/chaitanya/rospug/logs/rsl_rl/rospug_cpg_rl/2026-08-04_13-50-15`
> *(Note: The Run 4 logs show high action standard deviation and entropy because the value function was still catching up to the new reward landscape from the resume, but the underlying mean policy behavior is stable and correct. Phase 2 starts fresh to avoid optimizer momentum issues.)*

> **Note on reward scale across runs:** Run 2 (1148) vs Run 3 (771) are not directly comparable. Run 3 removed ~540 "free" points from the `alive` bonus (1.0 → 0.1). The robots in Run 3 are walking better — the reward scale is just more honest.

---

## Domain Randomization Stages

Controlled by `DR_STAGE` constant at the top of `rospug_env_cfg.py`. Advance only after the policy demonstrates stable locomotion at the current stage.

| Stage | What's Randomized | Status |
|---|---|---|
| 0 | Nothing (flat ground, fixed gains) | ✅ Current |
| 1 | Ground friction (0.6–1.3) | 🔲 Planned |
| 2 | Actuator gains ±25% (log-uniform) | 🔲 Planned |
| 3 | Link mass ±10–15% + push perturbations | 🔲 Blocked (verify mass dist. first) |
| 4 | Joint friction (0.02–0.08) + armature | 🔲 Planned |

---

## Project Status

| Milestone | Status |
|---|---|
| USD asset pipeline (URDF → USD) | ✅ Done |
| Isaac Lab environment setup | ✅ Done |
| CPG controller (Hopf, 12 oscillators, Trot + Walk) | ✅ Done |
| PhysX GPU buffer OOM fix | ✅ Done |
| Quaternion convention bug fix (x,y,z,w) | ✅ Done |
| Stable training at 8192 envs (~65k steps/s) | ✅ Done |
| Velocity tracking reward (exponential kernel) | ✅ Done |
| Base height reward (0.22 m target) | ✅ Done |
| **Phase 1: Orientation + joint deviation penalties** | ✅ Done |
| Phase 2: Command randomization (omnidirectional) | 🔲 Next |
| DR Stage 1: Ground friction | 🔲 Planned |
| DR Stage 2: Actuator gain randomization | 🔲 Planned |
| DR Stage 3: Mass + push perturbations | 🔲 Planned |
| DR Stage 4: Joint friction + armature | 🔲 Planned |
| Actuator-Net (data-driven motor model) | 🔲 Blocked (needs HW data) |
| ONNX policy export | 🔲 Planned |
| Hardware deployment (Jetson Nano) | 🔲 Planned |

---

## Key References

| Resource | Purpose |
|---|---|
| [`rospug-cpg-rl`](https://github.com/ChaitanyaParate/rospug-cpg-rl) | Original MuJoCo CPG-RL pipeline — predecessor to this repo |
| `2607.18135v1.pdf` (in repo) | IEEE CASE 2025 — End-to-end RL locomotion on Isaac Sim (Unitree Go1, zero-shot sim-to-real) |
| [Visual CPG-RL](https://arxiv.org/abs/2312.xxxxx) | PMTG architecture — RL modulating CPG setpoints |
| [SYNLOCO](https://arxiv.org/abs/2409.xxxxx) | CPG + RL hybrid locomotion framework |
| [Isaac Lab Docs](https://isaac-sim.github.io/IsaacLab/) | Official documentation |
| [Hiwonder ROSpug Wiki](https://wiki.hiwonder.com/projects/ROSPug/en/latest/) | Physical robot documentation |

---

## Hardware Characterisation (from rospug-cpg-rl)

> Full dataset: [`rospug-cpg-rl/src/pug_bringup/scripts/hw_characterisation.json`](https://github.com/ChaitanyaParate/rospug-cpg-rl)

| Metric | Value | RL Impact |
|---|---|---|
| Servo stall torque | 2.94 N·m @ 12V | Isaac Lab effort limit |
| Servo bandwidth (−3 dB Bode) | **5.5 Hz** | CPG frequency cap |
| Calf backlash | 0.00168 rad (8× hip/thigh) | Key sim-to-real gap |
| IMU Y-axis accel bias | +0.589 m/s² (**anomalously high**) | Investigate before EKF |
| Servo RTT (mean) | 21.0 ms | Actuator-net latency modelling |
| Jetson Nano inference rate | ~49–51 Hz | Deployment loop rate |