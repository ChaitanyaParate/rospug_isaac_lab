# ROSpug — Sim-to-Real CPG-RL Locomotion & LiDAR Navigation in Isaac Lab

Sim-to-real reinforcement learning stack for a low-cost 12-DOF serial-servo quadruped (**Hiwonder ROSpug**) trained at **4,096 parallel environments** in **NVIDIA Isaac Lab (PhysX 5)** and deployed zero-shot via **ONNX Runtime** onto an onboard **Jetson Nano (ROS Melodic)**.

This repository contains the simulation environments, GPU training pipelines, actuator modeling, and ONNX exporters for:
1. **Stage 1 — Omnidirectional CPG-RL Locomotion (20 Hz):** A 16-dim Policies Modulating Trajectory Generators (PMTG) actor atop a Hopf Central Pattern Generator with an analytical kinematic steering/crabbing prior and calibrated software joint observers.
2. **Sim-to-Real Latency & Observer Study (Research Codebase):** Multi-seed factorial study (`Arm 1`–`Arm 5` × `N = 4` seeds) diagnosing STM32 polling bottlenecks, zero-order-hold (ZOH) identifiability, bench-to-deploy phase mismatch, and downstream clamp/linkage masking.
3. **Stage 2B — Hierarchical 2D LiDAR Navigation (4 Hz):** A 4 Hz PPO high-level navigator (`rospug_nav`) commanding continuous $[v_x, v_y, \omega_z]$ velocity setpoints to the frozen 20 Hz Stage 1 policy across OpenUSD warehouse clutter and 3-sided U-trap arenas.

> **Companion Repositories:** **Sim-to-Real Hardware Deployment & Paper Benchmarks** (Jetson Nano ROS + Wi-Fi SLAM offload) → [`ChaitanyaParate/rospug-cpg-rl`](https://github.com/ChaitanyaParate/rospug-cpg-rl) | **Isaac Sim 6.0 Deployment** (ROS 2 Jazzy + SLAM / AMCL / live 2D A\*) → [`ChaitanyaParate/rospug-isaac-sim-deployment`](https://github.com/ChaitanyaParate/rospug-isaac-sim-deployment)

---

## Key Results at a Glance

| Module | Scope & Setup | Verified Outcome |
| :--- | :--- | :--- |
| **Omnidirectional CPG-RL (`Stage 1`)** | 8 velocity regimes × 20 envs (`model_1200.pt`, 20 s) | **160/160 zero-fall survival**; bilateral in-place pivot (`+0.218` vs. `-0.219 rad/s`, `<0.5%` asymmetry); full forward, arc, and lateral crab tracking |
| **Asymmetric Rear-Swing Retrain** | Scratch omni training (`model_2000.pt`, 196.7M steps) | Mean reward **1932.0**, `0.0000` unsafe terminations; **30.0 s continuous hardware walk** (`+1.36°` end yaw error, `roll -0.22° ± 2.75°`) |
| **Sim-to-Real Observer Study** | 480 Step-0 trials + 16 sim runs + 36 hardware walks (`N=4` seeds) | Cut immediate-poll bench MAE **50.6%–62.1%**; isolated why hardware transfer stalled (phase trap, `84%–86%` rear-clamp pinning, `3°–5°` linkage play) |
| **Autonomous LiDAR Nav (`Stage 2B`)** | 4 Hz PPO over frozen 20 Hz policy (`2,048` envs, 40 s horizon) | Traverses OpenUSD warehouse obstacles & escapes 3-sided U-traps with **2.5 m Oradar MS200** range parity; exports directly to ONNX |

---

## System Architecture

The control stack is a **3-rate hierarchy** designed so the exact same neural weights and mathematical filters run in **4,096-env Isaac Lab simulation** and on the **physical Jetson Nano** without live joint encoders:

![ROSpug System Architecture](images/system_architecture.png)

### Layer-by-Layer Breakdown

| Layer | Rate | Input &rarr; Output | Core Components | Key Design Rationale |
| :--- | :---: | :--- | :--- | :--- |
| **1. High-Level Navigator (Stage 2B)** | `4 Hz` (`250 ms`) | `48D` LiDAR + IMU + cmd &rarr; `[vx, vy, wz]` | PPO `[256, 128, 64]` + asymmetric `57D` critic + speed-turn & front-braking gates | Matches Oradar MS200 (`2.5 m`, `[-100°, +100°]`) in OpenUSD warehouses & 3-sided U-traps |
| **2. Locomotion Policy & GPO (Stage 1)** | `20 Hz` (`50 ms`) | `60D` state &rarr; `16D` PMTG `[A_thigh, A_hip, A_calf, Δ_thigh]` | Memoryless `[256, 128, 64]` MLP + Gompertz GPO `tanh` + 100% symmetry loss | Learns balance, recovery & asymmetric rear swing; GPO stops boundary NaN explosions |
| **3. Hopf CPG & Kinematic Prior** | `20 Hz` (`50 ms`) | `16D` PMTG + `[vx, vy, wz]` &rarr; `12D` joint targets `q*(t)` | Pure-trot Hopf oscillators (`1.25 s` period) + analytical thigh/hip steering & crabbing priors | Separates steering/crabbing physics from symmetric RL stabilization (`<0.5%` pivot bias) |
| **4. Open-Loop Software Observer** | `20 Hz` (`50 ms`) | Immediate `u[k]` &rarr; `obs[12:36]` (`q_hat`, `dq_hat`) | Nominal `40 ms` 1st-order LPF or Tustin `2nd-order` IIR (`ωn=22.492`, `ζ=0.889`) | STM32 takes `~241 ms` to poll all 12 joints (`~20 ms` each), forcing open-loop control |
| **5. Actuator & Plant Layer** | `120 Hz` sim / `20 Hz` MCU | `12D` `q*(t)` &rarr; physical motion & `200 Hz` IMU | **Sim:** FIFO delay + `ActuatorNetMLP` (`3x64`) <br> **HW:** Jetson ONNX + 4-bar cubic LUT + HTS-30HS | Captures `~59 ms` transport/firmware lag, torque saturation (`2.94 N·m`), and 4-bar geometry |

---

## Hardware & Simulation Platform

| Component | Specification | Engineering Impact |
| :--- | :--- | :--- |
| **Robot** | Hiwonder ROSpug (12-DOF quadruped, 1.65 kg) | Four-bar calf pushrod linkages with `3°–5°` mechanical play and nonlinear PWM-to-angle cubics |
| **Servos** | 12× Hiwonder HTS-30HS (2.94 N·m stall @ 12 V, 10.47 rad/s) | Modeled in sim via `ActuatorNetMLPCfg` ([`actuator_net.pt`](actuator_net.pt)) trained on 7,200 hardware steps |
| **Serial Bus Bottleneck** | STM32 co-processor (`/dev/rrc`, single-servo query lock) | Polling blocks **~20 ms/joint (~241 ms for 12 servos)**; precludes 20 Hz closed-loop readback and forces open-loop software estimation |
| **Navigation Sensors** | Oradar MS200 2D LiDAR (clipped to `2.5 m`, `[-100°, +100°]`) + 200 Hz IMU | Simulated at 4 Hz via Isaac Lab `RayCaster` over OpenUSD warehouse and U-trap terrains |
| **Training Stack** | NVIDIA Isaac Lab (PhysX 5 @ 120 Hz), RSL-RL PPO, GPO (`tanh` growth) | **4,096 parallel envs** (~50 min / ~196M steps on an RTX 3060 12 GB); actor/critic `[256, 128, 64]` ELU MLPs |

---

## For Paper Reviewers: Sim-to-Real Study Map

To explain why substantial benchtop observer improvements failed to translate into statistically significant walking gains (`36` runway trials across `N = 4` trained seeds), this repository implements the unconfounded factorial training arms and diagnostics documented in the companion paper:

* **Open-Loop Observer Constraint ([`rospug_env.py`](source/rospug/rospug/tasks/direct/rospug/rospug_env.py)):** Because STM32 polling takes ~241 ms across 12 joints, `obs[12:36]` relies on a command-driven software observer (`observer_receives_delayed_target = False` ensures identical command routing in training and Jetson deployment).
* **5-Arm Experimental Conditions ([`scripts/run_phase2_queue.py`](scripts/run_phase2_queue.py)):**
  * **Arm 1 (Control):** Legacy $\mathcal{U}[16.5, 40.0]\text{ ms}$ plant delay + Nominal 40 ms 1st-order observer.
  * **Arm 3 (Delay-Matched):** Fixed 50 ms discrete delay + Nominal 40 ms 1st-order observer.
  * **Arm 4 (Treatment):** Fixed 50 ms discrete delay + Bilinear/Tustin 2nd-order observer ($\omega_n = 22.492\text{ rad/s}, \zeta = 0.889$).
  * **Arm 5 (Broad DR):** $\mathcal{U}[20.0, 80.0]\text{ ms}$ interpolated multi-step circular delay buffer + Nominal observer.
* **Key Findings Across Sim, Bench, and Floor:**
  1. **Uniform Hardware Dead Time:** 480 direct-SDK step trials give 50% rise time $t_{50}(D) = 58.95\text{ ms} + 0.350 D$ (`±1.2 ms` across calves, thighs, and hips).
  2. **All 16 Policies Converged:** Arm 4 achieved the lowest simulated straight-line yaw rate (`0.2083` vs. `0.2299 rad/s`, `-9.4%`) while broad 20–80 ms randomization (Arm 5) lowered total reward (`846.42` vs. `907.94`).
  3. **Why Bench Gains Vanished on Hardware:** On immediate post-write bench polls (`+14 ms`), the Tustin 2nd-order observer cut MAE by `50.6%–62.1%`, but at the actual 20 Hz deployment instant (`+50 ms`) it double-counts the 50 ms control tick — trailing the 40 ms 1st-order filter in air on three of four calves — while `84%–86%` rear knee clamp pinning, `3°–5°` four-bar linkage play, and `1.4–3.0×` between-seed variance masked physical differences (`p = 0.083–0.846`).

Full experimental tables and run breakdowns are in [**`docs/EXPERIMENTS_AND_RESEARCH.md`**](docs/EXPERIMENTS_AND_RESEARCH.md).

---

## Quick Start

### 1. Installation
Install [NVIDIA Isaac Sim & Isaac Lab](https://isaac-sim.github.io/IsaacLab/), then install `rospug` in editable mode using your Isaac Sim Python interpreter (`ISAAC_PY=/path/to/isaacsim-env/bin/python`):

```bash
git clone https://github.com/ChaitanyaParate/rospug_isaac_lab.git
cd rospug_isaac_lab
$ISAAC_PY -m pip install -e source/rospug
```

> **Path configuration:** Before launching Isaac Lab, update `usd_path` (`pug_v5.usd`) and `network_file` (`actuator_net.pt`) in [`source/rospug/rospug/robots/rospug.py`](source/rospug/rospug/robots/rospug.py) to match your local workspace paths. For Stage 2B OpenUSD warehouse training, run `$ISAAC_PY scripts/setup_industrial_assets.py` after placing the NVIDIA OpenUSD Industrial Assets Pack archive.

### 2. Training
```bash
# Stage 1: Omnidirectional CPG-RL locomotion (4,096 parallel envs)
$ISAAC_PY scripts/run_arm1_scratch_omni.py

# Stage 1 (Direct CLI): Standard RSL-RL entry point
$ISAAC_PY scripts/rsl_rl/train.py --task=Template-Rospug-Direct-v0 --num_envs=4096 --max_iterations=3500 --headless

# Phase 2 Sim-to-Real Factorial Queue (Arms 1, 3, 4, 5 x 4 seeds)
$ISAAC_PY scripts/run_phase2_queue.py

# Stage 2B: Hierarchical 4 Hz LiDAR + U-Trap Navigator (2,048 parallel envs)
$ISAAC_PY scripts/run_stage2b_nav_training.py --headless --num_envs 2048 --max_iterations 2000 --seed 2026
```

### 3. Evaluation, Visualization & ONNX Export
```bash
# Evaluate 8-regime omnidirectional tracking & survival (160 envs)
$ISAAC_PY scripts/eval_turn_directions.py --checkpoint <path-to-model.pt> --num_envs 160 --steps 400

# Interactive 3D keyboard teleop (W/A/S/D/Q/E/Space)
$ISAAC_PY scripts/visualize_omni_policy.py --checkpoint <path-to-model.pt> --teleop

# Visualize Stage 2B autonomous U-trap / warehouse navigation
$ISAAC_PY scripts/visualize_nav_policy.py --viz newton --num_envs 4 --run <run_name>

# Export standalone ONNX Runtime + TorchScript artifacts (Stage 1 or Stage 2B)
python3 scripts/export_phase2_onnx.py --run <run_name>
python3 scripts/export_nav_onnx.py
```

---

## Repository Structure & Documentation

```text
rospug/
├── README.md                                        # Project overview, key results, and quick start
├── pyproject.toml                                   # Workspace formatting & tooling config
├── TRAINING_PLAN.md                                 # Phase-by-phase locomotion & sim-to-real training roadmap
├── GIT_WORKFLOW.md                                  # Branch / upstream sync workflow notes
├── actuator_net.pt                                  # Pre-trained TorchScript Servo ActuatorNet (HTS-30HS)
├── train_actuator_net.py                            # Trains 3x64 Softsign ActuatorNetMLP on hardware captures
├── collect_ve_data_isaac.py                         # Generates memmap datasets for velocity-estimator training
├── test_obs.py                                      # Quick sanity check for environment observation dims
│
├── Actuator_net_training_dataset/                   # Servo identification datasets & dataset README
│   ├── README.md                                    # HTS-30HS characterization, Step-0 timing & training guide
│   ├── actuator_dataset_merged_corrected.json       # Merged, sign-aligned 12-DOF hardware dataset
│   ├── trot_dataset.json                            # Physical trotting joint telemetry
│   ├── walk_dataset.json                            # Physical walking joint telemetry
│   └── fix_merged.py                                # Sign & neutral-offset alignment utility
│
├── assets/
│   └── industrial_pack/                             # Extracted NVIDIA OpenUSD Industrial Assets Pack (Stage 2B)
│       ├── Assets/                                  # USD obstacles (boxes, crates, pallets, safety fencing)
│       └── industrial_manifest.json                 # Categorized solid obstacle manifest for RayCaster LiDAR
│
├── docs/
│   ├── EXPERIMENTS_AND_RESEARCH.md                  # 16-run factorial table, bench MAE & hardware validation
│   └── plans/                                       # Omnidirectional locomotion design docs
│
├── images/
│   └── system_architecture.png                      # 3-rate hierarchical architecture diagram
│
├── logs/rsl_rl/                                     # Run checkpoints, TensorBoard logs & exported/ ONNX artifacts
│   ├── rospug_cpg_rl/                               # Earlier baseline locomotion runs
│   ├── rospug_phase2/                               # Phase 2 factorial study (Arms 1,3,4,5) & omni scratch runs
│   └── rospug_nav_stage2b/                          # Stage 2B 4 Hz LiDAR + U-trap navigation checkpoints
│
├── scripts/                                         # Training, evaluation, teleop visualizers & ONNX exporters
│   ├── README.md                                    # Full CLI reference & keyboard teleop keybindings
│   ├── rsl_rl/
│   │   ├── train.py                                 # Primary Isaac Lab RSL-RL training CLI
│   │   ├── train_rsl_rl.py                          # Alternate RSL-RL training runner
│   │   ├── play.py                                  # Standard policy playback / video recording
│   │   ├── play_rsl_rl.py                           # Alternate RSL-RL playback runner
│   │   └── cli_args.py                              # Shared RSL-RL CLI argument helpers
│   ├── run_arm1_scratch_omni.py                     # Stage 1 omnidirectional scratch trainer
│   ├── prepare_omni_checkpoint.py                   # Resizes normalizer stats & zeroes unused weights for omni init
│   ├── run_arm1_omni_finetune.py                    # Stage 1 omni fine-tuning launcher
│   ├── run_phase2_retraining.py                     # Single-arm Phase 2 factorial launcher (arm1/3/4/5)
│   ├── run_phase2_queue.py                          # Automated 16-run Phase 2 queue runner (QUEUE_STATUS.md)
│   ├── run_stage2b_nav_training.py                  # Stage 2B navigation PPO trainer & low-entropy resume
│   ├── eval_turn_directions.py                      # Headless 8-regime omni benchmark (160 envs, 20 s)
│   ├── visualize_omni_policy.py                     # Interactive GUI keyboard teleop & 8-regime arena
│   ├── visualize_nav_policy.py                      # 3D Newton navigation & U-trap escape viewer
│   ├── play_phase2.py                               # Phase 2 checkpoint player matched per experimental arm
│   ├── export_phase2_onnx.py                        # Standalone Stage 1 ONNX (60->16) & TorchScript exporter
│   ├── export_nav_onnx.py                           # Standalone Stage 2B ONNX (48->3) & TorchScript exporter
│   ├── setup_industrial_assets.py                   # Extracts OpenUSD Industrial Pack & generates manifest
│   ├── test_calf_sign.py                            # Calf/thigh joint sign parity verifier
│   ├── list_envs.py                                 # Lists registered Gymnasium / Isaac Lab task IDs
│   ├── zero_agent.py                                # Zero-action environment sanity check
│   └── random_agent.py                              # Random-action environment sanity check
│
└── source/rospug/                                   # Installable Isaac Lab extension package (`pip install -e`)
    ├── pyproject.toml                               # Package build metadata
    ├── setup.py                                     # Editable package installer script
    ├── config/extension.toml                        # NVIDIA Omniverse / Isaac Sim extension manifest
    ├── docs/CHANGELOG.rst                           # Extension package changelog
    └── rospug/
        ├── __init__.py                              # Registers extension UI & tasks on import
        ├── ui_extension_example.py                  # Isaac Sim extension UI hook
        ├── robots/
        │   ├── __init__.py
        │   ├── cpg.py                               # Vectorized Hopf CPG + rectified calf dynamics
        │   └── rospug.py                            # `ROSPUG_CONFIG` ArticulationCfg (USD asset, ActuatorNetMLPCfg)
        └── tasks/
            ├── __init__.py                          # Auto-imports direct task registrations
            └── direct/
                ├── __init__.py
                ├── rospug/                          # Stage 1 Task (`Template-Rospug-Direct-v0`)
                │   ├── README.md                    # 60D obs, PMTG+CPG, kinematic prior, observer & reward spec
                │   ├── __init__.py                  # Gym env registration
                │   ├── rospug_env.py                # DirectRLEnv (observer IIR, delay buffer, rewards, resets)
                │   ├── rospug_env_cfg.py            # Config (reward weights, CPG envelopes, DR stage, arm flags)
                │   ├── command_sampling.py          # Multi-regime omni command sampler (forward/arc/pivot/crab)
                │   └── agents/
                │       ├── __init__.py
                │       └── rsl_rl_ppo_cfg.py        # RSL-RL PPO + [256, 128, 64] actor/critic config
                └── rospug_nav/                      # Stage 2B Task (`Template-Rospug-Nav-Direct-v0`)
                    ├── README.md                    # 4 Hz/20 Hz/120 Hz hierarchy, 48D/57D obs, U-traps & rewards
                    ├── __init__.py                  # Gym env registration
                    ├── rospug_nav_env.py            # DirectRLEnv (RayCaster LiDAR, frozen Stage 1 step, traps)
                    ├── rospug_nav_env_cfg.py        # Terrain curriculum (`ROSPUG_NAV_TERRAIN_CFG`) & reward scales
                    └── agents/
                        ├── __init__.py
                        └── rsl_rl_nav_ppo_cfg.py    # Asymmetric PPO navigator config (`NavPPORunnerCfg`)
```

### Detailed Module Documentation
| Document | Audience | Contents |
| :--- | :--- | :--- |
| [**Stage 1 Task Spec (`rospug/README.md`)**](source/rospug/rospug/tasks/direct/rospug/README.md) | Developers & Reviewers | 60D obs contract, 16D PMTG + Hopf CPG equations, analytical steering/crabbing prior, 2nd-order observer, GPO/PPO & full reward table |
| [**Stage 2B Nav Spec (`rospug_nav/README.md`)**](source/rospug/rospug/tasks/direct/rospug_nav/README.md) | Developers & Reviewers | 4 Hz / 20 Hz / 120 Hz hierarchy, 48D/57D asymmetric obs, Oradar MS200 2.5 m parity, U-trap curriculum & escape rewards |
| [**Scripts Guide (`scripts/README.md`)**](scripts/README.md) | Developers | Full CLI reference for training queues, teleop visualizers, multi-regime benchmarks, and ONNX exports |
| [**ActuatorNet Dataset (`Actuator_net_training_dataset/README.md`)**](Actuator_net_training_dataset/README.md) | Hardware & Sim-to-Real | HTS-30HS characterization, 480-trial Step 0 latency law, dataset schema, and `train_actuator_net.py` usage |
| [**Experiments & Research (`docs/EXPERIMENTS_AND_RESEARCH.md`)**](docs/EXPERIMENTS_AND_RESEARCH.md) | Paper Reviewers & Recruiters | Complete 16-run factorial table, 4-seed stats, benchtop observer MAE, omni 8-regime metrics & hardware validation |
| [**Training Roadmap (`TRAINING_PLAN.md`)**](TRAINING_PLAN.md) & [**Git Workflow (`GIT_WORKFLOW.md`)**](GIT_WORKFLOW.md) | Contributors | Historical phase-by-phase roadmap and repo branch/sync conventions |

---

## Companion Repositories

| Repository | Platform | Role in ROSpug Stack |
| :--- | :--- | :--- |
| [**`ChaitanyaParate/rospug_isaac_lab`**](https://github.com/ChaitanyaParate/rospug_isaac_lab) *(this repo)* | Isaac Lab (PhysX 5, GPU) | Massively-parallel Stage 1 CPG-RL & Stage 2B LiDAR RL training, `ActuatorNetMLP`, & ONNX export |
| [**`ChaitanyaParate/rospug-isaac-sim-deployment`**](https://github.com/ChaitanyaParate/rospug-isaac-sim-deployment) | Isaac Sim 6.0 + ROS 2 Jazzy | Closed-loop simulation deployment, `slam_toolbox` mapping, `AMCL`, & live dynamic 2D A\* navigation |
| [**`ChaitanyaParate/rospug-cpg-rl`**](https://github.com/ChaitanyaParate/rospug-cpg-rl) | Jetson Nano + ROS Melodic / Jazzy | Physical robot deployment, empirical actuator/observer latency benchmarks, paper datasets, & `laptop_nav/` Wi-Fi SLAM offload |

Hardware platform built upon **[Hiwonder/ROSpug](https://github.com/Hiwonder/ROSpug)**.

---

## References

1. N. Rudin et al. / M. Mittal et al., **Isaac Lab**, [isaac-sim.github.io/IsaacLab](https://isaac-sim.github.io/IsaacLab/).
2. J. Dowdy and J. Chagas Vaz, *"Isaac Sim-to-Real: Reinforcement Learning based Locomotion for Quadrupeds,"* arXiv:2607.18135 (IEEE CASE 2025).
3. S. Liao et al., *"GPO: Growing Policy Optimization for Legged Robot Locomotion and Whole-Body Control,"* arXiv:2601.20668, 2026.
4. C. C.-Y. Hsu, C. Mendler-Dünner, and M. Hardt, *"Revisiting Design Choices in Proximal Policy Optimization,"* arXiv:2009.10897, 2020.
5. Z. Fu et al., *"Visual CPG-RL: Learning Locomotion with CPG-Based Action Space,"* arXiv:2212.14400, 2022.
6. SYNLOCO, *"CPG + RL Hybrid Locomotion,"* arXiv:2310.06606.
7. [Hiwonder ROSpug Documentation](https://wiki.hiwonder.com/projects/ROSPug/en/latest/), [ROSpug Hardware ROS Repo (`rospug-cpg-rl`)](https://github.com/ChaitanyaParate/rospug-cpg-rl), & [ROSpug Isaac Sim Deployment (`rospug-isaac-sim-deployment`)](https://github.com/ChaitanyaParate/rospug-isaac-sim-deployment).
