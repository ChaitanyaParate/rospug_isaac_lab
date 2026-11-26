# Scripts Reference

Organized CLI guide for training, evaluating, visualizing, and exporting ROSpug Stage 1 locomotion and Stage 2B navigation policies (`$ISAAC_PY` denotes your Isaac Sim Python executable).

---

## 1. Training Entry Points

| Script | Purpose | Example Usage |
| :--- | :--- | :--- |
| `scripts/rsl_rl/train.py` | Standard Isaac Lab + RSL-RL training CLI | `$ISAAC_PY scripts/rsl_rl/train.py --task=Template-Rospug-Direct-v0 --num_envs=4096 --max_iterations=3500 --headless` |
| `scripts/run_arm1_scratch_omni.py` | Automated Stage 1 omnidirectional scratch trainer (Arm 1) | `$ISAAC_PY scripts/run_arm1_scratch_omni.py` |
| `scripts/prepare_omni_checkpoint.py` | Expands obs normalizer stats (`channels 1,2,4`) and zeroes unused input weights for omni fine-tuning | `python3 scripts/prepare_omni_checkpoint.py` |
| `scripts/run_arm1_omni_finetune.py` | Fine-tunes a prepared Arm 1 baseline into omni locomotion | `$ISAAC_PY scripts/run_arm1_omni_finetune.py --num_envs 4096 --finetune_iterations 3000 --seed 2026` |
| `scripts/run_phase2_retraining.py` | Launches an individual Phase 2 factorial arm (`arm1`, `arm3`, `arm4`, `arm5`) | `$ISAAC_PY scripts/run_phase2_retraining.py --arm arm4 --seed 101` |
| `scripts/run_phase2_queue.py` | Batch queue runner for the 16-run factorial matrix (`QUEUE_STATUS.md`) | `$ISAAC_PY scripts/run_phase2_queue.py --arms arm4 arm3 --seeds 42 101` |
| `scripts/run_stage2b_nav_training.py` | Stage 2B 4 Hz LiDAR + U-trap navigation PPO trainer & resume/fine-tune | `$ISAAC_PY scripts/run_stage2b_nav_training.py --headless --num_envs 2048 --max_iterations 2000 --seed 2026` |

> **Stage 2B Low-Entropy Resume Example:** Pass `--resume --load_run <run_dir> --checkpoint model_500.pt --std_cap 0.35 --learning_rate 1.0e-4 --entropy_coef 0.0005`.

---

## 2. Evaluation & 3D Visualization

| Script | Purpose | Example Usage |
| :--- | :--- | :--- |
| `scripts/eval_turn_directions.py` | Headless 8-regime omni benchmark (Forward, Arc L/R, Pivot L/R, Crab L/R, Fast Arc; 160 envs) | `$ISAAC_PY scripts/eval_turn_directions.py --checkpoint <model.pt> --num_envs 160 --steps 400` |
| `scripts/visualize_omni_policy.py` | Interactive Isaac Sim GUI teleop or 8-robot benchmark arena | `$ISAAC_PY scripts/visualize_omni_policy.py --checkpoint <model.pt> --teleop` (or `--num_envs 8`) |
| `scripts/visualize_nav_policy.py` | Stage 2B navigation visualizer (`--viz newton`, `--no_collision_reset`, `--no_reset`, `--episode_length_s`) | `$ISAAC_PY scripts/visualize_nav_policy.py --viz newton --num_envs 4 --run <run_name>` |
| `scripts/play_phase2.py` | Replays Phase 2 checkpoints with matching arm delay/observer config | `$ISAAC_PY scripts/play_phase2.py --arm arm4 --seed 101 --num_envs 16 --viz kit` |
| `scripts/rsl_rl/play.py` | Standard single/multi-env policy playback | `$ISAAC_PY scripts/rsl_rl/play.py --task=Template-Rospug-Direct-v0 --num_envs=16` |

### Keyboard Teleoperation (`visualize_omni_policy.py --teleop`)
- `W` / `S`: Forward / Backward linear velocity (`±0.05 m/s` steps)
- `A` / `D`: Left / Right lateral crabbing (`±0.02 m/s` steps)
- `Q` / `E`: Left / Right yaw pivot (`±0.05 rad/s` steps)
- `Space` or `X`: Instant stop (`[0, 0, 0]`)
- `1`–`8`: Jump directly to each of the 8 evaluation regimes

---

## 3. Standalone ONNX Export & Utilities

| Script | Purpose & Output | Example Usage |
| :--- | :--- | :--- |
| `scripts/export_phase2_onnx.py` | Exports Stage 1 policy without Isaac Sim (`policy.onnx` opset 18 `obs[1,60] -> actions[1,16]`, `policy.onnx.data`, `policy.pt`) | `python3 scripts/export_phase2_onnx.py --run <run_filter>` (`--all`, `--deploy`) |
| `scripts/export_nav_onnx.py` | Exports Stage 2B navigator (`highlevel_nav_policy.onnx` `48 -> 3`, `highlevel_nav_policy.pt`) | `python3 scripts/export_nav_onnx.py` (`--deploy`) |
| `scripts/setup_industrial_assets.py` | Extracts NVIDIA OpenUSD Industrial Assets Pack into `assets/industrial_pack/` and builds `industrial_manifest.json` | `$ISAAC_PY scripts/setup_industrial_assets.py` |
| `scripts/list_envs.py` | Lists all registered Gymnasium task IDs | `$ISAAC_PY scripts/list_envs.py` |
| `scripts/zero_agent.py` / `random_agent.py` | Sanity checks for environment stepping and observation shapes | `$ISAAC_PY scripts/zero_agent.py --task=Template-Rospug-Direct-v0` |
| `scripts/test_calf_sign.py` | Verifies calf/thigh joint sign parity | `$ISAAC_PY scripts/test_calf_sign.py` |

