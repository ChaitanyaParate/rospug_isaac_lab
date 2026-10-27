#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase 2 Policy Retraining Runner for RSS 2027
=============================================
Executes policy training for Hypotheses H1 & H3 across the 4 experimental arms
and 4 independent random seeds in Isaac Lab:

Arms:
  - arm1: Nominal Baseline (legacy sub-step delay 16.5-40 ms, nominal 40ms observer)
  - arm3: Matched Plant Delay (matched 50ms transport delay, nominal 40ms observer)
  - arm4: Fully Matched Treatment (matched 50ms transport delay, calibrated 2nd-order observer)
  - arm5: Delay-Randomized Control (broad delay 20-80 ms, nominal 40ms observer)

Usage:
  /home/chaitanya/isaacsim-env/bin/python scripts/run_phase2_retraining.py --arm arm1 --seed 42
  /home/chaitanya/isaacsim-env/bin/python scripts/run_phase2_retraining.py --arm arm4 --seed 101 --max_iterations 3000
"""

import os
import sys
import argparse
import subprocess

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# If running from rospug repo, ROSPUG_ROOT is parent; if from rospug-cpg-rl, it's /home/chaitanya/rospug
ROSPUG_ROOT = "/home/chaitanya/rospug"

ARM_CONFIGS = {
    "arm1": {
        "name": "arm1_nominal_baseline",
        "plant_delay_mode": "nominal_delay",
        "observer_type": "nominal_1st_order",
        "observer_receives_delayed_target": False,
    },
    "arm3": {
        "name": "arm3_matched_plant_nominal_obs",
        "plant_delay_mode": "matched_50ms",
        "observer_type": "nominal_1st_order",
        "observer_receives_delayed_target": False,
    },
    "arm4": {
        "name": "arm4_fully_matched_treatment",
        "plant_delay_mode": "matched_50ms",
        "observer_type": "calibrated_2nd_order",
        "observer_receives_delayed_target": False,
    },
    "arm5": {
        "name": "arm5_broad_delay_randomized",
        "plant_delay_mode": "broad_randomized",
        "observer_type": "nominal_1st_order",
        "observer_receives_delayed_target": False,
    },
}

SEEDS = [42, 101, 2026, 31415]


def update_env_cfg(arm_key: str):
    """Updates rospug_env_cfg.py with the arm parameters."""
    cfg = ARM_CONFIGS[arm_key]
    cfg_file = os.path.join(ROSPUG_ROOT, "source/rospug/rospug/tasks/direct/rospug/rospug_env_cfg.py")
    with open(cfg_file, "r") as f:
        lines = f.readlines()

    new_lines = []
    for line in lines:
        if line.strip().startswith("plant_delay_mode:"):
            new_lines.append(f'    plant_delay_mode: str = "{cfg["plant_delay_mode"]}"\n')
        elif line.strip().startswith("observer_type:"):
            new_lines.append(f'    observer_type: str = "{cfg["observer_type"]}"\n')
        elif line.strip().startswith("observer_receives_delayed_target:"):
            new_lines.append(f'    observer_receives_delayed_target: bool = {cfg["observer_receives_delayed_target"]}\n')
        else:
            new_lines.append(line)

    with open(cfg_file, "w") as f:
        f.writelines(new_lines)
    print(f"[Phase 2] Updated rospug_env_cfg.py for {cfg['name']}:")
    print(f"  - plant_delay_mode: {cfg['plant_delay_mode']}")
    print(f"  - observer_type: {cfg['observer_type']}")
    print(f"  - observer_receives_delayed_target: {cfg['observer_receives_delayed_target']}")


def main():
    parser = argparse.ArgumentParser(description="RSS 2027 Phase 2 Policy Retraining Runner")
    parser.add_argument("--arm", type=str, required=True, choices=list(ARM_CONFIGS.keys()),
                        help="Ablation arm to train (arm1, arm3, arm4, arm5)")
    parser.add_argument("--seed", type=int, default=42, choices=SEEDS,
                        help="Random seed (42, 101, 2026, 31415)")
    parser.add_argument("--num_envs", type=int, default=4096, help="Number of parallel environments")
    parser.add_argument("--max_iterations", type=int, default=3000, help="Maximum training iterations")
    args = parser.parse_args()

    # 1. Update config for target arm
    update_env_cfg(args.arm)
    arm_name = ARM_CONFIGS[args.arm]["name"]

    # 2. Build training command
    python_bin = sys.executable
    train_script = os.path.join(ROSPUG_ROOT, "scripts/rsl_rl/train.py")
    
    cmd = [
        python_bin, train_script,
        "--task=Template-Rospug-Direct-v0",
        f"--num_envs={args.num_envs}",
        f"--max_iterations={args.max_iterations}",
        f"--seed={args.seed}",
        "--experiment_name=rospug_phase2",
        f"--run_name={arm_name}_seed_{args.seed}",
    ]

    print(f"\n[Phase 2] Launching training for Arm: {arm_name} | Seed: {args.seed}...")
    print(f"Command: {' '.join(cmd)}\n")

    # 3. Execute training
    env = os.environ.copy()
    ret = subprocess.run(cmd, cwd=ROSPUG_ROOT, env=env)
    
    if ret.returncode != 0:
        print(f"[ERROR] Training failed with return code {ret.returncode}")
        sys.exit(ret.returncode)

    print(f"\n[Phase 2] Training complete for {arm_name} (Seed {args.seed})!")


if __name__ == "__main__":
    main()
