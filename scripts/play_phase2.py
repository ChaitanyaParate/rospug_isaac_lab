#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase 2 Checkpoint Visualizer / Replay Runner
============================================
Automatically configures rospug_env_cfg.py for the chosen arm and launches play.py.

Usage:
  # View Arm 4 (Fully Matched Treatment, Seed 101) with 16 environments in GUI:
  /home/chaitanya/isaacsim-env/bin/python scripts/play_phase2.py --arm arm4 --seed 101

  # View Arm 1 (Nominal Baseline Control, Seed 42):
  /home/chaitanya/isaacsim-env/bin/python scripts/play_phase2.py --arm arm1 --seed 42

  # Record a 500-step video headlessly:
  /home/chaitanya/isaacsim-env/bin/python scripts/play_phase2.py --arm arm4 --seed 101 --video --video_length 500
"""

import os
import sys
import glob
import argparse
import subprocess

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROSPUG_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
LOG_ROOT = os.path.join(ROSPUG_ROOT, "logs/rsl_rl/rospug_phase2")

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


def update_env_cfg(arm_key: str):
    cfg = ARM_CONFIGS[arm_key]
    cfg_file = os.path.join(
        ROSPUG_ROOT, "source/rospug/rospug/tasks/direct/rospug/rospug_env_cfg.py"
    )
    with open(cfg_file, "r") as f:
        lines = f.readlines()

    new_lines = []
    for line in lines:
        if line.strip().startswith("plant_delay_mode:"):
            new_lines.append(
                f'    plant_delay_mode: str = "{cfg["plant_delay_mode"]}"\n'
            )
        elif line.strip().startswith("observer_type:"):
            new_lines.append(f'    observer_type: str = "{cfg["observer_type"]}"\n')
        elif line.strip().startswith("observer_receives_delayed_target:"):
            new_lines.append(
                f'    observer_receives_delayed_target: bool = {cfg["observer_receives_delayed_target"]}\n'
            )
        else:
            new_lines.append(line)

    with open(cfg_file, "w") as f:
        f.writelines(new_lines)
    print(f"[REPLAY] Configured rospug_env_cfg.py for {cfg['name']}")


def find_checkpoint(arm_key: str, seed: int):
    arm_name = ARM_CONFIGS[arm_key]["name"]
    pattern = os.path.join(LOG_ROOT, f"*{arm_name}_seed_{seed}*")
    matching_dirs = sorted(glob.glob(pattern))
    if not matching_dirs:
        raise FileNotFoundError(f"No run directory found matching {pattern}")
    target_dir = matching_dirs[-1]

    for ckpt_name in ["model_2999.pt", "model_3000.pt", "model_2000.pt"]:
        candidate = os.path.join(target_dir, ckpt_name)
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(f"No checkpoint file found in {target_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="ROSpug Phase 2 Checkpoint Replay Runner"
    )
    parser.add_argument(
        "--arm",
        type=str,
        default="arm4",
        choices=list(ARM_CONFIGS.keys()),
        help="Arm to evaluate (default: arm4)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=101,
        choices=[42, 101, 2026, 31415],
        help="Seed checkpoint to load (default: 101)",
    )
    parser.add_argument(
        "--num_envs",
        type=int,
        default=16,
        help="Number of parallel visual environments",
    )
    parser.add_argument(
        "--viz",
        type=str,
        default="newton",
        choices=["newton", "rerun", "viser", "none"],
        help="Visualizer backend to launch GUI (default: newton for Omniverse GUI window)",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Force headless execution without GUI display",
    )
    parser.add_argument("--video", action="store_true", help="Record video headlessly")
    parser.add_argument(
        "--video_length",
        type=int,
        default=500,
        help="Length of recorded video in steps",
    )
    args = parser.parse_args()

    # 1. Update config
    update_env_cfg(args.arm)

    # 2. Locate checkpoint
    ckpt_path = find_checkpoint(args.arm, args.seed)
    print(f"[REPLAY] Loaded checkpoint: {ckpt_path}\n")

    # 3. Assemble command
    python_bin = sys.executable
    play_script = os.path.join(ROSPUG_ROOT, "scripts/rsl_rl/play.py")
    cmd = [
        python_bin,
        play_script,
        "--task=Template-Rospug-Direct-v0",
        f"--num_envs={args.num_envs}",
        f"--checkpoint={ckpt_path}",
    ]

    if args.headless or args.video:
        cmd += ["--viz", "none"]
    else:
        cmd += ["--viz", args.viz]

    if args.video:
        cmd += ["--video", f"--video_length={args.video_length}"]

    print(f"[REPLAY] Executing: {' '.join(cmd)}\n")
    subprocess.run(cmd, cwd=ROSPUG_ROOT)


if __name__ == "__main__":
    main()
