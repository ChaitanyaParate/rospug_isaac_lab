#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 1: Omnidirectional CPG-RL Scratch Training Runner (Option 1 + Option 2)
=============================================================================
Trains a fresh policy from Iteration 0 with the Kinematic CPG Differential Steering
and Lateral Crabbing Prior in Isaac Lab (vx in [0.0, 0.28], vy in [-0.08, 0.08],
yaw in [-0.45, 0.45]).

Usage:
  /home/chaitanya/isaacsim-env/bin/python scripts/run_arm1_scratch_omni.py --headless
"""

import os
import sys
import argparse
import subprocess

ROSPUG_ROOT = "/home/chaitanya/rospug"


def main():
    parser = argparse.ArgumentParser(
        description="ROSpug Stage 1 Omnidirectional CPG-RL Scratch Trainer"
    )
    parser.add_argument(
        "--num_envs", type=int, default=4096, help="Number of parallel environments"
    )
    parser.add_argument(
        "--max_iterations",
        type=int,
        default=3500,
        help="Total iterations to train from scratch (default: 3500)",
    )
    parser.add_argument("--seed", type=int, default=2026, help="Random seed")
    parser.add_argument(
        "--run_name",
        type=str,
        default="arm1_omni_kinematic_scratch_seed_2026",
        help="Run name suffix",
    )
    parser.add_argument(
        "--entropy_coef",
        type=float,
        default=0.005,
        help="Entropy bonus for scratch training",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=3.0e-4,
        help="PPO initial learning rate",
    )
    parser.add_argument(
        "--desired_kl",
        type=float,
        default=0.010,
        help="Adaptive-LR KL target",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        default=True,
        help="Run headless (default: True)",
    )
    args = parser.parse_args()

    python_bin = sys.executable
    train_script = os.path.join(ROSPUG_ROOT, "scripts/rsl_rl/train.py")

    print("=================================================================")
    print("  ROSpug Stage 1: Omnidirectional CPG-RL Scratch Training")
    print("=================================================================")
    print(f"  Max iterations   : {args.max_iterations} (from iteration 0)")
    print(f"  Envs / Seed      : {args.num_envs} / {args.seed}")
    print(f"  Output Run Name  : {args.run_name}")
    print(
        f"  PPO overrides    : entropy_coef={args.entropy_coef} lr={args.learning_rate} desired_kl={args.desired_kl}"
    )
    print("=================================================================\n")

    cmd = [
        python_bin,
        train_script,
        "--task=Template-Rospug-Direct-v0",
        f"--num_envs={args.num_envs}",
        f"--max_iterations={args.max_iterations}",
        f"--seed={args.seed}",
        "--experiment_name=rospug_phase2",
        f"--run_name={args.run_name}",
        f"agent.algorithm.entropy_coef={args.entropy_coef}",
        f"agent.algorithm.learning_rate={args.learning_rate}",
        f"agent.algorithm.desired_kl={args.desired_kl}",
    ]
    if args.headless:
        cmd.append("--headless")

    env = os.environ.copy()
    ret = subprocess.run(cmd, cwd=ROSPUG_ROOT, env=env)
    if ret.returncode != 0:
        print(f"[ERROR] Scratch training failed with return code {ret.returncode}")
        sys.exit(ret.returncode)

    print("\n[SUCCESS] Stage 1 Omnidirectional Scratch Training complete!")
    print(f"Run output located in logs/rsl_rl/rospug_phase2/*{args.run_name}*")


if __name__ == "__main__":
    main()

