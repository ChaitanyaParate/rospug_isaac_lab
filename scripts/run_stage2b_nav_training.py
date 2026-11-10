#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_stage2b_nav_training.py -- Train High-Level Navigation & Obstacle Avoidance Policy
=====================================================================================
Trains the Stage 2B High-Level Navigation Policy (PPO) in Isaac Lab using
the Industrial Assets Pack (Cardbox A/B/C + MetalFencing) and procedural obstacles.
The trained Stage 1 Omnidirectional CPG-RL policy (model_1200.pt) remains frozen at 20 Hz,
while the navigation agent learns 4 Hz velocity control [cmd_vx, cmd_vy, cmd_wz]
conditioned on 36-sector 2D LiDAR ranges, goal vectors, and IMU attitude.

Usage:
  # Fast headless training:
  /home/chaitanya/isaacsim-env/bin/python scripts/run_stage2b_nav_training.py --headless --num_envs 512

  # Interactive visualization during training:
  /home/chaitanya/isaacsim-env/bin/python scripts/run_stage2b_nav_training.py --num_envs 32 --viz newton
"""

import argparse
import os
import subprocess
import sys

ROSPUG_ROOT = "/home/chaitanya/rospug"


def main():
    parser = argparse.ArgumentParser(description="ROSpug Stage 2B Navigation Policy Trainer")
    parser.add_argument("--num_envs", type=int, default=512, help="Number of parallel environments (default: 512)")
    parser.add_argument("--max_iterations", type=int, default=1500, help="Total PPO iterations (default: 1500)")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed (default: 2026)")
    parser.add_argument(
        "--run_name",
        type=str,
        default="nav_stage2b_industrial_seed_2026",
        help="Run name suffix",
    )
    parser.add_argument("--learning_rate", type=float, default=3.0e-4, help="PPO learning rate")
    parser.add_argument("--entropy_coef", type=float, default=0.008, help="Entropy coefficient")
    parser.add_argument("--desired_kl", type=float, default=0.010, help="Adaptive KL target")
    parser.add_argument("--resume", action="store_true", default=False, help="Resume/fine-tune from a saved run checkpoint")
    parser.add_argument("--load_run", type=str, default=None, help="Run folder name under logs/rsl_rl/rospug_nav_stage2b")
    parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint file name (e.g. model_500.pt)")
    parser.add_argument("--std_cap", type=float, default=None, help="Optional cap on resumed actor std_param")
    parser.add_argument("--headless", action="store_true", default=False, help="Run headless")
    parser.add_argument("--viz", type=str, default=None, help="Visualizer backend (e.g. newton)")
    args = parser.parse_args()

    python_bin = sys.executable
    train_script = os.path.join(ROSPUG_ROOT, "scripts", "rsl_rl", "train.py")

    print("==========================================================================")
    print("  ROSpug Stage 2B: High-Level Navigation & Obstacle Avoidance Training")
    print("==========================================================================")
    print(f"  Task Name        : Template-Rospug-Nav-Direct-v0")
    print(f"  Max Iterations   : {args.max_iterations}")
    print(f"  Num Environments : {args.num_envs}")
    print(f"  Random Seed      : {args.seed}")
    print(f"  Output Run Name  : {args.run_name}")
    print(f"  Hyperparameters  : lr={args.learning_rate} | entropy={args.entropy_coef} | kl={args.desired_kl}")
    print("==========================================================================\n")

    cmd = [
        python_bin,
        train_script,
        "--task=Template-Rospug-Nav-Direct-v0",
        f"--num_envs={args.num_envs}",
        f"--max_iterations={args.max_iterations}",
        f"--seed={args.seed}",
        "--experiment_name=rospug_nav_stage2b",
        f"--run_name={args.run_name}",
        f"agent.algorithm.learning_rate={args.learning_rate}",
        f"agent.algorithm.entropy_coef={args.entropy_coef}",
        f"agent.algorithm.desired_kl={args.desired_kl}",
    ]
    if args.resume:
        cmd.append("--resume")
    if args.load_run:
        cmd.append(f"--load_run={args.load_run}")
    if args.checkpoint:
        cmd.append(f"--checkpoint={args.checkpoint}")
    if args.std_cap is not None:
        cmd.append(f"--std_cap={args.std_cap}")
    if args.headless:
        cmd.append("--headless")
    elif args.viz:
        cmd.extend(["--viz", args.viz])

    env = os.environ.copy()
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("OMP_NUM_THREADS", "1")
    ret = subprocess.run(cmd, cwd=ROSPUG_ROOT, env=env)
    if ret.returncode != 0:
        print(f"[ERROR] Stage 2B training failed with return code {ret.returncode}")
        sys.exit(ret.returncode)

    print("\n[SUCCESS] Stage 2B Navigation Training Complete!")
    print(f"Run logs saved to: logs/rsl_rl/rospug_nav_stage2b/*{args.run_name}*")


if __name__ == "__main__":
    main()

