#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 1: Omnidirectional CPG-RL Fine-Tuning Runner
=================================================
Fine-tunes the best hardware-verified checkpoint (Arm 1 Seed 2026) for
omnidirectional velocity tracking (vx in [0.0, 0.28], vy in [-0.08, 0.08],
yaw in [-0.45, 0.45]) in Isaac Lab.

Usage:
  /home/chaitanya/isaacsim-env/bin/python scripts/run_arm1_omni_finetune.py
"""

import os
import sys
import argparse
import subprocess

ROSPUG_ROOT = "/home/chaitanya/rospug"
BASE_CHECKPOINT_DIR = "2026-10-28_16-39-28_arm1_nominal_baseline_seed_2026"
BASE_CHECKPOINT_NAME = (
    "model_2999_omni_init.pt"  # created by scripts/prepare_omni_checkpoint.py
)


def main():
    parser = argparse.ArgumentParser(
        description="ROSpug Stage 1 Omnidirectional Fine-Tuner"
    )
    parser.add_argument(
        "--num_envs", type=int, default=4096, help="Number of parallel environments"
    )
    parser.add_argument(
        "--finetune_iterations",
        type=int,
        default=3000,
        help="Number of fine-tuning iterations to train (start 3000 -> 5000)",
    )
    parser.add_argument("--seed", type=int, default=2026, help="Seed matching base run")
    parser.add_argument(
        "--run_name",
        type=str,
        default="arm1_omni_v2_seed_2026",
        help="Run name suffix",
    )
    # Fine-tune PPO overrides. The first attempt (entropy_coef=0.0225, lr=3e-4) diverged:
    # Adam followed the constant entropy-bonus gradient and action std climbed 0.05 -> 3.8.
    parser.add_argument("--entropy_coef", type=float, default=0.0, help="Entropy bonus (0 = off; policy is already converged)")
    parser.add_argument("--learning_rate", type=float, default=1.0e-4, help="PPO learning rate for fine-tuning")
    parser.add_argument("--desired_kl", type=float, default=0.008, help="Adaptive-LR KL target")
    args = parser.parse_args()

    python_bin = sys.executable
    train_script = os.path.join(ROSPUG_ROOT, "scripts/rsl_rl/train.py")
    ckpt_path = os.path.join(
        ROSPUG_ROOT,
        "logs/rsl_rl/rospug_phase2",
        BASE_CHECKPOINT_DIR,
        BASE_CHECKPOINT_NAME,
    )

    if not os.path.exists(ckpt_path):
        print(
            "[INFO] Preparing omni-init checkpoint (normalizer + input-weight patch) ..."
        )
        subprocess.run(
            [
                python_bin,
                os.path.join(ROSPUG_ROOT, "scripts/prepare_omni_checkpoint.py"),
            ],
            check=True,
        )
    if not os.path.exists(ckpt_path):
        print(f"[ERROR] Base checkpoint not found at: {ckpt_path}")
        sys.exit(1)

    print("=================================================================")
    print("  ROSpug Stage 1: Omnidirectional CPG-RL Fine-Tuning")
    print("=================================================================")
    print(f"  Base checkpoint : {ckpt_path}")
    print(
        f"  Fine-tune iters  : {args.finetune_iterations} (target total: 3000 + {args.finetune_iterations} = {3000 + args.finetune_iterations})"
    )
    print(f"  Envs / Seed      : {args.num_envs} / {args.seed}")
    print(f"  Output Run Name  : {args.run_name}")
    print(f"  PPO overrides    : entropy_coef={args.entropy_coef} lr={args.learning_rate} desired_kl={args.desired_kl}")
    print("=================================================================\n")

    cmd = [
        python_bin,
        train_script,
        "--task=Template-Rospug-Direct-v0",
        f"--num_envs={args.num_envs}",
        f"--max_iterations={args.finetune_iterations}",
        f"--seed={args.seed}",
        "--experiment_name=rospug_phase2",
        f"--run_name={args.run_name}",
        "--resume",
        f"--load_run={BASE_CHECKPOINT_DIR}",
        f"--checkpoint={BASE_CHECKPOINT_NAME}",
        f"agent.algorithm.entropy_coef={args.entropy_coef}",
        f"agent.algorithm.learning_rate={args.learning_rate}",
        f"agent.algorithm.desired_kl={args.desired_kl}",
    ]

    env = os.environ.copy()
    ret = subprocess.run(cmd, cwd=ROSPUG_ROOT, env=env)
    if ret.returncode != 0:
        print(f"[ERROR] Fine-tuning failed with return code {ret.returncode}")
        sys.exit(ret.returncode)

    print("\n[SUCCESS] Stage 1 Omnidirectional Fine-Tuning complete!")
    print(f"Run output located in logs/rsl_rl/rospug_phase2/*{args.run_name}*")


if __name__ == "__main__":
    main()
