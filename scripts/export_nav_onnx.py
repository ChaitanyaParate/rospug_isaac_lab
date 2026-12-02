#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
export_nav_onnx.py -- Export Stage 2B Navigation Policy to ONNX & TorchScript
=============================================================================
Exports trained checkpoints from logs/rsl_rl/rospug_nav_stage2b to:
  - exported/highlevel_nav_policy.onnx
  - exported/highlevel_nav_policy.pt

Optionally deploys to the ROS workspace (/home/chaitanya/rospug-cpg-rl/src/pug_bringup/scripts/exported/).

Usage:
  # Export the latest checkpoint:
  python3 scripts/export_nav_onnx.py

  # Export and deploy directly to hardware workspace:
  python3 scripts/export_nav_onnx.py --deploy
"""

import argparse
import glob
import os
import shutil
import sys
import torch
from rsl_rl.models.mlp_model import MLPModel
from tensordict import TensorDict

NAV_LOGS_DIR = "/home/chaitanya/rospug/logs/rsl_rl/rospug_nav_stage2b"
HARDWARE_EXPORT_DIR = "/home/chaitanya/rospug-cpg-rl/src/pug_bringup/scripts/exported_high_level_control"


def find_latest_checkpoint(run_filter: str | None = None) -> str:
    run_dirs = sorted(glob.glob(os.path.join(NAV_LOGS_DIR, "*")), key=os.path.getmtime, reverse=True)
    if run_filter:
        run_dirs = [d for d in run_dirs if run_filter in os.path.basename(d)]
    if not run_dirs:
        raise FileNotFoundError(f"No run directories found in {NAV_LOGS_DIR}")

    for r in run_dirs:
        ckpts = glob.glob(os.path.join(r, "model_*.pt"))
        if ckpts:
            def get_iter(p):
                fname = os.path.basename(p)
                num = fname.replace("model_", "").replace(".pt", "")
                return int(num) if num.isdigit() else -1
            return max(ckpts, key=get_iter)

    raise FileNotFoundError(f"No model_*.pt checkpoint found under {NAV_LOGS_DIR}")


def export_nav_policy(checkpoint_path: str, output_dir: str, verbose: bool = False):
    os.makedirs(output_dir, exist_ok=True)
    onnx_path = os.path.join(output_dir, "highlevel_nav_policy.onnx")
    jit_path = os.path.join(output_dir, "highlevel_nav_policy.pt")

    # High-level actor architecture: 48 obs -> [256, 128, 64] -> 3 actions
    obs = TensorDict({"policy": torch.zeros(1, 48)}, batch_size=[1])
    obs_groups = {"actor": ["policy"]}
    dist_cfg = {"class_name": "GaussianDistribution", "init_std": 0.7}

    actor = MLPModel(
        obs=obs,
        obs_groups=obs_groups,
        obs_set="actor",
        output_dim=3,
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=dist_cfg,
    )

    ckpt = torch.load(checkpoint_path, map_location="cpu")
    actor.load_state_dict(ckpt["actor_state_dict"])
    actor.eval()

    # 1. Export ONNX
    onnx_model = actor.as_onnx(verbose=verbose)
    onnx_model.eval()

    torch.onnx.export(
        onnx_model,
        onnx_model.get_dummy_inputs(),
        onnx_path,
        export_params=True,
        opset_version=18,
        verbose=verbose,
        input_names=onnx_model.input_names,
        output_names=onnx_model.output_names,
    )

    # 2. Export TorchScript JIT
    jit_model = actor.as_jit()
    jit_model.to("cpu")
    traced_model = torch.jit.script(jit_model)
    traced_model.save(jit_path)

    # Mirror into run directory root
    parent_dir = os.path.dirname(output_dir)
    if os.path.basename(output_dir) == "exported" and os.path.isdir(parent_dir):
        for item in ["highlevel_nav_policy.onnx", "highlevel_nav_policy.onnx.data", "highlevel_nav_policy.pt"]:
            src = os.path.join(output_dir, item)
            dst = os.path.join(parent_dir, item)
            if os.path.exists(src):
                shutil.copy2(src, dst)

    print(f"\n[SUCCESS] Exported Stage 2B Navigation Policy to: {output_dir}")
    for f in sorted(os.listdir(output_dir)):
        fpath = os.path.join(output_dir, f)
        print(f"  - {f:30s} ({os.path.getsize(fpath):,} bytes)")

    return output_dir


def deploy_to_hardware(source_exported_dir: str, target_dir: str = HARDWARE_EXPORT_DIR):
    os.makedirs(target_dir, exist_ok=True)
    print(f"\n[DEPLOYED] Copying Stage 2B high-level policy files to ROS hardware package:")
    for item in ["highlevel_nav_policy.onnx", "highlevel_nav_policy.onnx.data", "highlevel_nav_policy.pt"]:
        src = os.path.join(source_exported_dir, item)
        if os.path.exists(src):
            dst = os.path.join(target_dir, item)
            shutil.copy2(src, dst)
            print(f"  -> {dst} ({os.path.getsize(dst):,} bytes)")


def main():
    parser = argparse.ArgumentParser(description="Export Stage 2B High-Level Navigation Policy to ONNX")
    parser.add_argument("--checkpoint", type=str, default=None, help="Explicit path to model_*.pt")
    parser.add_argument("--run", type=str, default=None, help="Run name filter substring")
    parser.add_argument("--output_dir", type=str, default=None, help="Explicit target directory for exported model files")
    parser.add_argument("--deploy", action="store_true", help="Deploy exported ONNX to rospug-cpg-rl exported_high_level_control")
    parser.add_argument("--deploy_dir", type=str, default=HARDWARE_EXPORT_DIR, help="ROS workspace target directory")
    args = parser.parse_args()

    ckpt_path = args.checkpoint if args.checkpoint else find_latest_checkpoint(args.run)
    run_dir = os.path.dirname(ckpt_path)
    output_dir = args.output_dir if args.output_dir else os.path.join(run_dir, "exported")

    print(f"Exporting checkpoint: {ckpt_path}")
    export_nav_policy(ckpt_path, output_dir)

    if args.deploy or args.output_dir != args.deploy_dir:
        target_dir = args.deploy_dir
        if args.output_dir and os.path.abspath(args.output_dir) == os.path.abspath(target_dir):
            pass  # Already exported directly to target_dir
        elif args.deploy:
            deploy_to_hardware(output_dir, target_dir)


if __name__ == "__main__":
    main()

