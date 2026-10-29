#!/usr/bin/env python3
"""Standalone exporter for Phase 2 trained policies to ONNX + external data + TorchScript.

Exports policy models directly without requiring an Isaac Sim simulation instance.
Produces:
    - exported/policy.onnx
    - exported/policy.onnx.data
    - exported/policy.pt

Matches the deployment format of /home/chaitanya/rospug/logs/rsl_rl/rospug_cpg_rl/2026-10-26_11-12-34/exported.

Usage:
    # Export a specific run:
    python3 scripts/export_phase2_onnx.py --run arm4_fully_matched_treatment_seed_101

    # Export all Phase 2 runs:
    python3 scripts/export_phase2_onnx.py --all

    # Export and deploy top treatment model (Arm 4 seed 101) to rospug-cpg-rl:
    python3 scripts/export_phase2_onnx.py --run arm4_fully_matched_treatment_seed_101 --deploy
"""

import argparse
import glob
import os
import shutil
import sys
import torch
from tensordict import TensorDict
from rsl_rl.models.mlp_model import MLPModel

PHASE2_LOGS_DIR = "/home/chaitanya/rospug/logs/rsl_rl/rospug_phase2"
HARDWARE_EXPORT_DIR = "/home/chaitanya/rospug-cpg-rl/src/pug_bringup/scripts/exported"


def find_latest_checkpoint(run_dir: str) -> str:
    """Find the highest iteration checkpoint (model_*.pt) in a run directory."""
    checkpoints = glob.glob(os.path.join(run_dir, "model_*.pt"))
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoint model_*.pt found in {run_dir}")

    def get_iter(path):
        fname = os.path.basename(path)
        num = fname.replace("model_", "").replace(".pt", "")
        return int(num) if num.isdigit() else -1

    return max(checkpoints, key=get_iter)


def export_checkpoint(checkpoint_path: str, output_dir: str, verbose: bool = False):
    """Export checkpoint to policy.onnx (+ policy.onnx.data) and policy.pt."""
    os.makedirs(output_dir, exist_ok=True)
    onnx_path = os.path.join(output_dir, "policy.onnx")
    jit_path = os.path.join(output_dir, "policy.pt")

    # Reconstruct actor architecture matching PPORunnerCfg
    obs = TensorDict({"policy": torch.zeros(1, 60)}, batch_size=[1])
    obs_groups = {"actor": ["policy"]}
    dist_cfg = {"class_name": "GaussianDistribution", "init_std": 1.0}

    actor = MLPModel(
        obs=obs,
        obs_groups=obs_groups,
        obs_set="actor",
        output_dim=16,
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=dist_cfg,
    )

    ckpt = torch.load(checkpoint_path, map_location="cpu")
    actor.load_state_dict(ckpt["actor_state_dict"])
    actor.eval()

    # 1. Export ONNX (with external weights data file)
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

    # Also mirror into run directory root so the onnx files reside directly in respective run folders
    parent_dir = os.path.dirname(output_dir)
    if os.path.basename(output_dir) == "exported" and os.path.isdir(parent_dir):
        for item in ["policy.onnx", "policy.onnx.data", "policy.pt"]:
            src = os.path.join(output_dir, item)
            dst = os.path.join(parent_dir, item)
            if os.path.exists(src):
                shutil.copy2(src, dst)
        print(f"  [MIRRORED] -> {parent_dir}")

    # List outputs and file sizes
    files = sorted(os.listdir(output_dir))
    print(f"  [EXPORTED] -> {output_dir}")
    for f in files:
        fpath = os.path.join(output_dir, f)
        print(f"    - {f} ({os.path.getsize(fpath):,} bytes)")



def deploy_to_hardware(source_exported_dir: str, target_dir: str = HARDWARE_EXPORT_DIR):
    """Deploy policy.onnx, policy.onnx.data, and policy.pt to hardware bringup folder."""
    if not os.path.exists(target_dir):
        os.makedirs(target_dir, exist_ok=True)

    # Backup existing policy if present
    existing_onnx = os.path.join(target_dir, "policy.onnx")
    if os.path.exists(existing_onnx):
        backup_dir = os.path.join(target_dir, "backup_prev")
        os.makedirs(backup_dir, exist_ok=True)
        for item in ["policy.onnx", "policy.onnx.data", "policy.pt"]:
            src = os.path.join(target_dir, item)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(backup_dir, item))
        print(f"  [BACKUP] Saved previous hardware policy to {backup_dir}")

    # Copy new files
    for item in ["policy.onnx", "policy.onnx.data", "policy.pt"]:
        src = os.path.join(source_exported_dir, item)
        if os.path.exists(src):
            dst = os.path.join(target_dir, item)
            shutil.copy2(src, dst)
            print(f"  [DEPLOYED] {item} -> {dst}")


def main():
    parser = argparse.ArgumentParser(description="Export Phase 2 checkpoints to ONNX + external data.")
    parser.add_argument("--run", type=str, default=None, help="Name or substring of run directory to export")
    parser.add_argument("--checkpoint", type=str, default=None, help="Specific checkpoint path")
    parser.add_argument("--all", action="store_true", help="Export all runs in Phase 2 logs directory")
    parser.add_argument("--deploy", action="store_true", help="Deploy exported files to rospug-cpg-rl hardware directory")
    args = parser.parse_args()

    if args.checkpoint:
        run_dir = os.path.dirname(args.checkpoint)
        export_dir = os.path.join(run_dir, "exported")
        print(f"Exporting checkpoint: {args.checkpoint}")
        export_checkpoint(args.checkpoint, export_dir)
        if args.deploy:
            deploy_to_hardware(export_dir)
        return

    run_dirs = sorted(glob.glob(os.path.join(PHASE2_LOGS_DIR, "*")))
    run_dirs = [d for d in run_dirs if os.path.isdir(d)]

    if args.all:
        print(f"Found {len(run_dirs)} runs in {PHASE2_LOGS_DIR}. Exporting all...")
        for r in run_dirs:
            print(f"\nProcessing: {os.path.basename(r)}")
            try:
                ckpt = find_latest_checkpoint(r)
                export_checkpoint(ckpt, os.path.join(r, "exported"))
            except Exception as e:
                print(f"  [ERROR] Failed to export {r}: {e}")
        return

    if args.run:
        matched = [d for d in run_dirs if args.run in os.path.basename(d)]
        if not matched:
            print(f"Error: No run directory matched substring '{args.run}'")
            sys.exit(1)
        for r in matched:
            print(f"\nProcessing: {os.path.basename(r)}")
            ckpt = find_latest_checkpoint(r)
            export_dir = os.path.join(r, "exported")
            export_checkpoint(ckpt, export_dir)
            if args.deploy:
                deploy_to_hardware(export_dir)
        return

    # Default: export top treatment (arm4 seed 101) and baseline control (arm1 seed 42)
    print("No specific run provided. Exporting top treatment (Arm 4 seed 101) and baseline (Arm 1 seed 42):")
    targets = [
        "arm4_fully_matched_treatment_seed_101",
        "arm1_nominal_baseline_seed_42",
    ]
    for target in targets:
        matched = [d for d in run_dirs if target in os.path.basename(d)]
        if matched:
            r = matched[0]
            print(f"\nProcessing: {os.path.basename(r)}")
            ckpt = find_latest_checkpoint(r)
            export_dir = os.path.join(r, "exported")
            export_checkpoint(ckpt, export_dir)


if __name__ == "__main__":
    main()
