#!/usr/bin/env python3
"""Create model_2999_omni_init.pt from the Arm 1 seed 2026 checkpoint.

Why: the baseline was trained with vy = yaw = 0, so the observation normalizer
has std = 0 on channels 1, 2, 4 (command vy / yaw, lin_vel vy). With eps ~ 0.01
a yaw command of 0.45 would be fed to the network as ~45, and those input
weights never received gradient. This script
  1. sets normalizer mean/var/std on channels 0..4 to the new command
     distribution (actor and critic), and
  2. zeroes the first-layer weight columns of the formerly-constant channels
     (1, 2, 4) so the initial policy is identical to Arm 1 on straight commands.
"""
import os
import sys
import torch

SRC = "/home/chaitanya/rospug/logs/rsl_rl/rospug_phase2/2026-10-28_16-39-28_arm1_nominal_baseline_seed_2026"
IN, OUT = "model_2999.pt", "model_2999_omni_init.pt"
NEW_CH = [1, 2, 4]


TASK_DIR = "/home/chaitanya/rospug/source/rospug/rospug/tasks/direct/rospug"


def sample_cmds(n=400000):
    """Sample with the exact sampler + ranges used by the environment (no Isaac Lab import)."""
    import ast
    import importlib.util
    spec = importlib.util.spec_from_file_location("command_sampling", os.path.join(TASK_DIR, "command_sampling.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg = {}
    for node in ast.parse(open(os.path.join(TASK_DIR, "rospug_env_cfg.py")).read()).body:
        if isinstance(node, ast.ClassDef) and node.name == "RospugEnvCfg":
            for st in node.body:
                if isinstance(st, ast.AnnAssign) and st.target.id.startswith("cmd_"):
                    cfg[st.target.id] = ast.literal_eval(st.value)
    g = torch.Generator().manual_seed(0)
    c = mod.sample_commands(
        n, vx_range=cfg["cmd_vx_range"], vy_range=cfg["cmd_vy_range"], yaw_range=cfg["cmd_yaw_range"],
        mode_probs=cfg["cmd_mode_probs"], pivot_fraction=cfg["cmd_pivot_fraction"], generator=g,
    )
    return c[:, 0], c[:, 1], c[:, 2]


def main():
    ck = torch.load(os.path.join(SRC, IN), map_location="cpu", weights_only=False)
    vx, vy, yaw = sample_cmds()
    stats = {0: vx, 1: vy, 2: yaw, 3: vx, 4: vy}  # obs[0:3]=cmd, obs[3:6]=(vx, vy, 0)
    for name in ("actor_state_dict", "critic_state_dict"):
        sd = ck[name]
        for ch, x in stats.items():
            sd["obs_normalizer._mean"][0, ch] = x.mean()
            sd["obs_normalizer._var"][0, ch] = x.var()
            sd["obs_normalizer._std"][0, ch] = x.std()
        w = sd["mlp.0.weight"]
        for ch in NEW_CH:
            w[:, ch] = 0.0
        print(f"{name}: patched normalizer ch{list(stats)} and zeroed first-layer cols {NEW_CH}")
    # Adam moments for the zeroed columns are stale; keep optimizer state (shapes unchanged).
    torch.save(ck, os.path.join(SRC, OUT))
    print("saved", os.path.join(SRC, OUT))


if __name__ == "__main__":
    sys.exit(main())

