#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
collect_ve_data_isaac.py -- VE Dataset Collector (Isaac Lab)
=============================================================
Rolls out the current PMTG policy inside Isaac Lab and collects
proprioceptive history windows for training the SYNLOCO-VE velocity estimator.

Feature vector per step (50-dim):
  obs[6:9]   = angular velocity (clipped in env at ±5 rad/s during training)
  obs[9:12]  = projected gravity in body frame
  obs[12:24] = joint positions (relative to default)
  obs[24:36] = joint velocities
  obs[36:48] = previous action (12-dim PMTG: thigh_amp + hip_signed + calf_amp)
  obs[48:56] = CPG phase sin/cos x 4 thighs

Label (3-dim): root_lin_vel_b (clean, no noise) - ground truth vx, vy, vz

Usage (from ~/rospug):
  ./isaaclab.sh -p ~/rospug-cpg-rl/pug_rl/collect_ve_data_isaac.py \\
      --n_steps 500000 --output ~/rospug-cpg-rl/pug_rl/ve_dataset/ --hist_len 50

  # 30-step version:
  ./isaaclab.sh -p ~/rospug-cpg-rl/pug_rl/collect_ve_data_isaac.py \\
      --n_steps 500000 --output ~/rospug-cpg-rl/pug_rl/ve_dataset_h30/ --hist_len 30
"""

import argparse
import os
import sys
import numpy as np
from collections import deque

import torch

# ---- Arg parse BEFORE AppLauncher ----------------------------------------
parser = argparse.ArgumentParser(description="Collect VE training data from Isaac Lab")
parser.add_argument("--n_steps",  type=int, default=500_000)
parser.add_argument("--output",   type=str, default=os.path.join(os.path.dirname(__file__), "ve_dataset"))
parser.add_argument("--hist_len", type=int, default=50,  help="Proprioceptive history window length")
parser.add_argument("--num_envs", type=int, default=64,  help="Parallel envs")
parser.add_argument("--task", type=str, default="Template-Rospug-Direct-v0", help="Task name")
parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint .pt")

from isaaclab.app import AppLauncher
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
args_cli.headless = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ---- Safe imports after Isaac Sim launch ---------------------------------
from rospug.tasks.direct.rospug.rospug_env import RospugEnv
from rospug.tasks.direct.rospug.rospug_env_cfg import RospugEnvCfg
import gymnasium as gym
import rospug.tasks
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from rsl_rl.runners import OnPolicyRunner
from rospug.tasks.direct.rospug.agents.rsl_rl_ppo_cfg import PPORunnerCfg
from isaaclab.envs import DirectRLEnvCfg

# ---- Constants -----------------------------------------------------------
# VE input: obs[6:60] (exclude cmd_vel[0:3] and lin_vel[3:6] - that's what we estimate)
OBS_VE_SLICE = slice(6, 60)
OBS_VE_DIM   = 54   # ang_vel(3) + gravity(3) + joint_pos(12) + joint_vel(12) + prev_act(16) + cpg_phase(8)
LABEL_DIM    = 3    # vx, vy, vz


def main():
    HIST_LEN = args_cli.hist_len
    N_STEPS  = args_cli.n_steps
    N_ENVS   = args_cli.num_envs

    os.makedirs(args_cli.output, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"[VE Collector] hist_len={HIST_LEN}  obs_dim={OBS_VE_DIM}  input_dim={HIST_LEN * OBS_VE_DIM}")
    print(f"[VE Collector] n_steps={N_STEPS:,}  n_envs={N_ENVS}  device={device}")
    print(f"[VE Collector] Output: {args_cli.output}")

    # Build env via gym to ensure wrappers are applied correctly
    env_cfg = RospugEnvCfg()
    env_cfg.scene.num_envs = N_ENVS
    
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode=None)
    env = RslRlVecEnvWrapper(env, clip_actions=1.0)
    
    # Load policy
    agent_cfg = PPORunnerCfg()
    
    # Handle RSL-RL version deprecations (fixes 'stochastic' unexpected keyword argument)
    from importlib import metadata
    from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg
    installed_version = metadata.version("rsl-rl-lib")
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)

    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=device)
    runner.load(args_cli.checkpoint)
    policy = runner.get_inference_policy(device=device)

    obs, _ = env.reset()
    # RslRlVecEnvWrapper returns a flat tensor obs, not a dict. (N_ENVS, 56)


    # Rolling history buffer per env, pre-padded with zeros
    history_buf = deque(
        [torch.zeros(N_ENVS, OBS_VE_DIM, device=device) for _ in range(HIST_LEN)],
        maxlen=HIST_LEN,
    )

    # Pre-allocate memory-mapped numpy arrays to prevent OOM on 1M+ steps (writes directly to disk)
    x_path = os.path.join(args_cli.output, "X_train.npy")
    y_path = os.path.join(args_cli.output, "Y_train.npy")
    X = np.lib.format.open_memmap(x_path, mode='w+', dtype=np.float32, shape=(N_STEPS, HIST_LEN * OBS_VE_DIM))
    Y = np.lib.format.open_memmap(y_path, mode='w+', dtype=np.float32, shape=(N_STEPS, LABEL_DIM))
    collected = 0

    with torch.inference_mode():
        while collected < N_STEPS:
            # Push current proprioceptive frame into history
            policy_obs = obs["policy"] if hasattr(obs, "keys") else obs
            prop_frame = policy_obs[:, OBS_VE_SLICE].clone()  # (N_ENVS, 50)
            history_buf.append(prop_frame)

            # Stack oldest->newest: (N_ENVS, HIST_LEN, OBS_VE_DIM) -> flatten
            window = torch.stack(list(history_buf), dim=1)             # (N, H, 50)
            X_flat = window.reshape(N_ENVS, HIST_LEN * OBS_VE_DIM)    # (N, H*50)

            # Ground-truth velocity label (no noise - clean sim value)
            true_vel = env.unwrapped.robot.data.root_lin_vel_b.clone()           # (N_ENVS, 3)

            # Insert into pre-allocated numpy arrays
            end_idx = min(collected + N_ENVS, N_STEPS)
            valid_envs = end_idx - collected
            
            X[collected:end_idx] = X_flat[:valid_envs].cpu().numpy()
            Y[collected:end_idx] = true_vel[:valid_envs].cpu().numpy()
            collected += N_ENVS

            # Step using the loaded policy
            action = policy(obs).detach()
            obs, _, _, _ = env.step(action)

            if collected % (N_ENVS * 500) == 0:
                print(f"  {collected:,} / {N_STEPS:,}  ({100*collected/N_STEPS:.1f}%)")

    # Flush memory-mapped files to disk
    X.flush()
    Y.flush()

    print(f"\n[VE Collector] Saved X={X.shape} -> {x_path}")
    print(f"[VE Collector] Saved Y={Y.shape} -> {y_path}")
    print(f"[VE Collector] Label stats:")
    print(f"  vx: mean={Y[:,0].mean():.3f}  std={Y[:,0].std():.3f}  min={Y[:,0].min():.3f}  max={Y[:,0].max():.3f}")
    print(f"  vy: mean={Y[:,1].mean():.3f}  std={Y[:,1].std():.3f}")
    print(f"  vz: mean={Y[:,2].mean():.3f}  std={Y[:,2].std():.3f}")
    print("[VE Collector] Done.")

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
