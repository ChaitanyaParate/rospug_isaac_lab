#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
visualize_nav_policy.py -- 3D Interactive Visualizer for Stage 2B Navigation Environment
========================================================================================
Visualizes the ROSpug quadruped inside the Industrial OpenUSD obstacle arena (cardboard
boxes, wooden crates, metal safety fencing, and procedural pillars) with:
  - Live 2D LiDAR RayCaster hit markers (red spheres at z = 0.19m)
  - Dynamic Goal Waypoint markers (glowing green spheres)
  - Stage 1 Frozen Omnidirectional CPG-RL policy (`model_1200.pt` @ 20 Hz)
  - High-Level Navigation Controller (@ 4 Hz):
      * Automatically loads the trained Stage 2B RL checkpoint if available, OR
      * Runs a built-in 36-sector LiDAR reactive goal-seeking preview controller
        when visualizing the environment prior to Stage 2B training.

Usage:
  # Preview environment & autonomous obstacle avoidance in 3D Newton viewport:
  /home/chaitanya/isaacsim-env/bin/python scripts/visualize_nav_policy.py --viz newton --num_envs 4
"""

import os

# Prevent OpenBLAS / SciPy multi-threaded atfork race with Omniverse Kit startup
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import glob
import math
import sys
import time

import gymnasium as gym
import torch
import importlib.metadata as metadata
from rsl_rl.runners import OnPolicyRunner

from isaaclab.envs import DirectMARLEnvCfg, DirectRLEnvCfg, ManagerBasedRLEnvCfg
from isaaclab.utils.seed import configure_seed
from isaaclab.utils.string import list_intersection

from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import (
    add_launcher_args,
    launch_simulation,
    setup_preset_cli,
)
from isaaclab_tasks.utils.hydra import hydra_task_config

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "rsl_rl"))
import cli_args  # isort: skip

import rospug.tasks  # noqa: F401

NAV_LOGS_DIR = "/home/chaitanya/rospug/logs/rsl_rl/rospug_nav_stage2b"


def find_latest_nav_checkpoint(run_filter: str | None = None) -> str | None:
    """Finds the most recent checkpoint in rospug_nav_stage2b, or returns None if not yet trained."""
    if not os.path.isdir(NAV_LOGS_DIR):
        return None

    run_dirs = sorted(glob.glob(os.path.join(NAV_LOGS_DIR, "*")), key=os.path.getmtime, reverse=True)
    if run_filter:
        run_dirs = [d for d in run_dirs if run_filter in os.path.basename(d)]

    for r in run_dirs:
        ckpts = glob.glob(os.path.join(r, "model_*.pt"))
        if ckpts:
            def get_iter(p):
                fname = os.path.basename(p)
                num = fname.replace("model_", "").replace(".pt", "")
                return int(num) if num.isdigit() else -1
            return max(ckpts, key=get_iter)

    return None


def compute_preview_reactive_actions(raw_env) -> torch.Tensor:
    """
    Built-in 36-sector LiDAR reactive obstacle-avoidance controller for environment preview
    prior to Stage 2B RL policy training. Keeps the robot walking forward and steering away
    from obstacles/walls.
    """
    d_c = raw_env.min_front_clr
    d_l = raw_env.min_left_clr
    d_r = raw_env.min_right_clr

    # Nominal forward walk when path is clear
    a_vx = torch.full_like(d_c, 1.0)
    a_vy = torch.zeros_like(d_c)
    a_wz = torch.zeros_like(d_c)

    # Reactive avoidance when front clearance < 0.85m
    avoid_mask = d_c < 0.85
    turn_left = d_l >= d_r
    steer_dir = torch.where(turn_left, torch.full_like(d_c, 1.0), torch.full_like(d_c, -1.0))

    avoid_wz = steer_dir * 1.0
    avoid_vy = steer_dir * 0.4
    avoid_vx = torch.where(d_c < 0.45, torch.full_like(d_c, -0.5), torch.full_like(d_c, 0.4))

    a_vx = torch.where(avoid_mask, avoid_vx, a_vx)
    a_vy = torch.where(avoid_mask, avoid_vy, a_vy)
    a_wz = torch.where(avoid_mask, avoid_wz, a_wz)

    return torch.stack([a_vx, a_vy, a_wz], dim=-1)


# -- argparse ----------------------------------------------------------------
parser = argparse.ArgumentParser(description="ROSpug Stage 2B Navigation Environment & Policy 3D Visualizer")
parser.add_argument("--num_envs", type=int, default=4, help="Number of simulated robots (default: 4)")
parser.add_argument("--run", type=str, default=None, help="Substring of run name to visualize")
parser.add_argument("--preview", action="store_true", default=False, help="Force reactive preview mode without RL policy")
parser.add_argument("--no_lidar_vis", action="store_true", default=False, help="Hide 3D LiDAR hit markers")
parser.add_argument("--task", type=str, default="Template-Rospug-Nav-Direct-v0", help="Task name")
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point", help="Agent cfg entry point")
parser.add_argument("--seed", type=int, default=42, help="Seed")
parser.add_argument("--episode_length_s", type=float, default=None, help="Episode length in seconds (default: unlimited / 100,000s for visualization)")
parser.add_argument("--no_collision_reset", action="store_true", default=False, help="Disable collision termination resets")
parser.add_argument("--no_reset", action="store_true", default=False, help="Disable all environment resets (timeout, collision, and tilt)")
parser.add_argument("--no_real_time", action="store_true", default=False, help="Run as fast as possible instead of 1x real-time (4 Hz)")

cli_args.add_rsl_rl_args(parser)
add_launcher_args(parser)

# Default to --viz newton for interactive visualizer
if not any(arg.startswith("--viz") or arg.startswith("--visualizer") or arg == "--headless" for arg in sys.argv):
    sys.argv.extend(["--viz", "newton"])

args_cli, remaining_args = setup_preset_cli(parser)
remaining_args = list_intersection(remaining_args, None)
sys.argv = [sys.argv[0]] + remaining_args

installed_version = metadata.version("rsl-rl-lib")


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    """Visualizes the Stage 2B High-Level Navigation Environment and Policy in 3D physics."""
    with launch_simulation(env_cfg, args_cli):
        target_num_envs = args_cli.num_envs if args_cli.num_envs is not None else 4
        agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
        env_cfg.scene.num_envs = target_num_envs

        # Compact 2x2 terrain grid for clear 3D visualization when num_envs <= 8
        if target_num_envs <= 8:
            env_cfg.scene.terrain.terrain_generator.num_rows = 2
            env_cfg.scene.terrain.terrain_generator.num_cols = 2

        # Enable 3D visualization of the 180 2D LiDAR ray hits on Industrial obstacles
        env_cfg.scene.lidar.debug_vis = not args_cli.no_lidar_vis

        # Remove the 40s training episode limit during visual evaluation:
        # Default to continuous roaming (100,000s) so the robot moves indefinitely without resetting.
        if args_cli.episode_length_s is not None:
            env_cfg.episode_length_s = args_cli.episode_length_s
        else:
            env_cfg.episode_length_s = 100000.0  # Unlimited continuous movement

        # Reset overrides for free-form evaluation
        if args_cli.no_collision_reset or args_cli.no_reset:
            env_cfg.collision_dist_threshold = -1.0  # Disable collision termination
        if args_cli.no_reset:
            env_cfg.max_roll_pitch = 100.0  # Disable tilt/fall resets

        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)
        env_cfg.seed = agent_cfg.seed
        env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

        ckpt_path = None
        if not args_cli.preview:
            ckpt_path = args_cli.checkpoint if args_cli.checkpoint else find_latest_nav_checkpoint(args_cli.run)

        env = gym.make(args_cli.task, cfg=env_cfg)
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

        if args_cli.deterministic:
            configure_seed(env_cfg.seed, True)

        policy = None
        if ckpt_path and os.path.isfile(ckpt_path):
            resume_path = os.path.abspath(ckpt_path)
            print(f"\n[INFO] Loading Stage 2B Trained Navigation Checkpoint: {resume_path}")
            runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
            runner.load(resume_path)
            policy = runner.get_inference_policy(device=env.unwrapped.device)
            nav_mode_str = f"Trained Stage 2B RL Policy ({os.path.basename(resume_path)})"
        else:
            nav_mode_str = "Reactive 36-Sector LiDAR Goal-Seeking Preview (Pre-Training)"

        raw = env.unwrapped
        obs = env.get_observations()
        step = 0

        horizon_str = (
            f"{env_cfg.episode_length_s:.0f}s"
            if env_cfg.episode_length_s < 10000
            else "Unlimited / Continuous (40s limit removed)"
        )

        print("\n" + "=" * 78)
        print("     ROSpug STAGE 2B INDUSTRIAL OBSTACLE ENVIRONMENT 3D VISUALIZER")
        print("=" * 78)
        print(f"  Environments : {raw.num_envs} (Industrial OpenUSD Cardbox + MetalFencing + Pillars)")
        print(f"  Low-Level    : Stage 1 Omnidirectional CPG-RL (model_1200.pt @ 20 Hz, frozen)")
        print(f"  High-Level   : {nav_mode_str} (@ 4 Hz)")
        print(f"  Horizon      : {horizon_str}")
        print(f"  3D Markers   : Green Spheres = Goal Waypoints | Red Dots = 2D LiDAR Hits")
        print("=" * 78 + "\n")

        try:
            while True:
                start_time = time.time()
                with torch.inference_mode():
                    if policy is not None:
                        actions = policy(obs)
                    else:
                        actions = compute_preview_reactive_actions(raw)
                    obs, _, dones, _ = env.step(actions)

                dist_w = raw.episode_distance_walked[0].item()
                clr = raw.raw_lidar_min[0].item()
                f_clr = raw.min_front_clr[0].item()
                cmd = raw.current_cmd_vel[0].cpu().numpy()

                if dones[0]:
                    reasons = []
                    masks = getattr(raw, "_last_termination_masks", {})
                    if masks.get("collision", torch.tensor([False]))[0]:
                        reasons.append(f"collision (min_clr={clr:.2f}m < {raw.cfg.collision_dist_threshold:.2f}m)")
                    if masks.get("collapsed", torch.tensor([False]))[0]:
                        reasons.append("base collapsed (< 0.07m)")
                    if masks.get("over_tilted", torch.tensor([False]))[0]:
                        reasons.append("excessive tilt (> 0.40 rad)")
                    if masks.get("timeout", torch.tensor([False]))[0]:
                        reasons.append("timeout reached")
                    reason_str = ", ".join(reasons) if reasons else "env reset"
                    print(f"  [RESET] Env 0 reset after {dist_w:.2f}m walked | Reason: {reason_str}")

                step += 1
                if step % 4 == 0:
                    print(
                        f"[NAV step={step:5d}] Env 0: dist_walked={dist_w:.2f}m | "
                        f"min_clr={clr:.2f}m (front={f_clr:.2f}m) | "
                        f"cmd=({cmd[0]:+.2f} m/s, {cmd[1]:+.2f} m/s, {cmd[2]:+.2f} rad/s)"
                    )

                if not args_cli.no_real_time:
                    elapsed = time.time() - start_time
                    remain = 0.25 - elapsed  # 4 Hz = 250 ms
                    if remain > 0:
                        time.sleep(remain)

        except KeyboardInterrupt:
            print("\n[INFO] Exiting visualizer.")
        finally:
            env.close()


if __name__ == "__main__":
    main()
