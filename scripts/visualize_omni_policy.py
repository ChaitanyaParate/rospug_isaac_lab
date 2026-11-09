#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ROSpug Omnidirectional Checkpoint 3D Visualizer & Keyboard Teleop
=================================================================
Visualizes and interactively teleoperates the trained ROSpug omnidirectional
policy in real-time in the 3D physics viewport.

Controls:
  [W] / [S]        : Increase / Decrease forward speed vx (+0.04 m/s steps)
  [A] / [D]        : Crab LEFT / RIGHT vy (sidestepping, +0.02 m/s steps)
  [Q] / [E]        : Turn / Yaw LEFT / RIGHT wz (+0.08 rad/s steps)
  [SPACE] or [X]   : Immediate STOP (vx=0, vy=0, wz=0)
  [1] - [8]        : Quick Preset Modes:
                       1: Forward Trotting (vx=0.20, vy=0, wz=0)
                       2: Arc LEFT         (vx=0.15, wz=+0.30)
                       3: Arc RIGHT        (vx=0.15, wz=-0.30)
                       4: Pivot In-Place LEFT  (wz=+0.30)
                       5: Pivot In-Place RIGHT (wz=-0.30)
                       6: Crab LEFT        (vx=0.15, vy=+0.06)
                       7: Crab RIGHT       (vx=0.15, vy=-0.06)
                       8: Fast Arc LEFT    (vx=0.15, wz=+0.45)
  [Ctrl+C]         : Exit

Usage:
  # Interactive Keyboard Teleop (1 Robot):
  /home/chaitanya/isaacsim-env/bin/python scripts/visualize_omni_policy.py --teleop --viz newton

  # 8-Robot Multi-Behavior Arena (View all 8 modes simultaneously):
  /home/chaitanya/isaacsim-env/bin/python scripts/visualize_omni_policy.py --num_envs=8 --viz newton
"""

import atexit
import argparse
import contextlib
import importlib.metadata as metadata
import os
import select
import sys
import termios
import threading
import time
import tty

import gymnasium as gym
import numpy as np
import torch
from packaging import version
from rsl_rl.runners import OnPolicyRunner

from isaaclab.envs import DirectMARLEnvCfg, DirectRLEnvCfg, ManagerBasedRLEnvCfg
from isaaclab.utils.assets import retrieve_file_path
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

# Local imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "rsl_rl"))
import cli_args  # isort: skip

import rospug.tasks  # noqa: F401
with contextlib.suppress(ImportError):
    import isaaclab_tasks_experimental  # noqa: F401

DEFAULT_CKPT = "logs/rsl_rl/rospug_phase2/2026-11-05_15-34-30_arm1_omni_kinematic_scratch_seed_2026/model_1200.pt"


class TerminalTeleop:
    """Non-blocking terminal keyboard listener for real-time locomotion teleoperation."""

    def __init__(self, initial_cmd=(0.20, 0.0, 0.0)):
        self.cmd_vx, self.cmd_vy, self.cmd_yaw = initial_cmd
        self.running = False
        self._thread = None
        self._old_settings = None
        self.last_key_desc = "Initial Trot"

    def start(self):
        if not sys.stdin.isatty():
            return
        try:
            self._old_settings = termios.tcgetattr(sys.stdin)
            tty.setcbreak(sys.stdin.fileno())
            self.running = True
            self._thread = threading.Thread(target=self._worker, daemon=True)
            self._thread.start()
            atexit.register(self.stop)
        except Exception as e:
            print(f"[WARN] Could not initialize terminal keyboard listener: {e}")

    def stop(self):
        self.running = False
        if self._old_settings is not None:
            try:
                termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self._old_settings)
            except Exception:
                pass
            self._old_settings = None

    def _worker(self):
        while self.running:
            try:
                rlist, _, _ = select.select([sys.stdin], [], [], 0.05)
                if rlist:
                    ch = sys.stdin.read(1)
                    if not ch:
                        break
                    ch = ch.lower()
                    if ch == 'w':
                        self.cmd_vx = round(min(0.28, self.cmd_vx + 0.04), 2)
                        self.last_key_desc = "Speed Up (W)"
                    elif ch == 's':
                        self.cmd_vx = round(max(-0.06, self.cmd_vx - 0.04), 2)
                        self.last_key_desc = "Slow Down (S)"
                    elif ch == 'a':
                        self.cmd_vy = round(min(0.08, self.cmd_vy + 0.02), 2)
                        self.last_key_desc = "Crab Left (A)"
                    elif ch == 'd':
                        self.cmd_vy = round(max(-0.08, self.cmd_vy - 0.02), 2)
                        self.last_key_desc = "Crab Right (D)"
                    elif ch == 'q':
                        self.cmd_yaw = round(min(0.45, self.cmd_yaw + 0.08), 2)
                        self.last_key_desc = "Turn Left (Q)"
                    elif ch == 'e':
                        self.cmd_yaw = round(max(-0.45, self.cmd_yaw - 0.08), 2)
                        self.last_key_desc = "Turn Right (E)"
                    elif ch in (' ', 'x'):
                        self.cmd_vx, self.cmd_vy, self.cmd_yaw = 0.0, 0.0, 0.0
                        self.last_key_desc = "STOP (Space)"
                    elif ch == '1':
                        self.cmd_vx, self.cmd_vy, self.cmd_yaw = 0.20, 0.0, 0.0
                        self.last_key_desc = "Preset: Forward Trot"
                    elif ch == '2':
                        self.cmd_vx, self.cmd_vy, self.cmd_yaw = 0.15, 0.0, +0.30
                        self.last_key_desc = "Preset: Arc Left"
                    elif ch == '3':
                        self.cmd_vx, self.cmd_vy, self.cmd_yaw = 0.15, 0.0, -0.30
                        self.last_key_desc = "Preset: Arc Right"
                    elif ch == '4':
                        self.cmd_vx, self.cmd_vy, self.cmd_yaw = 0.00, 0.0, +0.30
                        self.last_key_desc = "Preset: Pivot Left"
                    elif ch == '5':
                        self.cmd_vx, self.cmd_vy, self.cmd_yaw = 0.00, 0.0, -0.30
                        self.last_key_desc = "Preset: Pivot Right"
                    elif ch == '6':
                        self.cmd_vx, self.cmd_vy, self.cmd_yaw = 0.15, +0.06, 0.00
                        self.last_key_desc = "Preset: Crab Left"
                    elif ch == '7':
                        self.cmd_vx, self.cmd_vy, self.cmd_yaw = 0.15, -0.06, 0.00
                        self.last_key_desc = "Preset: Crab Right"
                    elif ch == '8':
                        self.cmd_vx, self.cmd_vy, self.cmd_yaw = 0.15, 0.0, +0.45
                        self.last_key_desc = "Preset: Fast Arc Left"
            except Exception:
                break


# -- argparse ----------------------------------------------------------------
parser = argparse.ArgumentParser(description="ROSpug Omnidirectional Checkpoint 3D Visualizer & Teleop")
parser.add_argument("--video", action="store_true", default=False, help="Record videos.")
parser.add_argument("--video_length", type=int, default=400, help="Length of recorded video in steps.")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments (default: 1 for teleop, 8 for arena).")
parser.add_argument("--teleop", action="store_true", default=None, help="Enable interactive terminal keyboard teleop.")
parser.add_argument("--task", type=str, default="Template-Rospug-Direct-v0", help="Task name.")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--seed", type=int, default=42, help="Random seed.")
parser.add_argument("--real-time", action="store_true", default=True, help="Run in real-time wall-clock sync (default: True).")
parser.add_argument("--max_steps", type=int, default=None, help="Maximum number of steps before exiting.")
parser.add_argument("--cycle_time_s", type=float, default=6.0, help="For mode cycling, seconds between switches.")

cli_args.add_rsl_rl_args(parser)
add_launcher_args(parser)

# Default to --viz newton for interactive visualizer if not specified by user
if not any(arg.startswith("--viz") or arg.startswith("--visualizer") or arg == "--headless" for arg in sys.argv):
    sys.argv.extend(["--viz", "newton"])

args_cli, remaining_args = setup_preset_cli(parser)

# clear out sys.argv for Hydra
remaining_args = list_intersection(remaining_args, None)
sys.argv = [sys.argv[0]] + remaining_args

installed_version = metadata.version("rsl-rl-lib")


def print_teleop_hud():
    print("\n" + "═" * 74)
    print("           ROSpug INTERACTIVE KEYBOARD TELEOPERATION")
    print("═" * 74)
    print("      [W] Faster (+vx)          [Q] Turn Left  (+wz)    [1] Fwd Trot")
    print("  [A] Crab Left (+vy)           [E] Turn Right (-wz)    [2] Arc Left   [3] Arc Right")
    print("  [D] Crab Right (-vy)                                  [4] Pivot Left [5] Pivot Right")
    print("      [S] Slower / Rev (-vx)    [SPACE] STOP (Zero All) [6] Crab Left  [7] Crab Right")
    print("                                                        [8] Fast Arc Left")
    print("═" * 74 + "\n")


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    """Visualize and Teleoperate ROSpug Omnidirectional Policy in 3D physics."""
    with launch_simulation(env_cfg, args_cli):
        # Resolve num_envs and teleop mode
        use_teleop = args_cli.teleop
        if use_teleop is None:
            use_teleop = (args_cli.num_envs is None or args_cli.num_envs == 1)

        target_num_envs = args_cli.num_envs if args_cli.num_envs is not None else (1 if use_teleop else 8)

        agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
        env_cfg.scene.num_envs = target_num_envs

        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)
        env_cfg.seed = agent_cfg.seed
        env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

        ckpt_path = args_cli.checkpoint if args_cli.checkpoint else DEFAULT_CKPT
        resume_path = os.path.abspath(ckpt_path)
        if not os.path.isfile(resume_path):
            raise FileNotFoundError(f"Checkpoint file not found: {resume_path}")

        print(f"\n[INFO] Loading checkpoint from: {resume_path}")
        env = gym.make(args_cli.task, cfg=env_cfg)
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

        if args_cli.deterministic:
            configure_seed(env_cfg.seed, True)

        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        runner.load(resume_path)
        policy = runner.get_inference_policy(device=env.unwrapped.device)

        dt = env.unwrapped.step_dt
        raw = env.unwrapped

        groups = [
            ("Forward Walk     (vx=0.20, vy=0.00, yaw=0.00) ", 0.20, 0.0, 0.0),
            ("Arc LEFT         (vx=0.15, vy=0.00, yaw=+0.30)", 0.15, 0.0, +0.30),
            ("Arc RIGHT        (vx=0.15, vy=0.00, yaw=-0.30)", 0.15, 0.0, -0.30),
            ("Pivot LEFT       (vx=0.00, vy=0.00, yaw=+0.30)", 0.0, 0.0, +0.30),
            ("Pivot RIGHT      (vx=0.00, vy=0.00, yaw=-0.30)", 0.0, 0.0, -0.30),
            ("Crab LEFT        (vx=0.15, vy=+0.06, yaw=0.00)", 0.15, +0.06, 0.0),
            ("Crab RIGHT       (vx=0.15, vy=-0.06, yaw=0.00)", 0.15, -0.06, 0.0),
            ("Fast Arc LEFT    (vx=0.15, vy=0.00, yaw=+0.45)", 0.15, 0.0, +0.45),
        ]
        G = len(groups)
        cmd_table = torch.tensor([[g[1], g[2], g[3]] for g in groups], device=raw.device)
        gid = torch.arange(raw.num_envs, device=raw.device) % G

        teleop = None
        if use_teleop:
            print_teleop_hud()
            teleop = TerminalTeleop(initial_cmd=(0.20, 0.0, 0.0))
            teleop.start()
            raw._sample_velocity_commands = lambda env_ids: None
        else:
            print("\n" + "=" * 70)
            print("  ROSpug Omnidirectional Multi-Robot Arena (8 Active Regimes)")
            print("=" * 70)
            for i in range(min(G, raw.num_envs)):
                print(f"  Robot {i}: {groups[i][0]}")
            print("=" * 70 + "\n")

            def assign_cmds(env_ids):
                ids = torch.as_tensor(env_ids, device=raw.device)
                raw.velocity_command[ids] = cmd_table[gid[ids]]

            raw._sample_velocity_commands = assign_cmds
            assign_cmds(torch.arange(raw.num_envs, device=raw.device))

        raw.cmd_resample_counter[:] = -10**9

        obs = env.get_observations()
        step = 0

        try:
            while True:
                start_time = time.time()

                if teleop is not None and teleop.running:
                    raw.velocity_command[0, 0] = teleop.cmd_vx
                    raw.velocity_command[0, 1] = teleop.cmd_vy
                    raw.velocity_command[0, 2] = teleop.cmd_yaw

                with torch.inference_mode():
                    actions = policy(obs)
                    obs, _, dones, _ = env.step(actions)

                # Real-time status line in terminal
                if step % 15 == 0:
                    vx = raw.robot.data.root_lin_vel_b[0, 0].item()
                    vy = raw.robot.data.root_lin_vel_b[0, 1].item()
                    wz = raw.robot.data.root_ang_vel_b[0, 2].item()
                    c = raw.velocity_command[0].tolist()
                    status_prefix = f"[{teleop.last_key_desc}] " if teleop else ""
                    print(
                        f"\r{status_prefix}Cmd: vx={c[0]:+.2f} vy={c[1]:+.2f} wz={c[2]:+.2f} | "
                        f"Actual: vx={vx:+.2f} vy={vy:+.2f} wz={wz:+.2f} rad/s    ",
                        end="",
                        flush=True,
                    )

                step += 1
                if args_cli.max_steps is not None and step >= args_cli.max_steps:
                    break

                if args_cli.real_time:
                    elapsed = time.time() - start_time
                    if dt > elapsed:
                        time.sleep(dt - elapsed)

        except KeyboardInterrupt:
            print("\n[INFO] Visualization interrupted by user.")
        finally:
            if teleop is not None:
                teleop.stop()
            print("\n[INFO] Closing environment.")
            env.close()


if __name__ == "__main__":
    main()
