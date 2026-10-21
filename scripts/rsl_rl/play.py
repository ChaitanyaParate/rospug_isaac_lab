# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to play a checkpoint if an RL agent from RSL-RL."""

import warnings

warnings.warn(
    "scripts/reinforcement_learning/rsl_rl/play.py is deprecated. Use "
    "`./isaaclab.sh play --rl_library rsl_rl --task <TASK>` instead. "
    "Example: `./isaaclab.sh play --rl_library rsl_rl --task Isaac-Cartpole-v0`.",
    DeprecationWarning,
    stacklevel=1,
)

import argparse
import contextlib
import importlib.metadata as metadata
import math
import os
import sys
import time

import gymnasium as gym
import numpy as np
import torch
from packaging import version
from rsl_rl.runners import DistillationRunner, OnPolicyRunner

import isaaclab.utils.math as math_utils

from isaaclab.envs import DirectMARLEnvCfg, DirectRLEnvCfg, ManagerBasedRLEnvCfg
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.dict import print_dict
from isaaclab.utils.seed import configure_seed
from isaaclab.utils.string import list_intersection, string_to_callable

from isaaclab_rl.rsl_rl import (
    RslRlBaseRunnerCfg,
    RslRlVecEnvWrapper,
    export_policy_as_jit,
    export_policy_as_onnx,
    handle_deprecated_rsl_rl_cfg,
)
from isaaclab_rl.utils.pretrained_checkpoint import get_published_pretrained_checkpoint

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import (
    add_launcher_args,
    get_checkpoint_path,
    launch_simulation,
    setup_preset_cli,
)
from isaaclab_tasks.utils.hydra import hydra_task_config

# local imports
import cli_args  # isort: skip

import rospug.tasks  # noqa: F401
with contextlib.suppress(ImportError):
    import isaaclab_tasks_experimental  # noqa: F401

# -- argparse ----------------------------------------------------------------
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
parser.add_argument("--max_steps", type=int, default=None, help="Maximum number of simulation steps to run before exiting.")
parser.add_argument("--external_callback", default=None, help="Fully qualified path to an externally defined callback.")
cli_args.add_rsl_rl_args(parser)
add_launcher_args(parser)
args_cli, remaining_args = setup_preset_cli(parser)

if args_cli.video:
    args_cli.enable_cameras = True


# Call an external callback if requested. This gives opportunity to external code to register the environments
# The function is expected to return a list of arguments that were not consumed by the callback.
remaining_args_env_registration = None
if args_cli.external_callback:
    external_callback_function = string_to_callable(args_cli.external_callback, separator=".")
    remaining_args_env_registration = external_callback_function()

# clear out sys.argv for Hydra
# The remaining arguments are the arguments that were not consumed by both this scripts
# argparser and (optionally) the external callback function. Both sides of this
# intersection are pre-fold (the callback reads the user's original sys.argv), so
# preset tokens like ``physics=NAME`` compare correctly here. Fold runs after.
remaining_args = list_intersection(remaining_args, remaining_args_env_registration)
sys.argv = [sys.argv[0]] + remaining_args

# Check for installed RSL-RL version
installed_version = metadata.version("rsl-rl-lib")


class PhaseAwareGaitDiagnostics:
    """Instrumented phase-aware clearance and contact-confirmed stance-slip diagnostic logger for Rospug."""

    def __init__(self, raw_env):
        self.raw_env = raw_env
        if not hasattr(raw_env, "cpg_trot") or not hasattr(raw_env, "calf_body_indices"):
            self.enabled = False
            return
        self.enabled = True
        self.device = raw_env.device
        self.num_envs = raw_env.num_envs
        self.calf_indices = raw_env.calf_body_indices
        self.body_names = [raw_env.robot.data.body_names[i] for i in self.calf_indices]

        # In pug_v5 USD (from verified collision mesh geometry):
        # LF (calf_Link_2) & LB (calf_Link_4): Leg axis extends along +Y to +0.0945m.
        # RF (calf_Link_1) & RB (calf_Link_3): Leg axis extends along +X to +0.0945m.
        # Distal contact sphere is radius 10mm centered at 0.0909m.
        self.local_foot = torch.zeros(len(self.body_names), 3, device=self.device)
        self.leg_labels = []
        self.leg_to_cpg_calf = []
        self.leg_to_action_idx = []

        CPG_CALF_MAP = {"lf": 2, "lb": 5, "rf": 8, "rb": 11}
        ACTION_CALF_MAP = {"lf": 8, "lb": 9, "rf": 10, "rb": 11}

        for idx, name in enumerate(self.body_names):
            nl = name.lower()
            if "link_2" in nl or "_lf" in nl:
                label = "LF"
                self.local_foot[idx] = torch.tensor([0.0, 0.0945, -0.0038], device=self.device)
            elif "link_4" in nl or "_lb" in nl:
                label = "LB"
                self.local_foot[idx] = torch.tensor([0.0, 0.0945, -0.0038], device=self.device)
            elif "link_1" in nl or "_rf" in nl:
                label = "RF"
                self.local_foot[idx] = torch.tensor([0.0945, 0.0, -0.0038], device=self.device)
            elif "link_3" in nl or "_rb" in nl:
                label = "RB"
                self.local_foot[idx] = torch.tensor([0.0945, 0.0, -0.0038], device=self.device)
            else:
                label = f"L{idx}"
                self.local_foot[idx] = torch.tensor([0.0, 0.0945, -0.0038], device=self.device)

            self.leg_labels.append(label)
            self.leg_to_cpg_calf.append(CPG_CALF_MAP.get(label.lower(), 2))
            self.leg_to_action_idx.append(ACTION_CALF_MAP.get(label.lower(), 8))

        # Accumulators
        self.swing_ground_z = {l: [] for l in self.leg_labels}
        self.swing_rel_z = {l: [] for l in self.leg_labels}
        self.cpg_stance_slips = {l: [] for l in self.leg_labels}
        self.contact_slips = {l: [] for l in self.leg_labels}
        self.stance_samples = {l: 0 for l in self.leg_labels}
        self.stance_contact_samples = {l: 0 for l in self.leg_labels}
        self.swing_samples = {l: 0 for l in self.leg_labels}
        self.swing_airborne_samples = {l: 0 for l in self.leg_labels}

        # Yaw is measured in independent, fixed-duration straight-command windows.
        # Keep each environment separate so long episodes/environments cannot dominate
        # a pooled sample histogram, and retain signed yaw to distinguish bias from sway.
        self.yaw_window_seconds = 10.0
        step_dt = float(getattr(raw_env, "step_dt", 0.05))
        self.yaw_step_dt = step_dt
        self.yaw_window_steps = max(1, round(self.yaw_window_seconds / step_dt))
        self.yaw_prev = None
        self.yaw_prev_xy = None
        self.yaw_window_start = None
        self.yaw_window_start_xy = None
        self.yaw_net = torch.zeros(self.num_envs, device=self.device)
        self.yaw_path = torch.zeros(self.num_envs, device=self.device)
        self.yaw_window_count = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.yaw_rate_samples = [[] for _ in range(self.num_envs)]
        self.yaw_windows = []
        self.step_count = 0

        print(f"\n[PHASE-AWARE GROUND-TRUTH DIAGNOSTICS HOOKED]")
        print("  • Runtime Quaternion: Isaac Lab 3.0.0-beta2 native (x, y, z, w) direct pass")
        print("  • Ground Reference: /World/ground plane at Z = 0.00 m")
        for l, n, o in zip(self.leg_labels, self.body_names, self.local_foot):
            print(f"  • Leg {l}: link='{n}' | foot tip offset={o.cpu().numpy().round(4)}")
        print()
        sys.stdout.flush()

    def update(self, dones=None):
        if not self.enabled:
            return
        self.step_count += 1
        raw = self.raw_env
        N = self.num_envs

        # Kinematic states directly in (x, y, z, w)
        calf_pos_w = raw.robot.data.body_pos_w[:, self.calf_indices, :]  # (N, 4, 3)
        calf_quat_w = raw.robot.data.body_quat_w[:, self.calf_indices, :]  # (N, 4, 4) in xyzw
        calf_lin_vel_w = raw.robot.data.body_lin_vel_w[:, self.calf_indices, :]  # (N, 4, 3)
        calf_ang_vel_w = raw.robot.data.body_ang_vel_w[:, self.calf_indices, :]  # (N, 4, 3)

        # Direct quat_apply with xyzw quaternion
        local_foot_exp = self.local_foot.unsqueeze(0).expand(N, -1, -1)
        world_offset = math_utils.quat_apply(
            calf_quat_w.reshape(-1, 4), local_foot_exp.reshape(-1, 3)
        ).reshape(N, len(self.body_names), 3)

        # True foot tip in world frame
        foot_pos_w = calf_pos_w + world_offset
        foot_vel_w = calf_lin_vel_w + torch.linalg.cross(calf_ang_vel_w, world_offset, dim=-1)

        # Ground-referenced clearance: ground plane is at world Z = 0.00m.
        # In settled static pose, the distal tip vertex is at Z ~ 0.0038m. Subtracting baseline gives true 0.00m on floor.
        foot_clearance = torch.clamp(foot_pos_w[:, :, 2] - 0.0038, min=0.0)
        foot_xy_speed = torch.norm(foot_vel_w[:, :, :2], dim=-1)
        foot_z_speed = torch.abs(foot_vel_w[:, :, 2])

        # Estimated near-ground contact: foot is within 6 mm of floor with low vertical speed (< 0.08 m/s)
        is_contact = (foot_clearance <= 0.006) & (foot_z_speed < 0.08)

        # Phase determination from dynamic duty schedule & CPG state
        vx_cmd = raw.velocity_command[:, 0]
        dynamic_duty = torch.clamp(
            0.60 - 0.10 * (torch.abs(vx_cmd) - 0.20), 0.52, 0.75
        ).unsqueeze(1)
        theta = raw.cpg_trot.y

        c_amp_min = raw.cfg.pmtg_calf_amp_min
        c_amp_max_front = raw.cfg.pmtg_calf_amp_max_front
        c_amp_max_rear = raw.cfg.pmtg_calf_amp_max_rear

        calf_wave_list = []
        for i, leg in enumerate(self.leg_labels):
            act_idx = self.leg_to_action_idx[i]
            a_calf = raw.actions[:, act_idx]
            max_bound = c_amp_max_front if leg in ("LF", "RF") else c_amp_max_rear
            c_amp = c_amp_min + 0.5 * (a_calf + 1.0) * (max_bound - c_amp_min)
            calf_offset = c_amp * torch.sin(math.pi * (dynamic_duty.squeeze(1) - 0.5))
            cpg_c_idx = self.leg_to_cpg_calf[i]
            c_wave = c_amp * theta[:, cpg_c_idx] - calf_offset
            calf_wave_list.append(c_wave)

        calf_waves = torch.stack(calf_wave_list, dim=1)  # (N, 4)
        # Positive calf_wave corresponds to the commanded CPG swing phase.
        is_cpg_swing = calf_waves > 0.0
        is_cpg_stance = ~is_cpg_swing

        # Accumulate per leg
        for i, leg in enumerate(self.leg_labels):
            sw_mask = is_cpg_swing[:, i]
            st_mask = is_cpg_stance[:, i]
            ct_mask = is_contact[:, i]

            # Swing metrics
            self.swing_samples[leg] += sw_mask.sum().item()
            airborne_in_sw = (sw_mask & (foot_clearance[:, i] > 0.010)).sum().item()
            self.swing_airborne_samples[leg] += airborne_in_sw
            if sw_mask.any():
                self.swing_ground_z[leg].extend(foot_clearance[sw_mask, i].cpu().tolist())

            # Stance metrics
            self.stance_samples[leg] += st_mask.sum().item()
            contact_in_st = (st_mask & ct_mask).sum().item()
            self.stance_contact_samples[leg] += contact_in_st

            if st_mask.any():
                self.cpg_stance_slips[leg].extend(foot_xy_speed[st_mask, i].cpu().tolist())
            if ct_mask.any():
                self.contact_slips[leg].extend(foot_xy_speed[ct_mask, i].cpu().tolist())

        # Heading and yaw tracking. Record independent fixed-duration windows per env.
        root_q = raw.robot.data.root_quat_w
        if "warp" in str(type(root_q)) or hasattr(root_q, "_array"):
            import warp as wp
            root_q = wp.to_torch(root_q)
        _, _, current_yaw = math_utils.euler_xyz_from_quat(root_q)
        current_xy = raw.robot.data.root_pos_w[:, :2]
        if self.yaw_prev is None:
            self.yaw_prev = current_yaw.clone()
            self.yaw_prev_xy = current_xy.clone()
            self.yaw_window_start = current_yaw.clone()
            self.yaw_window_start_xy = current_xy.clone()
        else:
            straight = torch.abs(raw.velocity_command[:, 2]) < 0.01
            reset_mask = (
                dones.bool().to(self.device)
                if dones is not None
                else torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            )
            terminal_events = {
                int(event["env_id"]): event
                for event in getattr(raw, "_last_termination_events", [])
            }
            # Preserve reset-interrupted windows. The environment snapshot was taken
            # before auto-reset, so it still contains the true terminal pose/actions.
            for env_id in torch.where(reset_mask)[0].tolist():
                n = int(self.yaw_window_count[env_id].item())
                event = terminal_events.get(env_id, {})
                if n or event:
                    end_yaw = float(event.get("yaw", self.yaw_prev[env_id].item()))
                    end_xy = event.get("xy", self.yaw_prev_xy[env_id].tolist())
                    end_xy = torch.as_tensor(end_xy, dtype=current_xy.dtype, device=self.device)
                    delta = math_utils.wrap_to_pi(
                        torch.tensor(end_yaw, dtype=current_yaw.dtype, device=self.device)
                        - self.yaw_prev[env_id]
                    )
                    net_rad = self.yaw_net[env_id] + delta
                    path_rad = self.yaw_path[env_id] + delta.abs()
                    rates = list(self.yaw_rate_samples[env_id])
                    if "yaw_rate" in event:
                        rates.append(abs(float(event["yaw_rate"])))
                    yaw0 = float(self.yaw_window_start[env_id].item())
                    dx, dy = (end_xy - self.yaw_window_start_xy[env_id]).tolist()
                    self.yaw_windows.append({
                        "env": env_id,
                        "samples": n + (1 if event else 0),
                        "duration_s": (n + (1 if event else 0)) * self.yaw_step_dt,
                        "net_deg": float(torch.rad2deg(net_rad).item()),
                        "path_deg": float(torch.rad2deg(path_rad).item()),
                        "wz_p90": float(np.percentile(rates, 90)) if rates else 0.0,
                        "forward_m": math.cos(yaw0) * dx + math.sin(yaw0) * dy,
                        "lateral_m": -math.sin(yaw0) * dx + math.cos(yaw0) * dy,
                        "complete": False,
                        "causes": event.get("causes", ["done"]),
                        "event": event,
                    })
            # A done step may already contain the reset pose. Start a fresh window there
            # instead of treating the reset's yaw jump as real robot rotation.
            self.yaw_prev[reset_mask] = current_yaw[reset_mask]
            self.yaw_window_start[reset_mask] = current_yaw[reset_mask]
            self.yaw_window_start_xy[reset_mask] = current_xy[reset_mask]
            self.yaw_net[reset_mask] = 0.0
            self.yaw_path[reset_mask] = 0.0
            self.yaw_window_count[reset_mask] = 0
            for env_id in torch.where(reset_mask)[0].tolist():
                self.yaw_rate_samples[env_id].clear()

            # Do not let turns or changing yaw commands contaminate a straight-line window.
            nonstraight = ~straight & ~reset_mask
            self.yaw_window_start[nonstraight] = current_yaw[nonstraight]
            self.yaw_window_start_xy[nonstraight] = current_xy[nonstraight]
            self.yaw_net[nonstraight] = 0.0
            self.yaw_path[nonstraight] = 0.0
            self.yaw_window_count[nonstraight] = 0
            for env_id in torch.where(nonstraight)[0].tolist():
                self.yaw_rate_samples[env_id].clear()

            active = straight & ~reset_mask
            if active.any():
                delta_yaw = math_utils.wrap_to_pi(current_yaw - self.yaw_prev)
                wz_abs = raw.robot.data.root_ang_vel_b[:, 2].abs()
                for env_id in torch.where(active)[0].tolist():
                    self.yaw_net[env_id] += delta_yaw[env_id]
                    self.yaw_path[env_id] += delta_yaw[env_id].abs()
                    self.yaw_window_count[env_id] += 1
                    self.yaw_rate_samples[env_id].append(float(wz_abs[env_id].item()))

                    if self.yaw_window_count[env_id] >= self.yaw_window_steps:
                        dx, dy = (current_xy[env_id] - self.yaw_window_start_xy[env_id]).tolist()
                        yaw0 = float(self.yaw_window_start[env_id].item())
                        forward = math.cos(yaw0) * dx + math.sin(yaw0) * dy
                        lateral = -math.sin(yaw0) * dx + math.cos(yaw0) * dy
                        rates = np.asarray(self.yaw_rate_samples[env_id])
                        self.yaw_windows.append(
                            {
                                "env": env_id,
                                "samples": int(self.yaw_window_count[env_id].item()),
                                "duration_s": int(self.yaw_window_count[env_id].item()) * self.yaw_step_dt,
                                "net_deg": float(torch.rad2deg(self.yaw_net[env_id]).item()),
                                "path_deg": float(torch.rad2deg(self.yaw_path[env_id]).item()),
                                "wz_p90": float(np.percentile(rates, 90)),
                                "forward_m": float(forward),
                                "lateral_m": float(lateral),
                                "complete": True,
                                "causes": [],
                                "event": {},
                            }
                        )
                        self.yaw_net[env_id] = 0.0
                        self.yaw_path[env_id] = 0.0
                        self.yaw_window_count[env_id] = 0
                        self.yaw_rate_samples[env_id].clear()
                        self.yaw_window_start[env_id] = current_yaw[env_id]
                        self.yaw_window_start_xy[env_id] = current_xy[env_id]

            self.yaw_prev.copy_(current_yaw)
            self.yaw_prev_xy.copy_(current_xy)

            if self.yaw_windows:
                self.print_yaw_windows()

        # Periodic live line every 25 steps
        if self.step_count % 25 == 0:
            env0_clr = [foot_clearance[0, i].item() * 100 for i in range(len(self.leg_labels))]
            env0_s = [foot_xy_speed[0, i].item() * 100 for i in range(len(self.leg_labels))]
            env0_c = ["NG" if is_contact[0, i] else "--" for i in range(len(self.leg_labels))]
            env0_ph = ["SWG" if is_cpg_swing[0, i] else "STN" for i in range(len(self.leg_labels))]

            parts = [
                f"{l}({p}/{c}): clr={clr:4.1f}cm v={s:4.1f}cm/s"
                for l, p, c, clr, s in zip(self.leg_labels, env0_ph, env0_c, env0_clr, env0_s)
            ]
            print(f"[DIAG-LIVE {self.step_count:4d}] " + " | ".join(parts))
            sys.stdout.flush()

        # Full gait report printed automatically every 150 steps
        if self.step_count % 150 == 0:
            self.print_final_report()
            sys.stdout.flush()

    def print_final_report(self):
        if not self.enabled or self.step_count == 0:
            return
        print("\n" + "=" * 88)
        print("    GROUND-REFERENCED & NEAR-GROUND ESTIMATED GAIT DIAGNOSTIC REPORT (MODEL EVALUATION)")
        print("=" * 88)
        print(f"Total Evaluated Steps: {self.step_count} (Isaac Lab 3.0.0-beta2 native xyzw runtime)")

        print("\n── 1. Swing Foot Ground Clearance (During Commanded CPG Swing Phase) ──")
        print(f"{'Leg':<5} | {'Samples':<8} | {'Apex Grd':<10} | {'Mean Grd':<10} | {'>2.5cm Grd':<12} | {'>1.5cm Grd':<12} | {'Airborne %':<12}")
        print("-" * 88)
        for leg in self.leg_labels:
            gz = np.array(self.swing_ground_z[leg]) * 100  # cm
            sw_total = self.swing_samples[leg]
            sw_air = self.swing_airborne_samples[leg]
            air_pct = (sw_air / max(sw_total, 1)) * 100.0
            if len(gz) > 0:
                apex_g = gz.max()
                mean_g = gz.mean()
                f25 = np.mean(gz > 2.5) * 100
                f15 = np.mean(gz > 1.5) * 100
                print(f"{leg:<5} | {len(gz):<8d} | {apex_g:6.2f} cm | {mean_g:6.2f} cm | {f25:5.1f} %      | {f15:5.1f} %      | {air_pct:5.1f} %")
            else:
                print(f"{leg:<5} | No swing data")

        print("\n── 2. Stance Foot Slip: Commanded CPG Stance vs. Estimated Near-Ground Contact ──")
        print(f"{'Leg':<5} | {'CPG Mean Slip':<16} | {'Near-Grd Slip':<16} | {'Near-Grd p90':<14} | {'Near-Grd Max':<14} | {'Stance Near-Grd %':<18}")
        print("-" * 88)
        front_contact_slips = []
        rear_contact_slips = []
        for leg in self.leg_labels:
            cpg_s = np.array(self.cpg_stance_slips[leg]) * 100  # cm/s
            ct_s = np.array(self.contact_slips[leg]) * 100  # cm/s
            st_total = self.stance_samples[leg]
            st_ct = self.stance_contact_samples[leg]
            ct_pct = (st_ct / max(st_total, 1)) * 100.0

            m_cpg = cpg_s.mean() if len(cpg_s) > 0 else 0.0
            m_ct = ct_s.mean() if len(ct_s) > 0 else 0.0
            p90_ct = np.percentile(ct_s, 90) if len(ct_s) > 0 else 0.0
            max_ct = ct_s.max() if len(ct_s) > 0 else 0.0

            print(f"{leg:<5} | {m_cpg:6.2f} cm/s       | {m_ct:6.2f} cm/s       | {p90_ct:6.2f} cm/s     | {max_ct:6.2f} cm/s     | {ct_pct:5.1f} %")
            if leg in ("LF", "RF"):
                front_contact_slips.extend(ct_s)
            else:
                rear_contact_slips.extend(ct_s)

        if len(front_contact_slips) > 0 and len(rear_contact_slips) > 0:
            m_front = np.mean(front_contact_slips)
            m_rear = np.mean(rear_contact_slips)
            print("-" * 88)
            print(f"Front Legs Near-Ground Slip (Estimated) : {m_front:5.2f} cm/s ({m_front/100:0.3f} m/s)")
            print(f"Rear Legs Near-Ground Slip (Estimated)  : {m_rear:5.2f} cm/s ({m_rear/100:0.3f} m/s)")
            diff = m_rear - m_front
            verdict_rear = "REAR SLIPPING MORE" if diff > 1.0 else ("FRONT SLIPPING MORE" if diff < -1.0 else "BALANCED")
            print(f"Rear vs Front Slip Excess (Estimated)   : {diff:+5.2f} cm/s [{verdict_rear}]")

        print("\n── 3. Straightline Yaw & Path Drift (Per-Environment Windows) ──")
        print(
            f"Independent {self.yaw_window_seconds:.1f}s window summaries are emitted "
            "as they complete; reset-interrupted partials are retained with cause/context."
        )
        print("=" * 88 + "\n")

    def print_yaw_windows(self):
        """Summarize completed windows by environment, not by pooled timestep samples."""
        windows = self.yaw_windows
        complete = [w for w in windows if w["complete"]]
        interrupted = [w for w in windows if not w["complete"]]
        print("\n── 3. Straightline Yaw & Path Drift (Per-Environment Windows) ──")
        print(f"Completed={len(complete)} | reset-interrupted={len(interrupted)}")
        if complete:
            net = np.asarray([w["net_deg"] for w in complete])
            path = np.asarray([w["path_deg"] for w in complete])
            wz_p90 = np.asarray([w["wz_p90"] for w in complete])
            forward = np.asarray([w["forward_m"] for w in complete])
            lateral = np.asarray([w["lateral_m"] for w in complete])
            positive = int(np.sum(net > 0.0))
            negative = int(np.sum(net < 0.0))
            print(
                f"Complete windows: signed net yaw median={np.median(net):+.1f}°, "
                f"p90 |net|={np.percentile(np.abs(net), 90):.1f}°, "
                f"positive/negative={positive}/{negative}"
            )
            print(
                f"  total turn median/p90={np.median(path):.1f}/{np.percentile(path, 90):.1f}°, "
                f"median window p90 |wz|={np.median(wz_p90):.3f} rad/s\n"
                f"  Displacement: median forward (X)={np.median(forward):+.3f} m, "
                f"median lateral (Y)={np.median(lateral):+.3f} m"
            )
        if interrupted:
            cause_counts = {}
            for w in interrupted:
                for cause in w["causes"]:
                    cause_counts[cause] = cause_counts.get(cause, 0) + 1
            print(f"Interrupted-window causes: {cause_counts}")
            print("Largest interrupted |yaw|: env | duration | cause | net | total turn | p90 |wz| | displacement")
            for w in sorted(interrupted, key=lambda item: abs(item["net_deg"]), reverse=True)[:5]:
                print(
                    f"  {w['env']:>3d} | {w['duration_s']:>6.2f}s | {','.join(w['causes'])} | "
                    f"{w['net_deg']:+7.1f}° | {w['path_deg']:7.1f}° | {w['wz_p90']:.3f} rad/s | "
                    f"fwd(X)={w.get('forward_m', 0.0):+.2f}m lat(Y)={w.get('lateral_m', 0.0):+.2f}m"
                )
                event = w["event"]
                if event:
                    print(
                        f"      yaw_rate={event.get('yaw_rate', 0.0):+.3f}, "
                        f"cmd={np.asarray(event.get('command', [])).round(3).tolist()}, "
                        f"feet_cm={np.asarray(event.get('foot_clearance_cm', [])).round(1).tolist()}, "
                        f"contact={event.get('foot_contact', [])}, "
                        f"knees_cm={np.asarray(event.get('knee_height_cm', [])).round(1).tolist()}"
                    )
                    print(f"      actions={event.get('actions', {})}")
        # Keep only a recent batch so periodic reports remain local to the latest windows.
        self.yaw_windows.clear()


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    """Play with RSL-RL agent."""
    with launch_simulation(env_cfg, args_cli):
        # grab task name for checkpoint path
        task_name = args_cli.task.split(":")[-1]
        train_task_name = task_name.replace("-Play", "")

        # override configurations with non-hydra CLI arguments
        agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
        env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs

        # handle deprecated configurations
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)

        # set the environment seed
        # note: certain randomizations occur in the environment initialization so we set the seed here
        env_cfg.seed = agent_cfg.seed
        env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

        # specify directory for logging experiments
        log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
        log_root_path = os.path.abspath(log_root_path)
        print(f"[INFO] Loading experiment from directory: {log_root_path}")
        if args_cli.use_pretrained_checkpoint:
            resume_path = get_published_pretrained_checkpoint("rsl_rl", train_task_name)
            if not resume_path:
                print("[INFO] Unfortunately a pre-trained checkpoint is currently unavailable for this task.")
                return
        elif args_cli.checkpoint:
            resume_path = retrieve_file_path(args_cli.checkpoint)
        else:
            resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

        log_dir = os.path.dirname(resume_path)

        # set the log directory for the environment
        env_cfg.log_dir = log_dir

        # create isaac environment
        env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

        # convert to single-agent instance if required by the RL algorithm
        if isinstance(env.unwrapped.cfg, DirectMARLEnvCfg):
            from isaaclab.envs import multi_agent_to_single_agent

            env = multi_agent_to_single_agent(env)

        # wrap for video recording
        if args_cli.video:
            video_kwargs = {
                "video_folder": os.path.join(log_dir, "videos", "play"),
                "step_trigger": lambda step: step == 0,
                "video_length": args_cli.video_length,
                "disable_logger": True,
            }
            print("[INFO] Recording videos during training.")
            print_dict(video_kwargs, nesting=4)
            env = gym.wrappers.RecordVideo(env, **video_kwargs)

        # wrap around environment for rsl-rl
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        # load previously trained model
        if agent_cfg.class_name == "OnPolicyRunner":
            runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        elif agent_cfg.class_name == "DistillationRunner":
            runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        else:
            raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
        # configure_seed must be called after runner construction so that PyTorch deterministic settings
        # do not interfere with the runner's internal initialization.
        if args_cli.deterministic:
            configure_seed(env_cfg.seed, True)
        runner.load(resume_path)

        # obtain the trained policy for inference
        policy = runner.get_inference_policy(device=env.unwrapped.device)

        # export the trained policy to JIT and ONNX formats
        export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")

        if version.parse(installed_version) >= version.parse("4.0.0"):
            # use the new export functions for rsl-rl >= 4.0.0
            runner.export_policy_to_jit(path=export_model_dir, filename="policy.pt")
            runner.export_policy_to_onnx(path=export_model_dir, filename="policy.onnx")
            policy_nn = None  # Not needed for rsl-rl >= 4.0.0
        else:
            # extract the neural network for rsl-rl < 4.0.0
            if version.parse(installed_version) >= version.parse("2.3.0"):
                policy_nn = runner.alg.policy
            else:
                policy_nn = runner.alg.actor_critic

            # extract the normalizer
            if hasattr(policy_nn, "actor_obs_normalizer"):
                normalizer = policy_nn.actor_obs_normalizer
            elif hasattr(policy_nn, "student_obs_normalizer"):
                normalizer = policy_nn.student_obs_normalizer
            else:
                normalizer = None

            # export to JIT and ONNX
            export_policy_as_jit(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.pt")
            export_policy_as_onnx(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.onnx")

        dt = env.unwrapped.step_dt

        # reset environment
        obs = env.get_observations()
        timestep = 0

        # Initialize phase-aware gait diagnostics
        diagnostics = PhaseAwareGaitDiagnostics(env.unwrapped)

        # simulate environment
        try:
            while True:
                start_time = time.time()
                # run everything in inference mode
                with torch.inference_mode():
                    # agent stepping
                    actions = policy(obs)
                    # env stepping
                    obs, _, dones, _ = env.step(actions)
                    # update diagnostics
                    diagnostics.update(dones=dones)
                    # reset recurrent states for episodes that have terminated
                    if version.parse(installed_version) >= version.parse("4.0.0"):
                        policy.reset(dones)
                    else:
                        policy_nn.reset(dones)
                if args_cli.video:
                    timestep += 1
                    if timestep == args_cli.video_length:
                        break
                if args_cli.max_steps is not None and diagnostics.step_count >= args_cli.max_steps:
                    break

                sleep_time = dt - (time.time() - start_time)
                if args_cli.real_time and sleep_time > 0:
                    time.sleep(sleep_time)

        except KeyboardInterrupt:
            pass
        finally:
            diagnostics.print_final_report()
            # close the simulator
            env.close()


if __name__ == "__main__":
    main()
