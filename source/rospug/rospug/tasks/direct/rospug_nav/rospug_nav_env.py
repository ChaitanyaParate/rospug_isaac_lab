# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Hierarchical DirectRLEnv for ROSpug Stage 2B High-Level Navigation & Obstacle Avoidance."""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
import numpy as np
import torch
from rsl_rl.models.mlp_model import MLPModel
from tensordict import TensorDict

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.sensors import RayCaster
import warp as wp

from rospug.robots.cpg import (
    VectorizedCPGController,
    LEG_ORDER,
    IDX,
    HIP_SIGN,
    THIGH_SIGN,
    CALF_SIGN,
)
from rospug.tasks.direct.rospug.rospug_env import CALF_CTRL_SAFE_LIMITS
from .rospug_nav_env_cfg import RospugNavEnvCfg


def to_tensor(x):
    if "warp" in str(type(x)):
        return wp.to_torch(x)
    return x


class RospugNavEnv(DirectRLEnv):
    """Hierarchical Environment for ROSpug 40-Second Autonomous Obstacle Avoidance.

    High-level policy runs at 4 Hz (decimation=30 at 120 Hz dt).
    It controls velocity setpoints [cmd_vx, cmd_vy, cmd_wz] and observes 36-sector
    2D LiDAR clearances + front/left/right minimum clearances + IMU roll/pitch/yaw-rate.
    The frozen low-level policy (Stage 1 Omnidirectional CPG-RL `model_1200.pt`)
    runs at 20 Hz (every 6 physics substeps) to execute robust omnidirectional locomotion.
    """

    cfg: RospugNavEnvCfg

    def __init__(self, cfg: RospugNavEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        # ── High-Level Navigation State Buffers ─────────────────────────────────
        self.actions_hl = torch.zeros(self.num_envs, self.cfg.action_space, device=self.device)
        self.prev_actions_hl = torch.zeros_like(self.actions_hl)
        self.current_cmd_vel = torch.zeros(self.num_envs, 3, device=self.device)
        self.prev_cmd_vel = torch.zeros(self.num_envs, 3, device=self.device)
        self.last_s_cmd = torch.zeros(self.num_envs, 3, device=self.device)

        # Cumulative distance walked per episode (for telemetry & evaluation)
        self.prev_root_pos_xy = torch.zeros(self.num_envs, 2, device=self.device)
        self.episode_distance_walked = torch.zeros(self.num_envs, device=self.device)
        self.mean_lin_vel_x = torch.zeros(self.num_envs, device=self.device)

        # 2D LiDAR Range Buffer (36 sectors min-pooled from 180 raw rays)
        self.lidar_sectors = torch.full((self.num_envs, self.cfg.lidar_num_sectors), self.cfg.lidar_max_dist, device=self.device)
        self.raw_lidar_min = torch.full((self.num_envs,), self.cfg.lidar_max_dist, device=self.device)
        self.min_front_clr = torch.full((self.num_envs,), self.cfg.lidar_max_dist, device=self.device)
        self.prev_min_front_clr = torch.full((self.num_envs,), self.cfg.lidar_max_dist, device=self.device)
        self.min_left_clr = torch.full((self.num_envs,), self.cfg.lidar_max_dist, device=self.device)
        self.min_right_clr = torch.full((self.num_envs,), self.cfg.lidar_max_dist, device=self.device)

        # ── Low-Level Frozen Policy Setup ─────────────────────────────────────
        self._setup_frozen_low_level_policy()

        # Low-level observation & action buffers (100% parity with Stage 1 RospugEnv)
        self.low_level_actions = torch.zeros(self.num_envs, 16, device=self.device)
        self.low_level_prev_actions = torch.zeros_like(self.low_level_actions)
        self.cpg_trot = VectorizedCPGController(self.num_envs, 1, self.device)
        self.cpg_swing_mask = torch.zeros(self.num_envs, 4, dtype=torch.bool, device=self.device)

        # Dynamic Joint Index Mapping
        self.dynamic_joint_idx = {}
        for leg in LEG_ORDER:
            hip = self.robot.data.joint_names.index(f"{leg}_joint")
            thigh = self.robot.data.joint_names.index(f"{leg}_thigh")
            calf = self.robot.data.joint_names.index(f"{leg}_calf")
            self.dynamic_joint_idx[leg] = (hip, thigh, calf)

        self.calf_joint_indices = torch.tensor(
            [self.dynamic_joint_idx[leg][2] for leg in LEG_ORDER],
            dtype=torch.long,
            device=self.device,
        )

        # Actuator Observer & Transport Delay Buffers
        self.ctrl_dt_ms = self.cfg.sim.dt * self.cfg.low_level_decimation * 1000.0  # 50 ms @ 20 Hz
        self.max_delay_steps = max(2, int(math.ceil(self.cfg.ctrl_delay_range_ms[1] / self.ctrl_dt_ms)))
        self.action_history = torch.zeros(self.num_envs, self.max_delay_steps + 1, 12, device=self.device)
        self.action_history_idx = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.env_delay_ratio = torch.zeros(self.num_envs, 1, device=self.device)

        self.obs_joint_pos = torch.zeros(self.num_envs, 12, device=self.device)
        self.obs_joint_vel = torch.zeros(self.num_envs, 12, device=self.device)
        self.actuator_tau = torch.full((self.num_envs, 1), self.cfg.observer_tau_nom, device=self.device)
        self.lpf_alpha = (self.cfg.sim.dt * self.cfg.low_level_decimation) / (
            self.actuator_tau + (self.cfg.sim.dt * self.cfg.low_level_decimation)
        )

        # Calf Backlash Hysteresis Buffers
        self.calf_backlash = torch.zeros(self.num_envs, 4, device=self.device)
        self.calf_last_pos = torch.zeros(self.num_envs, 4, device=self.device)
        self.calf_last_dir = torch.zeros(self.num_envs, 4, device=self.device)

        # Joint absolute limits cache
        self._init_joint_limits()

        # Termination cause masks
        self._last_termination_masks = {
            name: torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            for name in ("collision", "over_tilted", "collapsed", "timeout")
        }

    def _setup_scene(self):
        # InteractiveScene automatically instantiates terrain, robot, and lidar from RospugNavSceneCfg
        self.robot: Articulation = self.scene.articulations["robot"]
        self.lidar: RayCaster = self.scene.sensors["lidar"]
        # Add dome light
        light_cfg = sim_utils.DomeLightCfg(intensity=2200.0, color=(0.8, 0.8, 0.85))
        light_cfg.func("/World/Light", light_cfg)

    def _setup_frozen_low_level_policy(self):
        """Loads and freezes the trained Stage 1 Omnidirectional CPG-RL model_1200.pt checkpoint."""
        ckpt_path = self.cfg.low_level_checkpoint
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(
                f"[ERROR] Stage 1 frozen low-level policy checkpoint not found at: {ckpt_path}"
            )

        print(f"[INFO] Loading Stage 1 Low-Level Policy Checkpoint: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location="cpu")

        obs = TensorDict({"policy": torch.zeros(1, self.cfg.low_level_obs_dim)}, batch_size=[1])
        actor = MLPModel(
            obs=obs,
            obs_groups={"actor": ["policy"]},
            obs_set="actor",
            output_dim=self.cfg.low_level_action_dim,
            hidden_dims=[256, 128, 64],
            activation="elu",
            obs_normalization=True,
            distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0},
        )
        actor.load_state_dict(ckpt["actor_state_dict"])
        actor.eval()

        # Export to optimized TorchScript JIT model with embedded EmpiricalNormalization
        self.low_level_policy = actor.as_jit()
        self.low_level_policy.to(self.device)
        self.low_level_policy.eval()
        for param in self.low_level_policy.parameters():
            param.requires_grad = False
        print("[SUCCESS] Stage 1 Low-Level Policy loaded and frozen on device:", self.device)

    def _init_joint_limits(self):
        _R = 238.73
        _lo = torch.tensor([
            (325 - 500) / _R, (500 - 655) / _R, (500 - 655) / _R, (330 - 500) / _R,
            (260 - 700) / _R, (700 - 770) / _R, (130 - 300) / _R, (300 - 770) / _R,
            -0.581, -0.672, -0.913, -0.695,
        ], device=self.device)
        _hi = torch.tensor([
            (550 - 500) / _R, (500 - 465) / _R, (500 - 440) / _R, (550 - 500) / _R,
            (855 - 700) / _R, (700 - 240) / _R, (770 - 300) / _R, (300 -  30) / _R,
            0.719, 0.628, 0.728, 0.798,
        ], device=self.device)
        _default_jp = to_tensor(self.robot.data.default_joint_pos)[0]
        self._joint_lo_abs = (_lo + _default_jp).unsqueeze(0)
        self._joint_hi_abs = (_hi + _default_jp).unsqueeze(0)

    # ── High-Level Navigation Stepping (4 Hz) ──────────────────────────────────

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        """Processes high-level policy actions [a_vx, a_vy, a_wz] and updates velocity commands."""
        self.prev_actions_hl = self.actions_hl.clone()
        self.actions_hl = actions.clone()
        self.prev_cmd_vel = self.current_cmd_vel.clone()

        # Continuous soft-shrinkage action mapping across the full hardware envelope:
        #   vx in [0.0, max_cmd_vx], vy in [-max_cmd_vy, +max_cmd_vy], wz in [-max_cmd_wz, +max_cmd_wz]
        # Deadbands map small residual tanh outputs cleanly to exact 0.0 while keeping
        # smooth monotonic multi-axis blending above the deadband thresholds.
        u_vx = 0.5 * (torch.tanh(self.actions_hl[:, 0]) + 1.0)
        d_vx = self.cfg.vx_deadband_u
        s_vx = torch.clamp((u_vx - d_vx) / (1.0 - d_vx), 0.0, 1.0)

        u_vy = torch.tanh(self.actions_hl[:, 1])
        d_vy = self.cfg.vy_deadband_u
        s_vy = torch.sign(u_vy) * torch.clamp((torch.abs(u_vy) - d_vy) / (1.0 - d_vy), 0.0, 1.0)

        u_wz = torch.tanh(self.actions_hl[:, 2])
        d_wz = self.cfg.wz_deadband_u
        s_wz = torch.sign(u_wz) * torch.clamp((torch.abs(u_wz) - d_wz) / (1.0 - d_wz), 0.0, 1.0)

        self.last_s_cmd = torch.stack([s_vx, s_vy, s_wz], dim=-1)

        raw_vx = s_vx * self.cfg.max_cmd_vx
        target_vy = s_vy * self.cfg.max_cmd_vy
        target_wz = s_wz * self.cfg.max_cmd_wz

        # Kinematic speed-turn coupling: smoothly reduce forward speed during sharp turns
        # so the robot does not roll or skid when executing high yaw rates
        turn_ratio = torch.abs(target_wz) / max(self.cfg.max_cmd_wz, 1e-4)
        vx_cap = self.cfg.max_cmd_vx * (1.0 - 0.45 * turn_ratio)

        # Front-obstacle braking gate: smoothly throttle max forward speed to 0.0 as front clearance
        # drops from 0.65m down to 0.42m, preventing forward walking into 3-sided dead-ends/walls
        front_scale = torch.clamp((self.min_front_clr - 0.42) / (0.65 - 0.42), 0.0, 1.0)
        front_vx_cap = self.cfg.max_cmd_vx * front_scale

        target_vx = torch.minimum(torch.minimum(raw_vx, vx_cap), front_vx_cap)

        target_cmd = torch.stack([target_vx, target_vy, target_wz], dim=-1)

        # Smooth commands via Exponential Moving Average filter
        alpha = self.cfg.cmd_ema_alpha
        self.current_cmd_vel = alpha * target_cmd + (1.0 - alpha) * self.prev_cmd_vel

    def step(self, action: torch.Tensor):
        """Executes one 4 Hz High-Level Navigation Step containing 5 sub-steps of 20 Hz Low-Level CPG-RL."""
        action = action.to(self.device)
        self._pre_physics_step(action)

        root_pos_before = to_tensor(self.robot.data.root_pos_w)[:, :2].clone()
        is_rendering = self.sim.is_rendering
        acc_vx = torch.zeros(self.num_envs, device=self.device)

        # Sub-stepping loop: 5 low-level control steps (each 6 physics steps = 50 ms @ 20 Hz)
        for _ in range(self.cfg.high_level_decimation):
            # 1. Build 60-dim low-level observation for frozen policy
            low_obs = self._get_low_level_obs()

            # 2. Inference frozen Stage 1 actor
            with torch.inference_mode():
                self.low_level_actions = self.low_level_policy(low_obs)

            # 3. Apply low-level joint targets through CPG + PMTG + observers
            self._apply_low_level_step()

            # 4. Advance physics simulator for low_level_decimation sub-steps (6 steps of 1/120s)
            for _sub in range(self.cfg.low_level_decimation):
                self._sim_step_counter += 1
                self.scene.write_data_to_sim()
                self.sim.step(render=False)
                if self._sim_step_counter % self.cfg.sim.render_interval == 0 and is_rendering:
                    self.sim.render(skip_app_pumping=not self.render_enabled)
                self.scene.update(dt=self.physics_dt)

            acc_vx += to_tensor(self.robot.data.root_lin_vel_b)[:, 0]

        self.mean_lin_vel_x = acc_vx / float(self.cfg.high_level_decimation)

        # High-level post-step updates (4 Hz)
        self.episode_length_buf += 1
        self.common_step_counter += 1

        # Accumulate distance walked
        root_pos_after = to_tensor(self.robot.data.root_pos_w)[:, :2]
        step_dist = torch.norm(root_pos_after - root_pos_before, dim=-1)
        self.episode_distance_walked += step_dist
        self.prev_root_pos_xy = root_pos_after.clone()

        # Process 2D LiDAR ray cast hits (preserve previous front clearance for potential-based escape reward)
        self.prev_min_front_clr = self.min_front_clr.clone()
        self._process_lidar_scan()

        # Evaluate terminations & rewards
        self.reset_terminated[:], self.reset_time_outs[:] = self._get_dones()
        self.reset_buf = self.reset_terminated | self.reset_time_outs
        self.reward_buf = self._get_rewards()

        # Resets for terminated or timed-out environments
        reset_env_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1).int()
        if len(reset_env_ids) > 0:
            self._reset_idx(reset_env_ids)

        # Compute observations for high-level PPO actor & critic
        self.obs_buf = self._get_observations()

        return self.obs_buf, self.reward_buf, self.reset_terminated, self.reset_time_outs, self.extras

    # ── Frozen Low-Level Locomotion Controller (20 Hz) ─────────────────────────

    def _get_low_level_obs(self) -> torch.Tensor:
        """Constructs the 60-dim observation vector expected by the Stage 1 frozen actor."""
        thighs = [1, 4, 7, 10]
        y_state = self.cpg_trot.y[:, thighs]
        x_state = self.cpg_trot.x[:, thighs]
        cpg_phase_sin = torch.sin(torch.atan2(y_state, x_state))
        cpg_phase_cos = torch.cos(torch.atan2(y_state, x_state))

        root_lin_vel_b = to_tensor(self.robot.data.root_lin_vel_b)
        lin_vel = torch.zeros_like(root_lin_vel_b)
        lin_vel[:, 0] = self.current_cmd_vel[:, 0]
        lin_vel[:, 1] = self.current_cmd_vel[:, 1]
        ang_vel = to_tensor(self.robot.data.root_ang_vel_b)
        gravity = to_tensor(self.robot.data.projected_gravity_b)
        joint_pos = self.obs_joint_pos.clone()
        joint_vel = self.obs_joint_vel.clone()

        obs_60 = torch.cat(
            (
                self.current_cmd_vel,       # 3: [vx, vy, wz]
                lin_vel,                    # 3
                ang_vel,                    # 3
                gravity,                    # 3
                joint_pos,                  # 12
                joint_vel,                  # 12
                self.low_level_actions,     # 16: previous low-level actions
                cpg_phase_sin,              # 4
                cpg_phase_cos,              # 4
            ),
            dim=-1,
        )
        return obs_60

    def _apply_low_level_step(self) -> None:
        """Decodes PMTG amplitudes, steps CPG oscillators, and applies joint position targets."""
        dt_ctrl = self.cfg.sim.dt * self.cfg.low_level_decimation  # 0.05 s

        safe_actions = torch.clamp(self.low_level_actions, -3.0, 3.0)
        thigh_logits = safe_actions[:, 0:4]
        hip_logits = safe_actions[:, 4:8]
        calf_logits = safe_actions[:, 8:12]
        thigh_offset_logits = safe_actions[:, 12:16]

        thigh_amp = self.cfg.pmtg_thigh_amp_min + (
            self.cfg.pmtg_thigh_amp_max - self.cfg.pmtg_thigh_amp_min
        ) * torch.sigmoid(thigh_logits)
        hip_signed = self.cfg.pmtg_hip_amp_max * torch.tanh(hip_logits)

        front_calf_mask = torch.tensor([True, False, True, False], dtype=torch.bool, device=self.device)
        calf_max = torch.where(
            front_calf_mask,
            torch.full((4,), self.cfg.pmtg_calf_amp_max_front, device=self.device),
            torch.full((4,), self.cfg.pmtg_calf_amp_max_rear, device=self.device),
        )
        calf_amp = self.cfg.pmtg_calf_amp_min + (calf_max - self.cfg.pmtg_calf_amp_min) * torch.sigmoid(calf_logits)
        thigh_offset = self.cfg.pmtg_thigh_offset_max * torch.sigmoid(thigh_offset_logits)

        # Advance CPG trot oscillator
        theta_trot = self.cpg_trot.step(dt_ctrl)

        # Compute kinematic CPG joint angles
        ctrl_trot = self._cpg_to_joints(theta_trot, thigh_amp, hip_signed, calf_amp, thigh_offset)
        target_pos = ctrl_trot + to_tensor(self.robot.data.default_joint_pos)
        target_pos = torch.clamp(target_pos, min=self._joint_lo_abs, max=self._joint_hi_abs)

        # Calf backlash deadband hysteresis
        calf_indices = self.calf_joint_indices
        calf_cmd = target_pos[:, calf_indices]
        delta = calf_cmd - self.calf_last_pos
        new_dir = torch.sign(delta)
        reversed_mask = (new_dir * self.calf_last_dir < 0)
        backlash_cleared = torch.abs(delta) > self.calf_backlash
        should_engage = (~reversed_mask) | backlash_cleared
        effective_calf = torch.where(should_engage, calf_cmd, self.calf_last_pos)
        is_moving = torch.abs(delta) > 1e-5
        self.calf_last_pos = effective_calf
        self.calf_last_dir = torch.where(is_moving, new_dir, self.calf_last_dir)
        target_pos[:, calf_indices] = effective_calf

        # Ring buffer delay
        env_indices = torch.arange(self.num_envs, device=self.device)
        self.action_history[env_indices, self.action_history_idx] = target_pos
        buf_cap = self.max_delay_steps + 1
        d = self.env_delay_ratio
        s = torch.floor(d).long()
        f = d - s.float()
        curr_idx = self.action_history_idx.unsqueeze(1)
        idx_a = ((curr_idx - s) % buf_cap).squeeze(1)
        idx_b = ((curr_idx - s - 1) % buf_cap).squeeze(1)
        target_a = self.action_history[env_indices, idx_a]
        target_b = self.action_history[env_indices, idx_b]
        delayed_target_pos = (1.0 - f) * target_a + f * target_b

        # Software LPF observer update
        rel_ctrl = target_pos - to_tensor(self.robot.data.default_joint_pos)
        new_pos = (1.0 - self.lpf_alpha) * self.obs_joint_pos + self.lpf_alpha * rel_ctrl
        self.obs_joint_vel = (new_pos - self.obs_joint_pos) / dt_ctrl
        self.obs_joint_pos = new_pos
        self.action_history_idx = (self.action_history_idx + 1) % buf_cap

        # Send joint targets to PhysX articulation
        self.robot.set_joint_position_target(delayed_target_pos)

    def _cpg_to_joints(
        self,
        theta: torch.Tensor,
        thigh_amp: torch.Tensor,
        hip_signed: torch.Tensor,
        calf_amp: torch.Tensor,
        thigh_offset: torch.Tensor,
    ) -> torch.Tensor:
        ctrl = torch.zeros(theta.shape[0], 12, device=theta.device, dtype=theta.dtype)
        cmd_vx = self.current_cmd_vel[:, 0]
        cmd_vy = self.current_cmd_vel[:, 1]
        cmd_wz = self.current_cmd_vel[:, 2]
        v = torch.abs(cmd_vx) + torch.abs(cmd_vy) + 0.15 * torch.abs(cmd_wz)

        # Duty factor & priors
        nom_vx = self.cfg.cpg_nom_vx
        k_yaw_thigh = self.cfg.cpg_k_yaw_thigh
        k_yaw_hip = self.cfg.cpg_k_yaw_hip
        k_crab_hip = self.cfg.cpg_k_crab_hip
        vx_scale = torch.clamp(cmd_vx / max(nom_vx, 1e-4), 0.0, 1.4)
        dynamic_duty_factor = torch.clamp(0.60 - 0.10 * (v - 0.20), 0.52, 0.75)

        roll = -torch.asin(
            torch.clamp(to_tensor(self.robot.data.projected_gravity_b)[:, 1], min=-1.0, max=1.0)
        )

        for i, leg in enumerate(LEG_ORDER):
            cpg_hip, cpg_thigh, cpg_calf = IDX[leg]
            j_hip, j_thigh, j_calf = self.dynamic_joint_idx[leg]

            hs = HIP_SIGN[leg]
            ts = THIGH_SIGN[leg]
            cs = CALF_SIGN[leg]

            curr_thigh_amp = thigh_amp[:, i]
            curr_hip_amp = hip_signed[:, i]
            c_amp = calf_amp[:, i]
            calf_offset = c_amp * torch.sin(math.pi * (dynamic_duty_factor - 0.5))

            hip_base = self.cfg.pmtg_roll_comp_gain * roll if leg in ("lf", "lb") else -self.cfg.pmtg_roll_comp_gain * roll
            aa_sign = 1.0 if leg in ("lf", "rb") else -1.0
            crab_sign = 1.0 if leg in ("lf", "lb") else -1.0
            kin_hip_amp = aa_sign * k_yaw_hip * cmd_wz + crab_sign * k_crab_hip * cmd_vy

            ctrl[:, j_hip] = torch.clamp(
                (hs * curr_hip_amp + kin_hip_amp) * theta[:, cpg_thigh] + hip_base,
                -self.cfg.pmtg_hip_command_limit,
                self.cfg.pmtg_hip_command_limit,
            )

            side_sign = -1.0 if leg in ("lf", "lb") else 1.0
            eff_thigh_amp = torch.clamp(
                curr_thigh_amp * vx_scale + side_sign * k_yaw_thigh * cmd_wz,
                -0.45,
                0.45,
            )
            curr_thigh_offset = thigh_offset[:, i]
            ctrl[:, j_thigh] = ts * (eff_thigh_amp * theta[:, cpg_thigh] + curr_thigh_offset)

            calf_wave = c_amp * theta[:, cpg_calf] - calf_offset
            self.cpg_swing_mask[:, i] = calf_wave > 0.0
            stance_amp = torch.minimum(c_amp, torch.full_like(c_amp, self.cfg.pmtg_calf_stance_amp_max))
            stance_limit = torch.minimum(
                stance_amp * torch.sin(math.pi * (dynamic_duty_factor - 0.5)),
                torch.full_like(c_amp, self.cfg.pmtg_calf_stance_ctrl_limit),
            )
            swing_limit_value = (
                self.cfg.pmtg_calf_swing_ctrl_limit_front if leg in ("lf", "rf") else self.cfg.pmtg_calf_swing_ctrl_limit_rear
            )
            swing_limit = torch.full_like(stance_limit, swing_limit_value)

            calf_ctrl = cs * calf_wave
            if cs > 0:
                calf_ctrl = torch.clamp(calf_ctrl, min=-stance_limit, max=swing_limit)
            else:
                calf_ctrl = torch.clamp(calf_ctrl, min=-swing_limit, max=stance_limit)
            calf_safe_min, calf_safe_max = CALF_CTRL_SAFE_LIMITS[leg]
            ctrl[:, j_calf] = torch.clamp(calf_ctrl, min=calf_safe_min, max=calf_safe_max)

        return ctrl

    # ── 2D LiDAR RayCasting & Sector Pooling ──────────────────────────────────

    def _process_lidar_scan(self) -> None:
        """Processes 2D LiDAR ray hits, converts to ranges, and pools 180 rays into 36 sectors."""
        ray_hits_w = to_tensor(self.lidar.data.ray_hits_w)  # (num_envs, 180, 3)
        sensor_pos_w = to_tensor(self.lidar.data.pos_w)     # (num_envs, 3)

        ray_disp = ray_hits_w - sensor_pos_w.unsqueeze(1)
        raw_dist = torch.norm(ray_disp, dim=-1)             # (num_envs, 180)

        # Clamping missed rays (inf / nan / > max_dist)
        invalid = torch.isinf(raw_dist) | torch.isnan(raw_dist) | (raw_dist > self.cfg.lidar_max_dist)
        clean_dist = torch.where(invalid, torch.full_like(raw_dist, self.cfg.lidar_max_dist), raw_dist)

        # Hardware noise & random ray dropout domain randomization during training
        if self.num_envs >= 100:
            noise = torch.randn_like(clean_dist) * self.cfg.lidar_noise_std
            clean_dist = torch.clamp(clean_dist + noise, self.cfg.lidar_min_dist, self.cfg.lidar_max_dist)
            dropout_mask = torch.rand_like(clean_dist) < self.cfg.lidar_dropout_prob
            clean_dist = torch.where(dropout_mask, torch.full_like(clean_dist, self.cfg.lidar_max_dist), clean_dist)

        # Track global minimum clearance across all rays
        self.raw_lidar_min = torch.min(clean_dist, dim=-1)[0]

        # 36 sectors = 180 rays / 5 rays per sector
        # Min-pooling preserves obstacle detection fidelity across the entire angular cone
        rays_per_sector = self.cfg.lidar_num_rays // self.cfg.lidar_num_sectors  # 5
        sectors = clean_dist.view(self.num_envs, self.cfg.lidar_num_sectors, rays_per_sector).amin(dim=-1)
        self.lidar_sectors = sectors

        # Sector partitions: Right (0..14), Center/Front (14..22: ~±22 deg), Left (22..36)
        self.min_right_clr = torch.min(sectors[:, 0:14], dim=-1)[0]
        self.min_front_clr = torch.min(sectors[:, 14:22], dim=-1)[0]
        self.min_left_clr = torch.min(sectors[:, 22:36], dim=-1)[0]

    # ── High-Level Observations (Actor: 48-dim, Critic: 9-dim) ────────────────

    def _get_observations(self) -> dict[str, torch.Tensor]:
        # 1. 36-sector normalized LiDAR ranges [0, 1]
        norm_lidar = self.lidar_sectors / self.cfg.lidar_max_dist  # (N, 36)

        # 2. Regional clearance features: Front, Left, Right (3)
        norm_front = (self.min_front_clr / self.cfg.lidar_max_dist).unsqueeze(-1)
        norm_left = (self.min_left_clr / self.cfg.lidar_max_dist).unsqueeze(-1)
        norm_right = (self.min_right_clr / self.cfg.lidar_max_dist).unsqueeze(-1)

        # 3. IMU features (Roll, Pitch, Gyro Z) (3)
        grav = to_tensor(self.robot.data.projected_gravity_b)
        pitch = torch.asin(-torch.clamp(grav[:, 0], -1.0, 1.0)).unsqueeze(-1)
        roll = -torch.asin(torch.clamp(grav[:, 1], -1.0, 1.0)).unsqueeze(-1)
        gyro_z = to_tensor(self.robot.data.root_ang_vel_b)[:, 2:3]

        # 4. Command features (6)
        curr_cmd = self.current_cmd_vel  # 3: [vx, vy, wz]
        prev_cmd = self.prev_cmd_vel     # 3

        # Actor observation: 36 + 3 + 3 + 3 + 3 = 48
        actor_obs = torch.cat(
            (
                norm_lidar,
                norm_front,
                norm_left,
                norm_right,
                roll,
                pitch,
                gyro_z,
                curr_cmd,
                prev_cmd,
            ),
            dim=-1,
        )

        # Privileged Critic Features (sim-only, 9-dim):
        # true_lin_vel_b(3) + true_ang_vel_b(3) + [norm_front, norm_left, norm_right](3) = 9
        true_lin_vel = to_tensor(self.robot.data.root_lin_vel_b)
        true_ang_vel = to_tensor(self.robot.data.root_ang_vel_b)
        regional_clr = torch.cat([norm_front, norm_left, norm_right], dim=-1)

        privileged_obs = torch.cat(
            (
                true_lin_vel,
                true_ang_vel,
                regional_clr,
            ),
            dim=-1,
        )

        return {"policy": actor_obs, "privileged": privileged_obs}

    # ── Rewards & Terminations ────────────────────────────────────────────────

    def _get_rewards(self) -> torch.Tensor:
        # Pure LiDAR narrow-hallway detection (±20 deg center open while ±70..120 deg sides flank close walls)
        center_front_clr = torch.min(self.lidar_sectors[:, 16:20], dim=-1)[0]
        lat_left = torch.min(self.lidar_sectors[:, 25:30], dim=-1)[0]
        lat_right = torch.min(self.lidar_sectors[:, 6:11], dim=-1)[0]
        in_hallway = (lat_left < 0.75) & (lat_right < 0.75) & (center_front_clr > 0.75)
        in_hallway_f = in_hallway.float()
        eff_front_clr = torch.where(in_hallway, center_front_clr, self.min_front_clr)

        # 1. Forward velocity reward: reward mean forward progress across the 250ms step when front is clear
        lin_vel_x = self.mean_lin_vel_x
        front_safety_weight = torch.clamp((eff_front_clr - 0.45) / 1.0, 0.0, 1.0)
        rew_forward_vel = self.cfg.rew_scale_forward_vel * lin_vel_x * front_safety_weight

        # 2. Corridor-safe clearance reward: weights front openness plus bounded lateral margin (0.42m target)
        front_clr_norm = torch.clamp(eff_front_clr / 1.5, 0.0, 1.0)
        min_side_clr = torch.minimum(self.min_left_clr, self.min_right_clr)
        side_clr_norm = torch.clamp(min_side_clr / 0.42, 0.0, 1.0)
        norm_clr = 0.65 * front_clr_norm + 0.35 * side_clr_norm
        rew_clearance = self.cfg.rew_scale_clearance * norm_clr

        # 3. Directional Obstacle Proximity Penalty:
        # Front caution (< 0.60m) + tight side caution (< 0.32m), safe inside ~0.84m hallways when centered
        front_prox_dist = torch.clamp(eff_front_clr, min=0.0, max=self.cfg.front_caution_dist)
        front_prox_pen = torch.exp(-front_prox_dist / 0.18) * (eff_front_clr < self.cfg.front_caution_dist).float()
        side_prox_dist = torch.clamp(min_side_clr, min=0.0, max=self.cfg.side_caution_dist)
        side_prox_pen = torch.exp(-side_prox_dist / 0.12) * (min_side_clr < self.cfg.side_caution_dist).float()
        rew_obstacle_prox = self.cfg.rew_scale_obstacle_prox * torch.maximum(front_prox_pen, side_prox_pen)

        # 4. Forward Hazard Penalty: penalize commanding high forward vx when front path is blocked
        hazard = (eff_front_clr < 0.65).float() * (self.current_cmd_vel[:, 0] / max(self.cfg.max_cmd_vx, 1e-4))
        rew_forward_hazard = self.cfg.rew_scale_forward_hazard * hazard

        # 4b. 3-Sided Trap Escape Shaping (Un-hackable Potential + Urgency):
        three_side_blocked = (
            (self.min_front_clr < 0.70)
            & (self.min_left_clr < 0.85)
            & (self.min_right_clr < 0.85)
            & (~in_hallway)
        ).float()
        yaw_deficit = torch.clamp(0.30 - torch.abs(self.current_cmd_vel[:, 2]), min=0.0) / 0.30
        rew_trap_block = self.cfg.rew_scale_trap_block * three_side_blocked
        rew_trap_hesitation = self.cfg.rew_scale_trap_hesitation * three_side_blocked * yaw_deficit

        # Encourage decisive turning when any front obstacle enters braking zone (< 0.62m)
        front_only_blocked = ((eff_front_clr < 0.62).float()) * (1.0 - three_side_blocked)
        front_yaw_deficit = torch.clamp(0.25 - torch.abs(self.current_cmd_vel[:, 2]), min=0.0) / 0.25
        rew_front_hesitation = self.cfg.rew_scale_front_hesitation * front_only_blocked * front_yaw_deficit

        valid_step = (self.episode_length_buf > 1).float()
        was_blocked_front = (self.prev_min_front_clr < 0.80).float() * valid_step
        front_clr_delta = torch.clamp(self.min_front_clr - self.prev_min_front_clr, -0.35, 0.35)
        rew_trap_opening = self.cfg.rew_scale_trap_escape * front_clr_delta * was_blocked_front
        rew_trap_escape = rew_trap_block + rew_trap_hesitation + rew_front_hesitation + rew_trap_opening

        # 5. Anti-Stall Penalty: penalize stalling when path ahead is open (>0.65m and aligned in hallways)
        open_corridor = (eff_front_clr > 0.65).float() * torch.maximum(
            (self.min_front_clr >= 0.50).float(), in_hallway_f
        )
        stall_deficit = torch.clamp(0.06 - lin_vel_x, min=0.0) + torch.clamp(0.16 - self.current_cmd_vel[:, 0], min=0.0)
        rew_stall = self.cfg.rew_scale_stall * stall_deficit * open_corridor

        # 5b. Narrow-Hallway Centering & Straight-Line Alignment Bonus
        center_err = torch.abs(lat_left - lat_right)
        center_score = torch.clamp(1.0 - center_err / 0.25, 0.0, 1.0)
        straight_score = torch.exp(-torch.square(self.current_cmd_vel[:, 2] / 0.12))
        forward_score = torch.clamp(lin_vel_x / 0.15, 0.0, 1.0)
        rew_corridor_center = (
            self.cfg.rew_scale_corridor_center * in_hallway_f * center_score * straight_score * forward_score
        )

        # 6. Orientation Stability Penalty: penalize roll and pitch tilts to keep chassis flat & stable
        grav = to_tensor(self.robot.data.projected_gravity_b)
        rew_orientation = self.cfg.rew_scale_orientation * torch.sum(torch.square(grav[:, :2]), dim=-1)

        # 7. Straight Path Yaw & Lateral Velocity Penalties: commit cleanly to vx=(0.20, 0, 0) when aligned
        hallway_centered = in_hallway & (center_err < 0.10)
        open_front = ((self.min_front_clr > 0.90) | hallway_centered).float()
        rew_straight_yaw = self.cfg.rew_scale_straight_yaw * torch.square(self.current_cmd_vel[:, 2]) * open_front
        clear_sides = (
            ((self.min_front_clr > 0.85) & (self.min_left_clr > 0.65) & (self.min_right_clr > 0.65))
            | hallway_centered
        ).float()
        vy_norm_sq = torch.square(self.current_cmd_vel[:, 1] / max(self.cfg.max_cmd_vy, 1e-4))
        rew_straight_vy = self.cfg.rew_scale_straight_vy * vy_norm_sq * (0.15 + 0.85 * clear_sides)

        # 7b. Decisive Direction Consistency & Axis Parsimony
        vy_flip = ((self.current_cmd_vel[:, 1] * self.prev_cmd_vel[:, 1]) < -1e-4).float() * (
            torch.minimum(torch.abs(self.current_cmd_vel[:, 1]), torch.abs(self.prev_cmd_vel[:, 1]))
            / max(self.cfg.max_cmd_vy, 1e-4)
        )
        wz_flip = ((self.current_cmd_vel[:, 2] * self.prev_cmd_vel[:, 2]) < -1e-4).float() * (
            torch.minimum(torch.abs(self.current_cmd_vel[:, 2]), torch.abs(self.prev_cmd_vel[:, 2]))
            / max(self.cfg.max_cmd_wz, 1e-4)
        )
        rew_sign_flip = self.cfg.rew_scale_sign_flip * (vy_flip + wz_flip) * valid_step

        # Bounded micro-leakage bump: zero at exact deadband (0.0) and zero when committed (|s| >= 0.35),
        # peaking on wishy-washy sub-threshold drift so unused axes drop into deadband cleanly.
        t_micro = torch.clamp(torch.abs(self.last_s_cmd) / 0.35, 0.0, 1.0)
        micro_leak = 4.0 * t_micro * (1.0 - t_micro)
        rew_axis_parsimony = self.cfg.rew_scale_axis_parsimony * torch.sum(micro_leak, dim=-1)

        # 8. Command Smoothness Penalty
        cmd_diff = torch.norm(self.current_cmd_vel - self.prev_cmd_vel, dim=-1)
        rew_cmd_smooth = self.cfg.rew_scale_cmd_smooth * torch.square(cmd_diff)

        # 9. Crash & Collision Termination Penalty
        collision = self._last_termination_masks["collision"].float()
        rew_collision = self.cfg.rew_scale_collision * collision

        # 10. Active 40-Second Survival Bonus: strictly awarded when actively walking in open/corridor space
        active_mask = ((lin_vel_x > 0.04) & (self.current_cmd_vel[:, 0] > 0.14) & (eff_front_clr >= 0.65)).float()
        alive = (1.0 - self.reset_terminated.float()) * active_mask
        rew_alive = self.cfg.rew_scale_alive * alive

        total_reward = (
            rew_forward_vel
            + rew_clearance
            + rew_obstacle_prox
            + rew_forward_hazard
            + rew_trap_escape
            + rew_stall
            + rew_corridor_center
            + rew_orientation
            + rew_straight_yaw
            + rew_straight_vy
            + rew_sign_flip
            + rew_axis_parsimony
            + rew_cmd_smooth
            + rew_collision
            + rew_alive
        )

        # Extras logging for TensorBoard
        pure_straight = (
            (self.current_cmd_vel[:, 0] > 0.12)
            & (self.current_cmd_vel[:, 1].abs() < 1e-4)
            & (self.current_cmd_vel[:, 2].abs() < 1e-4)
        ).float()
        pure_turn = (
            (self.current_cmd_vel[:, 0] < 1e-4)
            & (self.current_cmd_vel[:, 1].abs() < 1e-4)
            & (self.current_cmd_vel[:, 2].abs() > 0.10)
        ).float()
        pure_strafe = (
            (self.current_cmd_vel[:, 0] < 1e-4)
            & (self.current_cmd_vel[:, 1].abs() > 0.02)
            & (self.current_cmd_vel[:, 2].abs() < 1e-4)
        ).float()

        self.extras["log"] = {
            "nav/rew_forward_vel": rew_forward_vel.mean().item(),
            "nav/rew_clearance": rew_clearance.mean().item(),
            "nav/rew_obstacle_prox": rew_obstacle_prox.mean().item(),
            "nav/rew_forward_hazard": rew_forward_hazard.mean().item(),
            "nav/rew_trap_escape": rew_trap_escape.mean().item(),
            "nav/rew_stall": rew_stall.mean().item(),
            "nav/rew_corridor_center": rew_corridor_center.mean().item(),
            "nav/rew_orientation": rew_orientation.mean().item(),
            "nav/rew_straight_yaw": rew_straight_yaw.mean().item(),
            "nav/rew_straight_vy": rew_straight_vy.mean().item(),
            "nav/rew_sign_flip": rew_sign_flip.mean().item(),
            "nav/rew_axis_parsimony": rew_axis_parsimony.mean().item(),
            "nav/rew_cmd_smooth": rew_cmd_smooth.mean().item(),
            "nav/rew_collision": rew_collision.mean().item(),
            "nav/rew_alive": rew_alive.mean().item(),
            "nav/min_clearance_mean": self.raw_lidar_min.mean().item(),
            "nav/min_front_clr_mean": self.min_front_clr.mean().item(),
            "nav/cmd_vx_mean": self.current_cmd_vel[:, 0].mean().item(),
            "nav/cmd_vy_mean": self.current_cmd_vel[:, 1].mean().item(),
            "nav/cmd_wz_mean": self.current_cmd_vel[:, 2].abs().mean().item(),
            "nav/in_hallway_frac": in_hallway_f.mean().item(),
            "nav/pure_straight_frac": pure_straight.mean().item(),
            "nav/pure_turn_frac": pure_turn.mean().item(),
            "nav/pure_strafe_frac": pure_strafe.mean().item(),
            "nav/distance_walked_mean": self.episode_distance_walked.mean().item(),
        }

        return total_reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.episode_length_buf >= self.max_episode_length - 1

        # 1. Collision termination: LiDAR detected distance < 0.22m (chassis contact with obstacle/wall)
        collision = self.raw_lidar_min < self.cfg.collision_dist_threshold

        # 2. Base collapse: robot height < 0.07m
        base_h = to_tensor(self.robot.data.root_pos_w)[:, 2]
        collapsed = base_h < 0.07

        # 3. Excessive tilt: pitch/roll > max_roll_pitch
        grav = to_tensor(self.robot.data.projected_gravity_b)
        max_grav = math.sin(self.cfg.max_roll_pitch)
        over_tilted = torch.any(torch.abs(grav[:, :2]) > max_grav, dim=1)

        terminated = collision | collapsed | over_tilted

        self._last_termination_masks["collision"] = collision
        self._last_termination_masks["collapsed"] = collapsed
        self._last_termination_masks["over_tilted"] = over_tilted
        self._last_termination_masks["timeout"] = time_out

        return terminated, time_out

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        super()._reset_idx(env_ids)

        # Reset robot pose to environment terrain origin
        default_root_state = self.robot.data.default_root_state[env_ids].clone()
        default_root_state[:, :3] += self.scene.env_origins[env_ids]
        # Upright initial heading randomization in Isaac Lab 3.0 Warp quaternion convention [qx, qy, qz, qw]
        rand_yaw = torch.empty((len(env_ids),), device=self.device).uniform_(-math.pi, math.pi)
        default_root_state[:, 3] = 0.0
        default_root_state[:, 4] = 0.0
        default_root_state[:, 5] = torch.sin(0.5 * rand_yaw)
        default_root_state[:, 6] = torch.cos(0.5 * rand_yaw)

        joint_pos = self.robot.data.default_joint_pos[env_ids]
        joint_vel = self.robot.data.default_joint_vel[env_ids]

        self.robot.write_root_pose_to_sim(default_root_state[:, :7], env_ids)
        self.robot.write_root_velocity_to_sim(default_root_state[:, 7:], env_ids)
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)

        # Reset CPG oscillators & command state
        self.cpg_trot.reset_idx(env_ids, 1)
        self.actions_hl[env_ids] = 0.0
        self.prev_actions_hl[env_ids] = 0.0
        self.current_cmd_vel[env_ids] = 0.0
        self.current_cmd_vel[env_ids, 0] = 0.15
        self.prev_cmd_vel[env_ids] = self.current_cmd_vel[env_ids].clone()
        self.last_s_cmd[env_ids] = 0.0
        self.low_level_actions[env_ids] = 0.0
        self.cpg_swing_mask[env_ids] = False

        # Reset distance walked tracker & LiDAR clearance buffers
        self.episode_distance_walked[env_ids] = 0.0
        self.mean_lin_vel_x[env_ids] = 0.0
        self.prev_root_pos_xy[env_ids] = default_root_state[:, :2]
        self.raw_lidar_min[env_ids] = self.cfg.lidar_max_dist
        self.min_front_clr[env_ids] = self.cfg.lidar_max_dist
        self.prev_min_front_clr[env_ids] = self.cfg.lidar_max_dist
        self.min_left_clr[env_ids] = self.cfg.lidar_max_dist
        self.min_right_clr[env_ids] = self.cfg.lidar_max_dist
        self.lidar_sectors[env_ids] = self.cfg.lidar_max_dist

        # Reset observer & delay (matching Stage 1 Arm 1 [0.33, 0.80] delay ratio)
        self.obs_joint_pos[env_ids] = 0.0
        self.obs_joint_vel[env_ids] = 0.0
        self.action_history[env_ids] = to_tensor(self.robot.data.default_joint_pos)[env_ids].unsqueeze(1).expand(-1, self.action_history.shape[1], -1)
        self.action_history_idx[env_ids] = 0
        self.env_delay_ratio[env_ids] = torch.empty((len(env_ids), 1), device=self.device).uniform_(0.33, 0.80)

        # Reset backlash deadband
        lo, hi = self.cfg.calf_backlash_range_rad
        self.calf_backlash[env_ids] = torch.rand(len(env_ids), 4, device=self.device) * (hi - lo) + lo
        self.calf_last_pos[env_ids] = 0.0
        self.calf_last_dir[env_ids] = 0.0

