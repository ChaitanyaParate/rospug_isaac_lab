# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math
import torch
from collections.abc import Sequence

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
import warp as wp
from rospug.robots.cpg import (
    VectorizedCPGController,
    LEG_ORDER,
    IDX,
    JOINT_IDX,
    HIP_SIGN,
    THIGH_SIGN,
    CALF_SIGN,
    # NOTE: THIGH_AMP / HIP_AMP / HIP_DELTA_SCALE removed — PMTG policy outputs
    # absolute amplitudes directly; these constants are no longer needed in sim.
    FRONT_THIGH_OFFSET,
    BACK_THIGH_OFFSET,
)


def to_tensor(x):
    if "warp" in str(type(x)):
        return wp.to_torch(x)
    return x


from .command_sampling import sample_commands
from .rospug_env_cfg import RospugEnvCfg

# Hardware-calibrated calf command bounds, expressed as semantic joint-control
# radians relative to each servo's neutral. Derived from the per-servo physical
# end-stops with a 30-PWM safety margin, using the measured cubic PWM/angle fits:
# FL/ID6 400..630, FR/ID3 370..660, BL/ID12 385..590, BR/ID9 375..620.
# These are actuator safety limits, not per-leg gait-shaping clamps.
CALF_CTRL_SAFE_LIMITS = {
    "lf": (-0.5960, 0.4583),
    "rf": (-0.7847, 0.6002),
    "lb": (-0.4408, 0.5199),
    "rb": (-0.5401, 0.6100),
}


class RospugEnv(DirectRLEnv):
    cfg: RospugEnvCfg

    def __init__(self, cfg: RospugEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        # DEBUG: Print actual joint names
        print(f"\n\n[DEBUG JOINT NAMES]: {self.robot.data.joint_names}\n\n")

        self.actions = torch.zeros(
            self.num_envs, self.cfg.action_space, device=self.device
        )
        self.previous_actions = torch.zeros_like(self.actions)

        # Swing overtime tracking: counts consecutive steps each foot is above clearance_target.
        # Used to penalize permanent-swing local optima (e.g. RB elevated for entire episode).
        # Shape: (num_envs, 4) — one counter per leg. Reset to 0 when foot touches down.
        self.swing_steps = torch.zeros(self.num_envs, 4, device=self.device)
        # Physical swing-phase mask from the same CPG calf waveform used to build targets.
        # Positive calf_wave marks the commanded CPG swing half-cycle before CALF_SIGN.
        self.cpg_swing_mask = torch.zeros(
            self.num_envs, 4, dtype=torch.bool, device=self.device
        )
        self._last_termination_masks = {
            name: torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            for name in ("collapsed", "over_tilted", "knee_collision", "spinning", "timeout")
        }
        self._last_termination_events = []

        # Hardware control delay randomization buffer
        # IMPORTANT: the ring buffer advances once per CONTROL step, so delay_steps must be
        # measured in control-step units (not physics substep units).
        # control_dt_ms = sim.dt * decimation * 1000 = (1/120) * 6 * 1000 = 50 ms at 20 Hz.
        self.ctrl_dt_ms = self.cfg.sim.dt * self.cfg.decimation * 1000.0
        self.max_delay_steps = max(2, int(math.ceil(self.cfg.ctrl_delay_range_ms[1] / self.ctrl_dt_ms)))
        self.action_history = torch.zeros(self.num_envs, self.max_delay_steps + 1, 12, device=self.device)
        self.action_history_idx = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.env_delay_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.env_delay_ratio = torch.zeros(self.num_envs, 1, device=self.device)

        # ── Software Actuator Observer for Observation Feedback (matches pug_rl_node.py) ─────
        # Supports either nominal 1st-order LPF (tau=40ms) or H2 calibrated 2nd-order LTI observer
        # (wn=22.492 rad/s, zeta=0.889) which reduces observation estimation MAE by 52.3% on hardware.
        self.obs_joint_pos = torch.zeros(self.num_envs, 12, device=self.device)
        self.obs_joint_vel = torch.zeros(self.num_envs, 12, device=self.device)
        self.observer_type = getattr(self.cfg, "observer_type", "calibrated_2nd_order")

        # Nominal 1st-order parameters (legacy fallback)
        self.actuator_tau = torch.full((self.num_envs, 1), getattr(self.cfg, "observer_tau_nom", 0.04), device=self.device)
        self.lpf_alpha = (self.cfg.sim.dt * self.cfg.decimation) / (self.actuator_tau + (self.cfg.sim.dt * self.cfg.decimation))

        # Calibrated 2nd-order bilinear / Tustin discrete filter coefficients
        dt_ctrl = float(self.cfg.sim.dt * self.cfg.decimation)
        wn = float(getattr(self.cfg, "observer_wn", 22.492))
        zeta = float(getattr(self.cfg, "observer_zeta", 0.889))
        denom = (4.0 / (dt_ctrl**2)) + (4.0 * zeta * wn / dt_ctrl) + (wn**2)
        self.obs_b0 = float((wn**2) / denom)
        self.obs_b1 = float((2.0 * wn**2) / denom)
        self.obs_b2 = float((wn**2) / denom)
        self.obs_a1 = float((-8.0 / (dt_ctrl**2) + 2.0 * (wn**2)) / denom)
        self.obs_a2 = float((4.0 / (dt_ctrl**2) - 4.0 * zeta * wn / dt_ctrl + (wn**2)) / denom)

        # 2nd-order state history buffers
        self.obs_u_prev1 = torch.zeros(self.num_envs, 12, device=self.device)
        self.obs_u_prev2 = torch.zeros(self.num_envs, 12, device=self.device)
        self.obs_y_prev1 = torch.zeros(self.num_envs, 12, device=self.device)
        self.obs_y_prev2 = torch.zeros(self.num_envs, 12, device=self.device)

        self.gravity_bias = torch.zeros(self.num_envs, 3, device=self.device)

        # ── Calf backlash (four-bar linkage hysteresis) ───────────────────────
        # Physical deadband: 3°–5° (0.052–0.087 rad) per hw_characterisation_angles.json Test 13.
        # Per-env sampled on reset. Deadband prevents sim from rewarding precision the hardware
        # cannot achieve due to mechanical play in the calf linkage.
        # Calf joint order: [lf_calf, lb_calf, rf_calf, rb_calf] (filled after dynamic_joint_idx resolved)
        self.calf_backlash = torch.zeros(self.num_envs, 4, device=self.device)  # per-env deadband width [rad]
        self.calf_last_pos = torch.zeros(self.num_envs, 4, device=self.device)  # engaged linkage position
        self.calf_last_dir = torch.zeros(self.num_envs, 4, device=self.device)  # last motion direction (+1/-1/0)

        # velocity command (x, y, yaw)
        self.velocity_command = torch.tensor(
            self.cfg.velocity_command, device=self.device
        ).repeat(self.num_envs, 1)
        self.cmd_resample_counter = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        # CPG controllers
        self.cpg_trot = VectorizedCPGController(self.num_envs, 1, self.device)
        self.cpg_walk = VectorizedCPGController(self.num_envs, 3, self.device)

        # Calf body indices in robot.data.body_pos_w / body_vel_w
        # Resolved after super().__init__() which calls _setup_scene.
        # Explicitly mapped in LEG_ORDER = ['lf', 'lb', 'rf', 'rb'] from USD hierarchy:
        LEG_CALF_MAP = {"lf": "calf_Link_2", "lb": "calf_Link_4", "rf": "calf_Link_1", "rb": "calf_Link_3"}
        LEG_THIGH_MAP = {"lf": "thigh_Link_2", "lb": "thigh_Link_4", "rf": "thigh_Link_1", "rb": "thigh_Link_3"}
        self.calf_body_indices = [self.robot.find_bodies(f".*{LEG_CALF_MAP[leg]}.*")[0][0] for leg in LEG_ORDER]
        self.thigh_body_indices = [self.robot.find_bodies(f".*{LEG_THIGH_MAP[leg]}.*")[0][0] for leg in LEG_ORDER]

        # Local foot tip position relative to calf link origin
        # Derived from exact USD collision mesh geometry in pug_v5.usd:
        # LF (calf_Link_2) & LB (calf_Link_4): Leg axis extends along local +Y to +0.0945m
        # RF (calf_Link_1) & RB (calf_Link_3): Leg axis extends along local +X to +0.0945m
        # Distal contact sphere is radius 10mm centered at 0.0909m.
        self.local_foot = torch.tensor(
            [
                [0.0, 0.0945, -0.0038],  # LF (calf_Link_2)
                [0.0, 0.0945, -0.0038],  # LB (calf_Link_4)
                [0.0945, 0.0, -0.0038],  # RF (calf_Link_1)
                [0.0945, 0.0, -0.0038],  # RB (calf_Link_3)
            ],
            device=self.device,
        )

        # Dynamically map joints based on Isaac Lab's internal sorting
        self.dynamic_joint_idx = {}
        for leg in LEG_ORDER:
            try:
                hip = self.robot.data.joint_names.index(f"{leg}_joint")
                thigh = self.robot.data.joint_names.index(f"{leg}_thigh")
                calf = self.robot.data.joint_names.index(f"{leg}_calf")
                self.dynamic_joint_idx[leg] = (hip, thigh, calf)
            except ValueError as e:
                print(f"[ERROR] Could not find joints for {leg}: {e}")
                print(f"Available joints: {self.robot.data.joint_names}")
                raise e

        # Tracks base height at the START of each episode (for episode-length vs
        # starting-height correlation analysis). Filled on reset, read on termination.
        self._episode_start_height = torch.zeros(self.num_envs, device=self.device)

        # Cache calf joint indices as a tensor (used each step in deadband logic; avoids per-step list rebuild)
        self.calf_joint_indices = torch.tensor(
            [self.dynamic_joint_idx[leg][2] for leg in LEG_ORDER],  # [lf_calf, lb_calf, rf_calf, rb_calf]
            dtype=torch.long, device=self.device
        )

    def _setup_scene(self):
        self.robot = Articulation(self.cfg.robot_cfg)
        # add ground plane with high friction (rubber tips on hard surface)
        ground_cfg = GroundPlaneCfg(
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=1.0,
                dynamic_friction=1.0,
            )
        )
        spawn_ground_plane(prim_path="/World/ground", cfg=ground_cfg)
        # clone and replicate
        self.scene.clone_environments(copy_from_source=False)
        # we need to explicitly filter collisions for CPU simulation
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[])
        # add articulation to scene
        self.scene.articulations["robot"] = self.robot
        # add lights
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    def _sample_velocity_commands(self, env_ids: Sequence[int] | torch.Tensor):
        n = len(env_ids)
        if n == 0 or self.num_envs < 100:
            return
        self.velocity_command[env_ids] = sample_commands(
            n,
            vx_range=self.cfg.cmd_vx_range,
            vy_range=self.cfg.cmd_vy_range,
            yaw_range=self.cfg.cmd_yaw_range,
            mode_probs=self.cfg.cmd_mode_probs,
            pivot_fraction=self.cfg.cmd_pivot_fraction,
            device=self.device,
        )

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.previous_actions = self.actions.clone()
        self.actions = actions.clone()

        # Mid-episode command resampling (Stage 1 omnidirectional exploration)
        if self.num_envs >= 100:
            self.cmd_resample_counter += 1
            ctrl_dt = self.cfg.sim.dt * self.cfg.decimation
            resample_interval_steps = max(20, int(getattr(self.cfg, "cmd_resample_interval_s", 5.0) / ctrl_dt))
            resample_mask = self.cmd_resample_counter >= resample_interval_steps
            if resample_mask.any():
                resample_ids = resample_mask.nonzero(as_tuple=True)[0]
                self._sample_velocity_commands(resample_ids)
                self.cmd_resample_counter[resample_ids] = 0

    def _apply_action(self) -> None:
        dt = self.cfg.sim.dt * self.cfg.decimation  # Full control-step dt (e.g. 1/120 × 6 = 1/20 s at 20 Hz)
        # CRITICAL: _apply_action() is called ONCE per control step (after decimation physics sub-steps).
        # The CPG must advance by the full control-step duration, not just one physics sub-step.
        # Bug: using sim.dt alone = 1/120 s caused the CPG to run at 120 Hz (6× too fast at decimation=6).

        # ── GPO: Growing Policy Optimization action transformation ───────────
        # Reference: "GPO: Growing Policy Optimization for Legged Robot"
        #
        # Instead of executing raw Gaussian samples a_t directly, apply:
        #   ã_t = βt · tanh(a_t / βt)
        #
        # where βt follows a Gompertz growth curve from β_min=0.25 to β_max=1.0.
        # This restricts the effective action space during early training
        # (low gradient variance, fast convergence to local optimum), then
        # gradually expands it. Proven to match or exceed standard PPO
        # asymptotically while being structurally equivalent (same IS ratio).
        # Gompertz curve: βt = β_min + (β_max - β_min) * exp(-exp(-k*(t/T_gpo - t0)))
        # Tuned to reach full authority (beta_t = 1.0) at iteration 2500 (T_gpo = 2500, k=7.0, t0=0.33):
        #   beta≈0.25 at iter 0 (safe CPG baseline + 25% policy authority)
        #   beta≈0.65 at iter 1000 (~65% authority)
        #   beta≈0.85 at iter 1500 (~85% authority)
        #   beta≈0.95 at iter 2000 (~95% authority)
        #   beta=1.00 at iter 2500+ (fully open)
        T_gpo = float(getattr(self.cfg, "gpo_full_authority_iter", 2500))
        # ⚠️ BUG-FIX (resume): common_step_counter resets to 0 when resuming from a
        # checkpoint even though the policy is already at iteration N. This caused the
        # Gompertz schedule to restart at beta_t≈0.11 (fully restricted) for ~200 iters
        # after every resume, crippling an already-trained policy.
        # Fix: add cfg.resume_start_iter as a known offset so the schedule correctly
        # positions itself at the checkpoint's true iteration.
        # In Isaac Lab DirectRLEnv, common_step_counter increments by 1 per env.step().
        steps_taken = float(self.common_step_counter)
        iters_per_diag = int(self.cfg.num_steps_per_env * 100)
            
        t = steps_taken / float(self.cfg.num_steps_per_env) + float(self.cfg.resume_start_iter)
        k, t0 = 7.0, 0.33
        beta_min = float(getattr(self.cfg, "gpo_beta_min", 0.25))
        beta_max = float(getattr(self.cfg, "gpo_beta_max", 1.0))

        # In play.py, step_counter starts at 0.
        # If resume_start_iter > 0 is configured, match the checkpoint's actual training beta_t.
        # Otherwise, assume full open authority (beta_t = 1.0) for fully trained policies.
        # When t >= T_gpo (iter 2500+), the GPO gate is fully open (beta_t = 1.0).
        if self.num_envs < 100:
            if self.cfg.resume_start_iter > 0:
                t_eval = float(self.cfg.resume_start_iter)
                if t_eval >= T_gpo:
                    beta_t, f_t = 1.0, 1.0
                else:
                    f_t = math.exp(-math.exp(-k * (t_eval / T_gpo - t0)))
                    beta_t = beta_min + (beta_max - beta_min) * f_t
                    beta_t = min(beta_max, max(beta_min, beta_t))
            else:
                beta_t = 1.0
                f_t = 1.0
        elif t >= T_gpo:
            beta_t = 1.0
            f_t = 1.0
        else:
            f_t = math.exp(-math.exp(-k * (t / T_gpo - t0)))
            beta_t = beta_min + (beta_max - beta_min) * f_t
            beta_t = min(beta_max, max(beta_min, beta_t))

        # DIAGNOSTIC — prints every 100 RSL-RL iterations to verify beta schedule.
        # Expected: beta_t≈0.10 at iter 0, ≈0.44 at iter 1000, ≈0.76 at iter 1500, ≈0.92 at iter 2000, 1.00 at iter 3000+.
        if self.num_envs >= 100 and self.common_step_counter % iters_per_diag == 0:
            print(
                f"[GPO] step={self.common_step_counter:,} "
                f"| approx_iter={t:.1f}/{T_gpo:.0f} (full_open={T_gpo:.0f}) "
                f"| f_t={f_t:.4f} "
                f"| beta_t={beta_t:.4f}"
            )

        # Store for TensorBoard logging in _get_rewards() (M5)
        self._beta_t = beta_t

        # Smooth bounded transformation (differentiable, saturates at ±beta_t)
        gpo_actions = beta_t * torch.tanh(self.actions / beta_t)

        # Safety backstop: hard clamp in case of any residual numerical instability
        safe_actions = torch.clamp(gpo_actions, -3.0, 3.0)
        # ─────────────────────────────────────────────────────────────────────

        # ── PMTG decode: policy outputs absolute amplitudes ───────────────────
        # actions[:, 0:4]  = thigh_amp logits  → sigmoid → [THIGH_MIN, THIGH_MAX]
        # actions[:, 4:8]  = hip_signed logits → tanh    → [-HIP_MAX,  +HIP_MAX]
        # actions[:, 8:12] = calf_amp logits   → sigmoid → [CALF_MIN,  CALF_MAX] per leg
        #
        # GPO init: sigmoid(0)=0.5, tanh(0)=0 at beta_t=0.1 start:
        #   thigh_amp  ≈ (0.06+0.35)/2 = 0.205 rad  (valid trot)
        #   hip_signed ≈ 0.0 rad                    (no lateral bias)
        #   calf_amp   ≈ 0.975 rad for all four legs (bounds [0.40, 1.55])
        thigh_logits = safe_actions[:, 0:4]
        hip_logits   = safe_actions[:, 4:8]
        calf_logits  = safe_actions[:, 8:12]
        thigh_offset_logits = safe_actions[:, 12:16]

        thigh_amp  = self.cfg.pmtg_thigh_amp_min + (
            self.cfg.pmtg_thigh_amp_max - self.cfg.pmtg_thigh_amp_min
        ) * torch.sigmoid(thigh_logits)   # (N,4) ∈ [0.06, 0.35] rad

        hip_signed = self.cfg.pmtg_hip_amp_max * torch.tanh(hip_logits)  # (N,4) ∈ [-0.20, 0.20]

        # Calf bounds differ front/rear to preserve validated swing/stance geometry.
        # LEG_ORDER = [lf, lb, rf, rb] → front mask = [True, False, True, False]
        front_calf_mask = torch.tensor([True, False, True, False], dtype=torch.bool, device=self.device)
        calf_max = torch.where(
            front_calf_mask,
            torch.full((4,), self.cfg.pmtg_calf_amp_max_front, device=self.device),
            torch.full((4,), self.cfg.pmtg_calf_amp_max_rear,  device=self.device),
        )  # (4,) broadcast over N envs
        calf_amp = self.cfg.pmtg_calf_amp_min + (
            calf_max - self.cfg.pmtg_calf_amp_min
        ) * torch.sigmoid(calf_logits)    # (N,4) ∈ [0.40, 1.55] rad
        
        thigh_offset = self.cfg.pmtg_thigh_offset_max * torch.sigmoid(thigh_offset_logits)  # (N,4) ∈ [0.0, +MAX]

        # Pure Trot — no gait blending. alpha is fixed at 1.0.
        # Walk oscillator is not stepped to save compute.

        theta_trot = self.cpg_trot.step(dt)

        ctrl_trot = self._cpg_to_joints(theta_trot, thigh_amp, hip_signed, calf_amp, thigh_offset, 1)

        target_pos = ctrl_trot
        target_pos += to_tensor(self.robot.data.default_joint_pos)

        # ── Lazy-init joint limit tensors (computed once, cached as class members) ──
        if not hasattr(self, '_joint_lo_abs'):
            _R = 238.73  # PWM-to-rad scale: 1000 / (240° in rad) = 1000/4.1888
            _lo = torch.tensor([
                # hips [lf=0, lb=1, rf=2, rb=3]
                (325 - 500) / _R,   # lf_hip
                (500 - 655) / _R,   # lb_hip  (BL formula: 500-PWM_HI; PWM_HI=685-30=655)
                (500 - 655) / _R,   # rf_hip  (FR formula: 500-PWM_HI; PWM_HI=685-30=655)
                (330 - 500) / _R,   # rb_hip
                # thighs [lf=4, lb=5, rf=6, rb=7]
                (260 - 700) / _R,   # lf_thigh
                (700 - 770) / _R,   # lb_thigh (BL formula: 700-PWM_HI)
                (130 - 300) / _R,   # rf_thigh
                (300 - 770) / _R,   # rb_thigh (BR formula: 300-PWM_HI)
                # calves [lf=8, lb=9, rf=10, rb=11]
                # ctrl = Neutral_Angle - Physical_Angle (from pug_rl_node.py)
                # Max Physical Angle (leg straightest) -> Min ctrl
                # LF: 80.7° - 114.0° = -33.3° = -0.581 rad
                # LB: 84.0° - 122.5° = -38.5° = -0.672 rad
                # RF: 80.7° - 133.0° = -52.3° = -0.913 rad
                # RB: 83.2° - 123.0° = -39.8° = -0.695 rad
                -0.581, -0.672, -0.913, -0.695,
            ], device=self.device)
            _hi = torch.tensor([
                # hips
                (550 - 500) / _R,   # lf_hip
                (500 - 465) / _R,   # lb_hip
                (500 - 440) / _R,   # rf_hip
                (550 - 500) / _R,   # rb_hip  (BR_hip PWM_HI=580-30=550 -> +0.209 rad outward)
                # thighs
                (855 - 700) / _R,   # lf_thigh
                (700 - 240) / _R,   # lb_thigh
                (770 - 300) / _R,   # rf_thigh
                (300 -  30) / _R,   # rb_thigh
                # calves
                # Min Physical Angle (leg fully bent) -> Max ctrl
                # LF: 80.7° - 39.5° = 41.2° = 0.719 rad
                # LB: 84.0° - 48.0° = 36.0° = 0.628 rad
                # RF: 80.7° - 39.0° = 41.7° = 0.728 rad
                # RB: 83.2° - 37.5° = 45.7° = 0.798 rad
                0.719, 0.628, 0.728, 0.798,
            ], device=self.device)
            # Convert relative-to-URDF-zero to absolute sim frame (same offset as target_pos += default_jp)
            _default_jp = to_tensor(self.robot.data.default_joint_pos)[0]  # (12,) uniform across envs
            self._joint_lo_abs = (_lo + _default_jp).unsqueeze(0)  # (1, 12) for broadcasting
            self._joint_hi_abs = (_hi + _default_jp).unsqueeze(0)  # (1, 12) for broadcasting
        target_pos = torch.clamp(target_pos, min=self._joint_lo_abs, max=self._joint_hi_abs)

        # ── Calf backlash deadband (Item 3) ───────────────────────────────────
        # Models the 3°–5° mechanical play in the four-bar calf linkage.
        # When the commanded calf reverses direction, the command must travel through
        # the full backlash window before the linkage "engages" and actually moves.
        # calf_joint_indices: [lf_calf, lb_calf, rf_calf, rb_calf] from dynamic_joint_idx
        calf_indices = self.calf_joint_indices           # (4,) cached tensor: [lf_calf, lb_calf, rf_calf, rb_calf]
        calf_cmd = target_pos[:, calf_indices]          # (N, 4) desired absolute calf position
        delta = calf_cmd - self.calf_last_pos           # signed displacement from last engaged pos
        new_dir = torch.sign(delta)                     # +1 / -1 / 0
        # Detect reversal: direction changed AND last_dir was non-zero
        reversed_mask = (new_dir * self.calf_last_dir < 0)  # True where direction flipped
        # When reversed: only update engagement once |delta| > backlash
        # When not reversed (continuing or starting): engage immediately
        backlash_cleared = torch.abs(delta) > self.calf_backlash
        # Engaged position updates only if: (a) not reversed, or (b) reversed but backlash cleared
        should_engage = (~reversed_mask) | backlash_cleared
        effective_calf = torch.where(should_engage, calf_cmd, self.calf_last_pos)
        # Update state (only update direction when actually moving)
        is_moving = torch.abs(delta) > 1e-5
        self.calf_last_pos = effective_calf
        self.calf_last_dir = torch.where(is_moving, new_dir, self.calf_last_dir)
        target_pos[:, calf_indices] = effective_calf

        # Write to history buffer
        env_indices = torch.arange(self.num_envs, device=self.device)
        self.action_history[env_indices, self.action_history_idx] = target_pos

        # Read from history buffer with continuous sub-step delay interpolation
        buf_cap = self.max_delay_steps + 1
        # d is continuous delay in units of control steps: delay_time / dt_ctrl
        d = self.env_delay_ratio  # shape: (num_envs, 1)
        s = torch.floor(d).long()  # integer steps
        f = d - s.float()          # fractional sub-step remainder in [0, 1)

        curr_idx = self.action_history_idx.unsqueeze(1)    # (num_envs, 1)
        idx_a = ((curr_idx - s) % buf_cap).squeeze(1)       # (num_envs,)
        idx_b = ((curr_idx - s - 1) % buf_cap).squeeze(1)   # (num_envs,)

        target_a = self.action_history[env_indices, idx_a]  # (num_envs, 12)
        target_b = self.action_history[env_indices, idx_b]  # (num_envs, 12)
        delayed_target_pos = (1.0 - f) * target_a + f * target_b

        # ── Update software observer state ──
        # Observer input routing (resolving observer-path confound for RSS 2027):
        # By default, observer receives immediate target_pos (matching deployment in pug_rl_node.py line 2197).
        # If observer_receives_delayed_target=True, observer receives delayed_target_pos.
        if getattr(self.cfg, "observer_receives_delayed_target", False):
            rel_ctrl = delayed_target_pos - to_tensor(self.robot.data.default_joint_pos)
        else:
            rel_ctrl = target_pos - to_tensor(self.robot.data.default_joint_pos)
        dt_ctrl = self.cfg.sim.dt * self.cfg.decimation
        if self.observer_type == "calibrated_2nd_order":
            new_pos = (
                self.obs_b0 * rel_ctrl
                + self.obs_b1 * self.obs_u_prev1
                + self.obs_b2 * self.obs_u_prev2
                - self.obs_a1 * self.obs_y_prev1
                - self.obs_a2 * self.obs_y_prev2
            )
            self.obs_u_prev2.copy_(self.obs_u_prev1)
            self.obs_u_prev1.copy_(rel_ctrl)
            self.obs_y_prev2.copy_(self.obs_y_prev1)
            self.obs_y_prev1.copy_(new_pos)
        else:
            new_pos = (1.0 - self.lpf_alpha) * self.obs_joint_pos + self.lpf_alpha * rel_ctrl

        self.obs_joint_vel = (new_pos - self.obs_joint_pos) / dt_ctrl
        self.obs_joint_pos = new_pos

        # Advance ring buffer index (modulo = allocated capacity = max_delay_steps + 1)
        self.action_history_idx = (self.action_history_idx + 1) % (self.max_delay_steps + 1)

        self.robot.set_joint_position_target(delayed_target_pos)

    def _cpg_to_joints(
        self,
        theta: torch.Tensor,
        thigh_amp: torch.Tensor,
        hip_signed: torch.Tensor,
        calf_amp: torch.Tensor,
        thigh_offset: torch.Tensor,
        gait_id: int,
    ) -> torch.Tensor:
        # ctrl is in JOINT ordering (type-grouped: all hips, all thighs, all calves)
        ctrl = torch.zeros(theta.shape[0], 12, device=theta.device, dtype=theta.dtype)
        cmd_vx = self.velocity_command[:, 0]
        cmd_vy = self.velocity_command[:, 1]
        cmd_wz = self.velocity_command[:, 2]
        v = torch.abs(cmd_vx) + torch.abs(cmd_vy) + 0.15 * torch.abs(cmd_wz)

        # Forward velocity scaling of policy thigh stride (1.0 at nominal vx=0.20 m/s, 0.0 for pure pivot/crab)
        nom_vx = getattr(self.cfg, "cpg_nom_vx", 0.20)
        k_yaw_thigh = getattr(self.cfg, "cpg_k_yaw_thigh", 0.11)
        k_yaw_hip = getattr(self.cfg, "cpg_k_yaw_hip", 0.08)
        k_crab_hip = getattr(self.cfg, "cpg_k_crab_hip", 1.50)
        vx_scale = torch.clamp(cmd_vx / max(nom_vx, 1e-4), 0.0, 1.4)

        if gait_id == 1:
            # Match deployment: nominal duty=0.60 at |vx|=0.20, then decrease
            # by 0.10 per m/s; deployment clamps the result to [0.52, 0.75].
            dynamic_duty_factor = torch.clamp(
                0.60 - 0.10 * (v - 0.20), 0.52, 0.75
            )
            # NOTE: back_calf_amp_mult REMOVED — PMTG calf_amp[:,i] carries per-leg
            # amplitude directly; the 2.0625× rear multiplier is no longer needed.
        else:
            dynamic_duty_factor = torch.clamp(0.80 - 0.10 * v, 0.75, 0.80)

        pitch = torch.asin(
            -torch.clamp(
                to_tensor(self.robot.data.projected_gravity_b)[:, 0], min=-1.0, max=1.0
            )
        )
        # In Isaac Sim body coords, gy ≈ -sin(roll). Negating yields true physical roll.
        roll = -torch.asin(
            torch.clamp(
                to_tensor(self.robot.data.projected_gravity_b)[:, 1], min=-1.0, max=1.0
            )
        )

        for i, leg in enumerate(LEG_ORDER):
            # READ indices: into CPG state tensor (leg-first internal ordering)
            cpg_hip, cpg_thigh, cpg_calf = IDX[leg]
            # WRITE indices: into joint target tensor (dynamic Isaac Lab ordering)
            j_hip, j_thigh, j_calf = self.dynamic_joint_idx[leg]

            hs = HIP_SIGN[leg]
            ts = THIGH_SIGN[leg]
            cs = CALF_SIGN[leg]

            curr_thigh_amp = thigh_amp[:, i]  # PMTG: absolute amplitude (N,) ∈ [0.06, 0.35]
            curr_hip_amp   = hip_signed[:, i] # PMTG: signed amplitude   (N,) ∈ [-0.20, 0.20]

            # PMTG: calf amplitude from policy; leg order [lf=0, lb=1, rf=2, rb=3]
            c_amp = calf_amp[:, i]            # (N,) ∈ [0.40, 1.55] for all legs
            calf_offset = c_amp * torch.sin(math.pi * (dynamic_duty_factor - 0.5))

            # Match deployment's per-side roll correction convention; default gain
            # is zero, so roll is handled by policy feedback unless configured otherwise.
            if leg in ("lf", "lb"):
                hip_base = self.cfg.pmtg_roll_comp_gain * roll
            else:
                hip_base = -self.cfg.pmtg_roll_comp_gain * roll

            # Kinematic CPG Hip Prior (Oncilla AA turning + lateral crabbing):
            # Oscillates in phase with theta[:, cpg_thigh] (sweeps -1 -> +1 during swing,
            # +1 -> -1 during stance; see visualize_gaits.py phi[h, t] = 0.0).
            # ctrl[j_hip] > 0 is outward (abduction) for all 4 legs in both sim and hardware:
            #   - Crabbing (cmd_vy > 0 Left): left legs (lf, lb) step outward (+1), right legs (rf, rb) inward (-1).
            #   - AA Turning (cmd_wz > 0 CCW/Left): front legs step left (lf=+1, rf=-1), rear legs step right (lb=-1, rb=+1).
            aa_sign = 1.0 if leg in ("lf", "rb") else -1.0
            crab_sign = 1.0 if leg in ("lf", "lb") else -1.0
            kin_hip_amp = aa_sign * k_yaw_hip * cmd_wz + crab_sign * k_crab_hip * cmd_vy

            ctrl[:, j_hip] = torch.clamp(
                (hs * curr_hip_amp + kin_hip_amp) * theta[:, cpg_thigh] + hip_base,
                -self.cfg.pmtg_hip_command_limit,
                self.cfg.pmtg_hip_command_limit,
            )

            # Thigh: pure oscillation delta from default_joint_pos (= init_state).
            # Kinematic CPG Differential Steering Prior (ASL + Tank pivot):
            # When cmd_wz > 0 (CCW/Left turn), right legs (+1) increase forward stride
            # and left legs (-1) decrease/reverse stride. At cmd_vx=0, vx_scale=0 -> tank pivot in place.
            side_sign = -1.0 if leg in ("lf", "lb") else 1.0
            eff_thigh_amp = torch.clamp(
                curr_thigh_amp * vx_scale + side_sign * k_yaw_thigh * cmd_wz,
                -0.45,
                0.45,
            )
            curr_thigh_offset = thigh_offset[:, i]
            ctrl[:, j_thigh] = ts * (eff_thigh_amp * theta[:, cpg_thigh] + curr_thigh_offset)

            # Match deployment's stance/swing waveform clips, then apply the
            # per-leg physical-safe bounds in simulator joint coordinates.
            calf_wave = c_amp * theta[:, cpg_calf] - calf_offset
            self.cpg_swing_mask[:, i] = calf_wave > 0.0
            stance_amp = torch.minimum(
                c_amp, torch.full_like(c_amp, self.cfg.pmtg_calf_stance_amp_max)
            )
            stance_limit = torch.minimum(
                stance_amp * torch.sin(math.pi * (dynamic_duty_factor - 0.5)),
                torch.full_like(c_amp, self.cfg.pmtg_calf_stance_ctrl_limit),
            )
            swing_limit_value = (
                self.cfg.pmtg_calf_swing_ctrl_limit_front
                if leg in ("lf", "rf")
                else self.cfg.pmtg_calf_swing_ctrl_limit_rear
            )
            swing_limit = torch.full_like(stance_limit, swing_limit_value)
            # Deployment clips in hardware-semantic coordinates before its
            # per-leg PWM map. Mirror the asymmetric interval when CALF_SIGN=-1
            # so the simulator clips the same physical swing/stance directions.
            calf_ctrl = cs * calf_wave
            if cs > 0:
                calf_ctrl = torch.clamp(
                    calf_ctrl, min=-stance_limit, max=swing_limit
                )
            else:
                calf_ctrl = torch.clamp(
                    calf_ctrl, min=-swing_limit, max=stance_limit
                )
            calf_safe_min, calf_safe_max = CALF_CTRL_SAFE_LIMITS[leg]
            ctrl[:, j_calf] = torch.clamp(
                calf_ctrl, min=calf_safe_min, max=calf_safe_max
            )

        return ctrl

    def _get_observations(self) -> dict:
        thighs = [1, 4, 7, 10]
        y_state = self.cpg_trot.y[:, thighs]
        x_state = self.cpg_trot.x[:, thighs]
        cpg_phase_sin = torch.sin(torch.atan2(y_state, x_state))
        cpg_phase_cos = torch.cos(torch.atan2(y_state, x_state))

        # ── Observation noise injection (CASE 2025 Table II) ──────────────
        # Match deployment's forward-velocity proxy exactly: x = commanded vx,
        # y=z=0. Privileged critic observations below still receive true velocity.
        # Other actor channels receive training-only noise (zero in play.py).
        # Sigma values: ang_vel=0.01, gravity=0.05, joint_pos=0.05, joint_vel=0.1
        root_lin_vel_b = to_tensor(self.robot.data.root_lin_vel_b)
        lin_vel = torch.zeros_like(root_lin_vel_b)
        lin_vel[:, 0] = self.velocity_command[:, 0]
        lin_vel[:, 1] = self.velocity_command[:, 1]
        if self.num_envs >= 100:
            ang_vel = to_tensor(
                self.robot.data.root_ang_vel_b
            ) + 0.01 * torch.randn_like(to_tensor(self.robot.data.root_ang_vel_b))
            gravity = to_tensor(
                self.robot.data.projected_gravity_b
            ) + self.gravity_bias + 0.03 * torch.randn_like(to_tensor(self.robot.data.projected_gravity_b))
            # Use software LPF predictions instead of true simulated physics state
            joint_pos = self.obs_joint_pos + 0.05 * torch.randn(self.num_envs, 12, device=self.device)
            joint_vel = self.obs_joint_vel + 0.10 * torch.randn(self.num_envs, 12, device=self.device)
        else:
            ang_vel = to_tensor(self.robot.data.root_ang_vel_b)
            gravity = to_tensor(self.robot.data.projected_gravity_b)
            # Use software LPF predictions instead of true simulated physics state
            joint_pos = self.obs_joint_pos.clone()
            joint_vel = self.obs_joint_vel.clone()

        obs = torch.cat(
            (
                self.velocity_command,  # 3
                lin_vel,  # 3
                ang_vel,  # 3
                gravity,  # 3
                joint_pos,  # 12
                joint_vel,  # 12
                self.previous_actions,  # 16 (PMTG: thigh_amp + hip_signed + calf_amp + thigh_offset)
                cpg_phase_sin,  # 4
                cpg_phase_cos,  # 4
            ),
            dim=-1,
        )

        # ── Privileged critic observations (sim-only, 20-dim) ──────────────────
        # These are concatenated with actor obs by RSL-RL to form the critic's 73-dim input.
        # At deployment, only obs["policy"] is queried by the actor — this block is unused.
        true_lin_vel = to_tensor(self.robot.data.root_lin_vel_b)  # 3 — no noise
        true_height = to_tensor(self.robot.data.root_pos_w)[:, 2:3]  # 1 — true Z

        # Applied joint torque: use Isaac Lab's applied_torque if available.
        # Falls back to KP × (target − pos) if the field doesn’t exist on this
        # version of Isaac Lab. The fallback is a reasonable demand-torque proxy.
        try:
            applied_torque = to_tensor(self.robot.data.applied_torque)  # 12
        except AttributeError:
            _KP = 20.0
            applied_torque = _KP * (
                to_tensor(self.robot.data.default_joint_pos)
                - to_tensor(self.robot.data.joint_pos)
            )

        # Privileged vertical-motion feature for each calf body. This is not a
        # contact measurement; the slip reward separately estimates contact from
        # foot-tip height and vertical speed.
        foot_vertical_speed_proxy = (
            to_tensor(self.robot.data.body_lin_vel_w)[:, self.calf_body_indices, 2]
            .abs()
            .clamp(0.0, 1.0)
        )  # shape [N, 4]

        privileged_obs = torch.cat(
            (
                true_lin_vel,  # 3
                true_height,  # 1
                applied_torque,  # 12
                foot_vertical_speed_proxy,  # 4
            ),
            dim=-1,
        )  # [N, 20]

        observations = {"policy": obs, "privileged": privileged_obs}
        return observations

    def _get_rewards(self) -> torch.Tensor:
        # Calf joint indices in Isaac Lab (type-grouped): 8, 9, 10, 11
        CALF_IDX = [8, 9, 10, 11]
        KP = self.cfg.robot_cfg.actuators["leg_acts"].stiffness
        if KP is None:
            KP = 9.0  # Fallback for ActuatorNet which predicts torque directly
        joint_pos = to_tensor(self.robot.data.joint_pos)
        # PD demand (unsaturated): stiffness * (target - current_pos)
        # self.robot.data.joint_pos_target is the commanded position
        joint_pos_target = to_tensor(self.robot.data.joint_pos_target)
        calf_pd_demand = KP * (joint_pos_target[:, CALF_IDX] - joint_pos[:, CALF_IDX])

        # ── Foot clearance reward (no contact sensor required) ────────────────
        # Exact foot position computation using 3D rotation
        calf_pos_w = to_tensor(self.robot.data.body_pos_w)[
            :, self.calf_body_indices, :
        ]  # (N,4,3)
        calf_quat_w = to_tensor(self.robot.data.body_quat_w)[
            :, self.calf_body_indices, :
        ]  # (N,4,4)

        # Local foot tip position relative to calf link origin
        local_foot_exp = self.local_foot.unsqueeze(0).expand(self.num_envs, -1, -1)

        # Rotate local foot pos to world frame
        world_foot_offset_flat = math_utils.quat_apply(
            calf_quat_w.reshape(-1, 4), local_foot_exp.reshape(-1, 3)
        )
        world_foot_offset = world_foot_offset_flat.reshape(-1, 4, 3)

        # Add to calf origin to get exact foot tip world position
        foot_pos_w = calf_pos_w + world_foot_offset
        # Ground-referenced clearance: ground plane is at world Z = 0.00m.
        # In settled static pose, the distal tip vertex is at Z ~ 0.0038m as the rounded rubber
        # sphere rests on the ground plane at Z=0. Subtracting this resting baseline produces
        # true 0.00m on the floor and exact physical lift above ground during swing.
        foot_clearance = torch.clamp(foot_pos_w[:, :, 2] - 0.0038, min=0.0)

        # Exact foot-tip world velocity: calf-link linear velocity plus angular
        # velocity crossed with the rotated calf-to-foot offset. Using the calf
        # origin alone underestimates/overestimates slip as the linkage rotates.
        calf_vel_w = to_tensor(self.robot.data.body_lin_vel_w)[
            :, self.calf_body_indices, :
        ]  # (N,4,3)
        calf_ang_vel_w = to_tensor(self.robot.data.body_ang_vel_w)[
            :, self.calf_body_indices, :
        ]  # (N,4,3)
        foot_vel_w = calf_vel_w + torch.linalg.cross(
            calf_ang_vel_w, world_foot_offset, dim=-1
        )
        foot_xy_speed = torch.norm(foot_vel_w[:, :, :2], dim=-1)  # (N,4)
        foot_z_speed = foot_vel_w[:, :, 2].abs()  # (N,4)

        # Knee height = Z of thigh body (the joint connecting thigh→calf IS the knee)
        thigh_pos_w = to_tensor(self.robot.data.body_pos_w)[
            :, self.thigh_body_indices, :
        ]  # (N,4,3)
        knee_height = thigh_pos_w[:, :, 2]  # (N,4) physical knee Z heights

        # ── Play.py diagnostic: print per-leg foot clearance ─────────────────
        if self.num_envs < 100 and self.common_step_counter % 11 == 0:
            body_names = [self.robot.data.body_names[i] for i in self.calf_body_indices]
            h = foot_clearance[0]  # env 0
            s = foot_xy_speed[0]
            print(f"[FOOT] step={self.common_step_counter:5d} | ", end="")
            for idx, name in enumerate(body_names):
                print(
                    f"{name.replace('_Link','').replace('_calf','')}_clr={h[idx].item()*100:.1f}cm(spd={s[idx].item():.2f}) ",
                    end="",
                )
            print()

            # [VEL] line: commanded vs actual velocity + yaw + height
            cmd = self.velocity_command[0]
            lin_vel = to_tensor(self.robot.data.root_lin_vel_b)[0]
            ang_vel = to_tensor(self.robot.data.root_ang_vel_b)[0]
            root_pos = to_tensor(self.robot.data.root_pos_w)[0]
            base_x = root_pos[0].item()
            base_y = root_pos[1].item()
            base_h = root_pos[2].item()
            grav = to_tensor(self.robot.data.projected_gravity_b)[0]
            roll_est = float(grav[1].item())  # gx ≈ sin(pitch), gy ≈ -sin(roll)
            pitch_est = float(-grav[0].item())
            print(
                f"[VEL]  step={self.common_step_counter:5d} | "
                f"cmd=({cmd[0].item():+.2f},{cmd[1].item():+.2f},{cmd[2].item():+.2f}) | "
                f"act_vx={lin_vel[0].item():+.3f} act_vy={lin_vel[1].item():+.3f} | "
                f"pos_xy=({base_x:+.2f}m,{base_y:+.2f}m) | "
                f"yaw_rate={ang_vel[2].item():+.3f} rad/s | "
                f"height={base_h:.3f}m | "
                f"roll={roll_est:+.3f} pitch={pitch_est:+.3f}"
            )

        # ── Foot clearance & swing tracking ───────────────────────────────────
        # A foot is airborne when its clearance above ground plane exceeds 1.0 cm.
        is_airborne = (foot_clearance > 0.010).float()  # (N,4)
        self.swing_steps = (self.swing_steps + 1.0) * is_airborne

        rews = compute_rewards(
            self.cfg.rew_scale_alive,
            self.cfg.rew_scale_terminated,
            self.cfg.rew_scale_lin_vel_x,
            self.cfg.rew_scale_lin_vel_y,
            self.cfg.rew_scale_ang_vel_z,
            self.cfg.rew_scale_action_rate,
            self.cfg.rew_scale_torque,
            self.cfg.rew_scale_base_height,
            self.cfg.rew_scale_base_orientation,
            self.cfg.rew_scale_joint_deviation,
            self.cfg.rew_scale_joint_pos_err,
            self.cfg.rew_scale_foot_clearance,
            self.cfg.rew_scale_foot_drag,
            self.cfg.rew_scale_foot_height,
            self.cfg.rew_scale_knee_collision,
            self.cfg.rew_scale_yaw_drift,
            self.cfg.rew_scale_swing_overtime,
            self.cfg.rew_scale_action_diag_asym,
            self.cfg.rew_scale_hip_indiv,
            self.cfg.rew_scale_hip_lateral_asym,
            self.cfg.rew_scale_thigh_lateral_asym,
            self.cfg.rew_scale_action_l2,
            self.cfg.rew_scale_calf_excursion,
            self.cfg.foot_clearance_target,
            self.cfg.knee_clearance_target,
            self.cpg_swing_mask,
            self.velocity_command,
            to_tensor(self.robot.data.root_lin_vel_b),
            to_tensor(self.robot.data.root_ang_vel_b),
            to_tensor(self.robot.data.applied_torque),
            to_tensor(self.robot.data.root_pos_w),
            to_tensor(self.robot.data.projected_gravity_b),
            joint_pos,
            joint_pos_target,
            to_tensor(self.robot.data.default_joint_pos),
            self.actions,
            self.previous_actions,
            self.reset_terminated,
            foot_clearance,
            foot_xy_speed,
            foot_z_speed,
            joint_pos_target[:, self.calf_joint_indices]
            - to_tensor(self.robot.data.default_joint_pos)[:, self.calf_joint_indices],
            knee_height,
            self.swing_steps,
            self.cfg.asym_relax_scale,
        )

        total_reward = rews.total

        # ── Per-reward-term TensorBoard logging (M3) ─────────────────────────
        # RSL-RL automatically logs anything placed in self.extras["log"] to
        # TensorBoard as a scalar (mean across envs). Tag prefix "rew/" groups
        # them under a single collapsible section in the TensorBoard sidebar.
        self.extras["log"] = {
            "rew/alive":           rews.alive.mean().item(),
            "rew/termination":     rews.termination.mean().item(),
            "rew/lin_vel_x":       rews.lin_vel_x.mean().item(),
            "rew/lin_vel_y":       rews.lin_vel_y.mean().item(),
            "rew/ang_vel_z":       rews.ang_vel_z.mean().item(),
            "rew/yaw_drift":       rews.yaw_drift.mean().item(),
            "rew/action_rate":     rews.action_rate.mean().item(),
            "rew/action_l2_thigh": rews.action_l2.mean().item(),
            "rew/torque":          rews.torque.mean().item(),
            "rew/base_height":     rews.base_height.mean().item(),
            "rew/base_orientation":rews.base_orientation.mean().item(),
            "rew/joint_deviation": rews.joint_deviation.mean().item(),
            "rew/joint_pos_err":   rews.joint_pos_err.mean().item(),
            "rew/foot_clearance":  rews.foot_clearance.mean().item(),
            "rew/foot_drag":       rews.foot_drag.mean().item(),
            "rew/calf_excursion":  rews.calf_excursion.mean().item(),
            "rew/foot_height":     rews.foot_height.mean().item(),
            "rew/knee_collision":  rews.knee_collision.mean().item(),
            "rew/swing_overtime":  rews.swing_overtime.mean().item(),
            "rew/action_diag_asym":   rews.action_diag_asym.mean().item(),
            "rew/hip_indiv":          rews.hip_indiv.mean().item(),
            "rew/hip_lateral_asym":   rews.hip_lateral_asym.mean().item(),
            "rew/thigh_lateral_asym": rews.thigh_lateral_asym.mean().item(),
            # GPO Gompertz schedule (M5) — tracks policy action authority over training
            "gpo/beta_t":          self._beta_t,
        }

        # Compute diagnostic metrics for moving airborne feet
        max_clr = foot_clearance.max().item()
        airborne_moving_mask = (foot_clearance > 0.010) & (foot_xy_speed > 0.10)
        if airborne_moving_mask.any():
            mean_clearance = foot_clearance[airborne_moving_mask].mean().item()
            frac_above_target = (foot_clearance[airborne_moving_mask] > self.cfg.foot_clearance_target).float().mean().item()
        else:
            mean_clearance = 0.0
            frac_above_target = 0.0
            
        self.extras["log"]["metrics/max_foot_height"] = max_clr
        self.extras["log"]["metrics/moving_foot_clearance"] = mean_clearance
        self.extras["log"]["metrics/frac_feet_above_target"] = frac_above_target
        swing_moving_mask = self.cpg_swing_mask & (foot_xy_speed > 0.10)
        if swing_moving_mask.any():
            swing_clearance = foot_clearance[swing_moving_mask]
            self.extras["log"]["metrics/swing_clearance_mean"] = swing_clearance.mean().item()
            self.extras["log"]["metrics/frac_swing_feet_above_target"] = (
                swing_clearance > self.cfg.foot_clearance_target
            ).float().mean().item()
        else:
            self.extras["log"]["metrics/swing_clearance_mean"] = 0.0
            self.extras["log"]["metrics/frac_swing_feet_above_target"] = 0.0

        # Per-cause rates make early spin failures visible instead of burying them in
        # the aggregate termination reward.
        for cause, mask in self._last_termination_masks.items():
            self.extras["log"][f"metrics/termination_{cause}_fraction"] = mask.float().mean().item()
        straight = torch.abs(self.velocity_command[:, 2]) < 0.01
        straight_wz = to_tensor(self.robot.data.root_ang_vel_b)[:, 2][straight]
        if straight_wz.numel():
            self.extras["log"]["metrics/straight_yaw_rate_signed_mean"] = straight_wz.mean().item()
            self.extras["log"]["metrics/straight_yaw_rate_abs_mean"] = straight_wz.abs().mean().item()
            self.extras["log"]["metrics/straight_yaw_rate_abs_p90"] = torch.quantile(
                straight_wz.abs(), 0.90
            ).item()

        return total_reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        # ── Straight-line yaw and termination diagnostics ────────────────────
        ang_vel_b = to_tensor(self.robot.data.root_ang_vel_b)
        wz = ang_vel_b[:, 2]
        straight = torch.abs(self.velocity_command[:, 2]) < 0.01
        if self.common_step_counter % 500 == 0 and straight.any():
            wz_straight = wz[straight]
            print(
                f"[WZ_HIST] Step {self.common_step_counter} "
                f"| n={wz_straight.numel()} "
                f"| signed_mean={wz_straight.mean().item():+.3f} "
                f"| abs_p50={torch.quantile(wz_straight.abs(), 0.50).item():.3f} "
                f"abs_p90={torch.quantile(wz_straight.abs(), 0.90).item():.3f} "
                f"abs_p99={torch.quantile(wz_straight.abs(), 0.99).item():.3f} "
                f"| frac_abs>0.30={(wz_straight.abs() > 0.30).float().mean().item():.3f} "
                f"| frac_abs>{self.cfg.max_yaw_rate:.2f}="
                f"{(wz_straight.abs() > self.cfg.max_yaw_rate).float().mean().item():.3f}"
            )

        time_out = self.episode_length_buf >= self.max_episode_length - 1

        # Terminate if roll or pitch exceeds threshold (using projected gravity)
        max_grav = math.sin(self.cfg.max_roll_pitch)
        grav_tensor = to_tensor(self.robot.data.projected_gravity_b)
        over_tilted = torch.any(torch.abs(grav_tensor[:, :2]) > max_grav, dim=1)

        # Terminate if base collapses to ground (robot is sitting/fallen — base Z < 7 cm)
        base_height = to_tensor(self.robot.data.root_pos_w)[:, 2]
        collapsed = (
            base_height < 0.07
        )  # 7cm floor — lowered from 9cm. Normal stance is ~13cm; 9cm was too close
           # to the natural low point of the gait oscillation, causing false terminations.

        # Retrieve knee heights for termination check
        thigh_pos_w = to_tensor(self.robot.data.body_pos_w)[
            :, self.thigh_body_indices, :
        ]
        knee_height = thigh_pos_w[:, :, 2]

        # Terminate if knees touch the ground (less than 2cm)
        knee_collision = torch.any(knee_height < 0.02, dim=1)

        # Terminate if yaw rate exceeds the configured safety limit.
        # Ignore during initial landing grace period (first 12 steps, 0.60s) so free-fall spawn drop bounces
        # and first-stride ground engagement do not falsely trigger immediate termination.
        spinning = (torch.abs(ang_vel_b[:, 2]) > self.cfg.max_yaw_rate) & (self.episode_length_buf > 12)

        # Only log terminations due to physical failure, not timeouts
        terminated = collapsed | over_tilted | knee_collision | spinning

        # Store cause masks for TensorBoard and preserve pre-reset state for playback diagnostics.
        self._last_termination_masks = {
            "collapsed": collapsed,
            "over_tilted": over_tilted,
            "knee_collision": knee_collision,
            "spinning": spinning,
            "timeout": time_out,
        }
        self._last_termination_events = []
        ended = terminated | time_out
        if ended.any() and self.num_envs < 100:
            end_ids = ended.nonzero(as_tuple=True)[0]
            calf_pos = to_tensor(self.robot.data.body_pos_w)[end_ids][:, self.calf_body_indices]
            calf_quat = to_tensor(self.robot.data.body_quat_w)[end_ids][:, self.calf_body_indices]
            calf_lin = to_tensor(self.robot.data.body_lin_vel_w)[end_ids][:, self.calf_body_indices]
            calf_ang = to_tensor(self.robot.data.body_ang_vel_w)[end_ids][:, self.calf_body_indices]
            foot_offset_local = self.local_foot.unsqueeze(0).expand(len(end_ids), -1, -1)
            foot_offset_world = math_utils.quat_apply(
                calf_quat.reshape(-1, 4), foot_offset_local.reshape(-1, 3)
            ).reshape(len(end_ids), 4, 3)
            foot_pos = calf_pos + foot_offset_world
            foot_clearance = torch.clamp(foot_pos[:, :, 2] - 0.0038, min=0.0)
            foot_vel = calf_lin + torch.linalg.cross(calf_ang, foot_offset_world, dim=-1)
            foot_speed = torch.linalg.vector_norm(foot_vel[:, :, :2], dim=-1)
            foot_contact = (foot_clearance <= 0.006) & (foot_vel[:, :, 2].abs() < 0.08)
            root_q = to_tensor(self.robot.data.root_quat_w)[end_ids]
            _, _, event_yaw = math_utils.euler_xyz_from_quat(root_q)
            root_xy = to_tensor(self.robot.data.root_pos_w)[end_ids, :2]
            action = self.actions[end_ids].detach()
            for row, env_idx in enumerate(end_ids.tolist()):
                causes = [
                    name for name, mask in self._last_termination_masks.items()
                    if bool(mask[env_idx].item())
                ]
                self._last_termination_events.append({
                    "env_id": int(env_idx),
                    "causes": causes,
                    "yaw": float(event_yaw[row].item()),
                    "xy": root_xy[row].cpu().tolist(),
                    "yaw_rate": float(ang_vel_b[env_idx, 2].item()),
                    "command": self.velocity_command[env_idx].detach().cpu().tolist(),
                    "actions": {
                        "thigh_amp": action[row, 0:4].cpu().tolist(),
                        "hip": action[row, 4:8].cpu().tolist(),
                        "calf_amp": action[row, 8:12].cpu().tolist(),
                        "thigh_offset": action[row, 12:16].cpu().tolist(),
                    },
                    "foot_clearance_cm": (foot_clearance[row] * 100.0).cpu().tolist(),
                    "foot_speed_cm_s": (foot_speed[row] * 100.0).cpu().tolist(),
                    "foot_contact": foot_contact[row].cpu().tolist(),
                    "knee_height_cm": (knee_height[env_idx] * 100.0).detach().cpu().tolist(),
                })

        # Log the exact termination predicate; TensorBoard averages alone cannot
        # distinguish brief yaw/tilt spikes from a physical collapse.
        if terminated.any():
            env_idx = terminated.nonzero(as_tuple=True)[0][0]
            if self.common_step_counter % 10 == 0:
                ep_len = self.episode_length_buf[env_idx].item()
                start_h = self._episode_start_height[env_idx].item()
                print(
                    f"[TERM] Step {self.common_step_counter} "
                    f"| height={base_height[env_idx].item():.3f} "
                    f"| start_h={start_h:.3f} "
                    f"| ep_len={ep_len} "
                    f"| tilt_gx={grav_tensor[env_idx,0].item():.3f} "
                    f"| tilt_gy={grav_tensor[env_idx,1].item():.3f} "
                    f"| min_knee={torch.min(knee_height[env_idx]).item():.3f} "
                    f"| collapsed={collapsed[env_idx].item()} "
                    f"| over_tilted={over_tilted[env_idx].item()} "
                    f"| knee_collision={knee_collision[env_idx].item()} "
                    f"| spinning={spinning[env_idx].item()} "
                    f"| yaw_rate={ang_vel_b[env_idx,2].item():+.3f}"
                )

        return terminated, time_out

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        super()._reset_idx(env_ids)

        if self.num_envs >= 100:
            joint_pos = self.robot.data.default_joint_pos[env_ids] + torch.empty(
                (len(env_ids), 12), device=self.device
            ).uniform_(-0.06, 0.06)
            joint_vel = torch.empty((len(env_ids), 12), device=self.device).uniform_(-0.3, 0.3)

            default_root_state = self.robot.data.default_root_state[env_ids].clone()
            default_root_state[:, :3] += self.scene.env_origins[env_ids]
            default_root_state[:, 7:10] += torch.empty((len(env_ids), 3), device=self.device).uniform_(-0.05, 0.05)
        else:
            joint_pos = self.robot.data.default_joint_pos[env_ids]
            joint_vel = self.robot.data.default_joint_vel[env_ids]
            default_root_state = self.robot.data.default_root_state[env_ids].clone()
            default_root_state[:, :3] += self.scene.env_origins[env_ids]

        self.robot.write_root_pose_to_sim(default_root_state[:, :7], env_ids)
        self.robot.write_root_velocity_to_sim(default_root_state[:, 7:], env_ids)
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)

        self.cpg_trot.reset_idx(env_ids, 1)
        self.cpg_walk.reset_idx(env_ids, 3)

        self.actions[env_ids] = 0.0
        self.previous_actions[env_ids] = 0.0
        self.swing_steps[env_ids] = 0.0
        self.cpg_swing_mask[env_ids] = False

        # Sample continuous delay ratio based on configured plant_delay_mode (RSS 2027 H3 arms)
        delay_mode = getattr(self.cfg, "plant_delay_mode", "nominal_delay")
        if delay_mode == "matched_50ms":
            # Exact 50 ms (1 control step) transport dead time matching Step 0 hardware measurement
            self.env_delay_ratio[env_ids] = torch.ones((len(env_ids), 1), device=self.device)
        elif delay_mode == "broad_randomized":
            # Broad domain randomization: 20 ms to 80 ms (ratio in [0.40, 1.60])
            self.env_delay_ratio[env_ids] = torch.empty((len(env_ids), 1), device=self.device).uniform_(0.40, 1.60)
        else:
            # Nominal legacy baseline: 16.5 ms to 40.0 ms (ratio in [0.33, 0.80])
            self.env_delay_ratio[env_ids] = torch.empty((len(env_ids), 1), device=self.device).uniform_(0.33, 0.80)

        # Reset action history buffer with default pose
        default_joint_targets = to_tensor(self.robot.data.default_joint_pos)[env_ids]
        self.action_history[env_ids] = default_joint_targets.unsqueeze(1).expand(-1, self.action_history.shape[1], -1)
        self.action_history_idx[env_ids] = 0

        # Sample calf backlash per-env (uniform in [lo, hi] rad) and zero deadband state
        lo, hi = self.cfg.calf_backlash_range_rad
        self.calf_backlash[env_ids] = (
            torch.rand(len(env_ids), 4, device=self.device) * (hi - lo) + lo
        )
        self.calf_last_pos[env_ids] = 0.0
        self.calf_last_dir[env_ids] = 0.0

        # Reset software observer state and randomize actuator tau & gravity bias
        self.obs_joint_pos[env_ids] = 0.0
        self.obs_joint_vel[env_ids] = 0.0
        self.obs_u_prev1[env_ids] = 0.0
        self.obs_u_prev2[env_ids] = 0.0
        self.obs_y_prev1[env_ids] = 0.0
        self.obs_y_prev2[env_ids] = 0.0
        if self.num_envs >= 100:
            self.actuator_tau[env_ids] = torch.empty((len(env_ids), 1), device=self.device).uniform_(0.03, 0.065)
            self.gravity_bias[env_ids] = torch.empty((len(env_ids), 3), device=self.device).uniform_(-0.03, 0.03)
            # Persistent Y bias from hw characterisation (+0.07 rad ≈ 0.73 m/s² / 9.81)
            self.gravity_bias[env_ids, 1] += torch.empty((len(env_ids),), device=self.device).uniform_(-0.02, 0.04)
        else:
            self.actuator_tau[env_ids] = getattr(self.cfg, "observer_tau_nom", 0.04)
            self.gravity_bias[env_ids] = 0.0
        self.lpf_alpha[env_ids] = (self.cfg.sim.dt * self.cfg.decimation) / (
            self.actuator_tau[env_ids] + (self.cfg.sim.dt * self.cfg.decimation)
        )

        # Record base height at episode start (for Bug-1 verification).
        # All envs in env_ids have just been written with default_root_state,
        # which places the base at spawn height (pos z = 0.18 + env_origin_z).
        # We record the world-z component so any height randomisation is captured.
        reset_heights = self.robot.data.root_pos_w[env_ids, 2]
        self._episode_start_height[env_ids] = reset_heights.detach()

        # Command Randomization (Stage 1 Omnidirectional)
        if self.num_envs >= 100:
            self._sample_velocity_commands(env_ids)
            self.cmd_resample_counter[env_ids] = 0
        # else: keep self.velocity_command as set from cfg (default: [1.0, 0.0, 0.0])


# Named container for per-term reward outputs (used by _get_rewards for TensorBoard logging).
from collections import namedtuple
_RewardTerms = namedtuple(
    "_RewardTerms",
    [
        "total", "alive", "termination", "lin_vel_x", "lin_vel_y", "ang_vel_z",
        "yaw_drift", "action_rate", "torque",
        "base_height", "base_orientation", "joint_deviation", "joint_pos_err",
        "foot_clearance", "foot_drag", "foot_height",
        "calf_excursion",
        "knee_collision", "swing_overtime", "action_diag_asym", "hip_indiv", "action_l2",
        "hip_lateral_asym", "thigh_lateral_asym",
    ],
)


def compute_rewards(
    rew_scale_alive: float,
    rew_scale_terminated: float,
    rew_scale_lin_vel_x: float,
    rew_scale_lin_vel_y: float,
    rew_scale_ang_vel_z: float,
    rew_scale_action_rate: float,
    rew_scale_torque: float,
    rew_scale_base_height: float,
    rew_scale_base_orientation: float,
    rew_scale_joint_deviation: float,
    rew_scale_joint_pos_err: float,
    rew_scale_foot_clearance: float,
    rew_scale_foot_drag: float,
    rew_scale_foot_height: float,
    rew_scale_knee_collision: float,
    rew_scale_yaw_drift: float,
    rew_scale_swing_overtime: float,
    rew_scale_action_diag_asym: float,
    rew_scale_hip_indiv: float,
    rew_scale_hip_lateral_asym: float,
    rew_scale_thigh_lateral_asym: float,
    rew_scale_action_l2: float,
    rew_scale_calf_excursion: float,
    foot_clearance_target: float,
    knee_clearance_target: float,
    cpg_swing_mask: torch.Tensor,
    velocity_command: torch.Tensor,
    root_lin_vel_b: torch.Tensor,
    root_ang_vel_b: torch.Tensor,
    applied_torque: torch.Tensor,  # (num_envs, 12) — actual joint torques
    root_pos_w: torch.Tensor,  # (num_envs, 3)  — robot base position (world frame)
    projected_gravity_b: torch.Tensor,  # (num_envs, 3)  — gravity in body frame
    joint_pos: torch.Tensor,  # (num_envs, 12) — current joint positions
    target_joint_pos: torch.Tensor,  # (num_envs, 12) — target joint positions
    default_joint_pos: torch.Tensor,  # (num_envs, 12) — nominal joint positions
    actions: torch.Tensor,
    previous_actions: torch.Tensor,
    reset_terminated: torch.Tensor,
    foot_height: torch.Tensor,  # (num_envs, 4)  — z-position of foot tips
    foot_xy_speed: torch.Tensor,  # (num_envs, 4) — world XY speed of foot tips
    foot_z_speed: torch.Tensor,  # (num_envs, 4) — absolute world Z speed of foot tips
    calf_target_delta: torch.Tensor,  # (num_envs, 4) — calf targets relative to neutral
    knee_height: torch.Tensor,  # (num_envs, 4)  — Z height of knee joints
    swing_steps: torch.Tensor,  # (num_envs, 4)  — consecutive steps each foot has been airborne
    asym_relax_scale: float = 1.0,  # residual weight of diag/pair symmetry terms when turning/crabbing
) -> "_RewardTerms":
    rew_alive = rew_scale_alive * (1.0 - reset_terminated.float())
    rew_termination = rew_scale_terminated * reset_terminated.float()

    # Base height reward — exp-kernel, sigma=0.004.
    # sigma was 0.0015 (dead zone: 47% reward at 0.095m) → now 0.004.
    # At 0.095m: exp(-0.003025/0.004) = 0.47 → 47% of max  (clear gradient to stand)
    # At 0.14m:  exp(-0.0001/0.004)   = 0.975 → 97.5% of max (near-full at target)
    # Asymmetric penalty removed: a always-negative term just shifts the baseline,
    # which in RSL-RL is equivalent to a harsher termination penalty, not a height signal.
    base_height_error = torch.square(root_pos_w[:, 2] - 0.15)
    rew_base_height_raw = rew_scale_base_height * torch.exp(-base_height_error / 0.004)
    vel_gate = torch.tanh(torch.norm(root_lin_vel_b[:, :2], dim=1) / 0.1)
    rew_base_height = rew_base_height_raw * vel_gate

    # Base orientation penalty — penalize XY tilt (nose-down pitching, lateral roll)
    # Acts as a continuous gradient unlike the binary roll/pitch termination threshold.
    # projected_gravity_b XY components are ~0 when level, grow as robot tilts.
    rew_base_orientation = rew_scale_base_orientation * torch.sum(
        torch.square(projected_gravity_b[:, :2]), dim=1
    )

    # Joint deviation penalty — penalize large excursions from nominal configuration
    # Keeps idle joints near their resting pose, reducing wasted energy.
    joint_pos_rel = joint_pos - default_joint_pos
    rew_joint_deviation = rew_scale_joint_deviation * torch.sum(
        torch.square(joint_pos_rel), dim=1
    )

    # Joint tracking error penalty (Rule 9) — penalize commanded vs actual position error
    # This explicitly teaches the policy about actuator lag and bandwidth constraints.
    rew_joint_pos_err = rew_scale_joint_pos_err * torch.sum(
        torch.square(target_joint_pos - joint_pos), dim=1
    )

    # 1) Forward velocity tracking (x) — exponential kernel, σ²=0.05
    lin_vel_error_x = torch.square(velocity_command[:, 0] - root_lin_vel_b[:, 0])
    rew_lin_vel_x = rew_scale_lin_vel_x * torch.exp(-lin_vel_error_x / 0.05)

    # 2) Lateral drift penalty (y) — penalize sideways velocity along body y axis
    lin_vel_drift_y = torch.abs(velocity_command[:, 1] - root_lin_vel_b[:, 1])
    rew_lin_vel_y = rew_scale_lin_vel_y * lin_vel_drift_y

    # Angular velocity tracking (yaw) — exponential kernel
    # Tightened to σ²=0.01 for straightline walking so turning >0.15 rad/s gives ~0 positive reward.
    ang_vel_error = torch.square(velocity_command[:, 2] - root_ang_vel_b[:, 2])
    is_straight = torch.abs(velocity_command[:, 2]) < 0.01
    ang_vel_sigma_sq = torch.where(is_straight, 0.01, 0.04)
    rew_ang_vel_z = rew_scale_ang_vel_z * torch.exp(-ang_vel_error / ang_vel_sigma_sq)

    # Yaw drift penalty (only applied when commanded to go perfectly straight)
    # Uses L1 penalty on absolute yaw rate |wz|. Unlike quadratic wz² (which has zero
    # gradient near 0 and negligible penalty at mild drift rates <0.3 rad/s), linear L1
    # exerts immediate, constant corrective pressure from the very onset of turning.
    rew_yaw_drift = (
        rew_scale_yaw_drift
        * torch.abs(root_ang_vel_b[:, 2])
        * is_straight
    )

    # Action rate penalty (smoothness)
    # Excludes hips (handled by separate penalty or ignored) but MUST include thigh_amp, calf_amp, and thigh_offset.
    non_hip_actions = torch.cat([actions[:, 0:4], actions[:, 8:12], actions[:, 12:16]], dim=1)
    non_hip_previous_actions = torch.cat([previous_actions[:, 0:4], previous_actions[:, 8:12], previous_actions[:, 12:16]], dim=1)
    rew_action_rate = rew_scale_action_rate * torch.sum(
        torch.square(non_hip_actions - non_hip_previous_actions), dim=1
    )

    # General torque penalty — L2 on all applied joint torques
    rew_torque = rew_scale_torque * torch.sum(torch.square(applied_torque), dim=1)

    # Calf-specific torque penalty — L2 on UNSATURATED PD demand: kp*(target-pos)
    # rew_calf_torque deleted

    # ── Foot clearance & contact-gated slip ───────────────────────────────────
    # Ground-referenced clearance: foot_height is true clearance above ground plane (Z = 0).
    # Approximate near-ground contact when foot is close to floor (< 6 mm) with low vertical speed (< 0.08 m/s).
    swing_gate = torch.tanh(foot_xy_speed / 0.10)
    contact_height_gate = torch.sigmoid((0.006 - foot_height) / 0.002)
    contact_vertical_gate = torch.sigmoid((0.08 - foot_z_speed) / 0.02)
    estimated_contact = contact_height_gate * contact_vertical_gate

    # Phase-aware swing clearance reward. Use the actual CPG swing mask so stance
    # corrections cannot earn lift reward, and start the normalized ramp at the floor
    # rather than imposing the old 6mm dead zone. This gives weak-clearance swings a
    # useful gradient while preserving the 2.5cm target and conservative reward scale.
    clearance_fraction = torch.clamp(
        foot_height / max(foot_clearance_target, 1e-6), 0.0, 1.5
    )
    swing_weight = cpg_swing_mask.to(dtype=foot_height.dtype)
    forward_vel_gate = torch.clamp(root_lin_vel_b[:, 0] / (velocity_command[:, 0] + 1e-5), 0.0, 1.0).unsqueeze(1)
    rew_foot_height = rew_scale_foot_height * torch.sum(
        swing_weight * clearance_fraction, dim=1  # Removed forward_vel_gate: was blocking reward when actual speed < command speed
    )

    # Penalize horizontal foot-tip speed only while the foot is likely planted on the ground.
    # log1p keeps a nonzero gradient even for substantial slip speeds.
    rew_foot_drag = rew_scale_foot_drag * torch.sum(
        estimated_contact * torch.log1p(foot_xy_speed / 0.10), dim=1
    )

    # Small regularizer on the commanded calf excursion from each leg's neutral.
    # This discourages excessive bending while allowing larger movements when the
    # clearance, support, and anti-slip objectives make them worthwhile.
    rew_calf_excursion = rew_scale_calf_excursion * torch.sum(
        torch.square(calf_target_delta), dim=1
    )

    # Foot clearance reward: bonus for any airborne foot exceeding the clearance target.
    # Uses CPG swing mask to only reward actual swing feet, not spurious air time.
    # This provides a sparse "did we clear the ground" signal complementing the
    # continuous foot_height ramp above.
    above_target = (foot_height > foot_clearance_target).float()  # (N,4)
    rew_foot_clearance = rew_scale_foot_clearance * torch.sum(
        swing_weight * above_target, dim=1
    )

    # ── Knee Collision Penalty ────────────────────────────────────────────────
    # Massive penalty if the knee drops below target (e.g. 5cm), preventing "resting on knees"
    knee_scraping_amount = torch.clamp(knee_clearance_target - knee_height, min=0.0)
    rew_knee_collision = rew_scale_knee_collision * (torch.sum(knee_scraping_amount, dim=1) > 0.0).float()

    # ── Swing overtime penalty ────────────────────────────────────────────────
    # Penalizes any foot that stays in the air longer than MAX_SWING_STEPS consecutive steps.
    # At 20 Hz, 1.00 s period, and vx=0.20–0.40, nominal trot swing is
    # ~8.0–8.4 steps; the 17-step threshold leaves about 100% headroom.
    # This directly targets the 3-legged balance local optimum where RB was permanently elevated.
    # At 20 overtime steps and foot_height=0.08m, the raw contribution is
    # -0.15 * 20 * 0.08 = -0.24 before the reward-tier normalization.
    MAX_SWING_STEPS = 17.0
    overtime_steps = torch.clamp(swing_steps - MAX_SWING_STEPS, min=0.0)  # (N,4)
    rew_swing_overtime = rew_scale_swing_overtime * torch.sum(
        overtime_steps * torch.clamp(foot_height, min=0.0), dim=1
    )

    # ── Diagonal Action Asymmetry Penalty ─────────────────────────────────────
    # In a symmetric trot, diagonal legs (LF+RB and LB+RF) should move together.
    # We penalise differences in actions within these diagonal pairs for both thigh and hip.
    # actions[:, 0:4] = thigh [lf, lb, rf, rb]
    # actions[:, 4:8] = hip   [lf, lb, rf, rb]
    # actions[:, 0:4]  = thigh logits [lf, lb, rf, rb]
    # actions[:, 4:8]  = hip   logits [lf, lb, rf, rb]
    # actions[:, 8:12] = calf  logits [lf, lb, rf, rb]
    # actions[:, 12:16]= offset logits [lf, lb, rf, rb]
    thigh_diag_diff = torch.abs(actions[:, 0] - actions[:, 3]) + torch.abs(actions[:, 1] - actions[:, 2])
    hip_diag_diff   = torch.abs(actions[:, 4] - actions[:, 7]) + torch.abs(actions[:, 5] - actions[:, 6])
    calf_diag_diff  = torch.abs(actions[:, 8] - actions[:, 11]) + torch.abs(actions[:, 9] - actions[:, 10])
    offset_diag_diff = torch.abs(actions[:, 12] - actions[:, 15]) + torch.abs(actions[:, 13] - actions[:, 14])

    # Inter-pair diagonal balance: Pair 1 (LF+RB) vs Pair 2 (LB+RF)
    # Enforces that both diagonal trot pairs execute matching stride amplitudes and offsets.
    # Prevents the "limping trot" where one pair lifts/strides (e.g. 6cm) while the other drags (<1cm).
    thigh_pair_diff = torch.abs((actions[:, 0] + actions[:, 3]) - (actions[:, 1] + actions[:, 2]))
    offset_pair_diff = torch.abs((actions[:, 12] + actions[:, 15]) - (actions[:, 13] + actions[:, 14]))
    # BUGFIX: calf_pair_diff was missing. Policy exploited this by using calf_amp≈-1.4 for Pair1 (LF+RB)
    # and calf_amp≈-0.4 for Pair2 (LB+RF). Each pair was internally symmetric so calf_diag_diff≈0,
    # but Pair2 never lifted above 1.1cm. At iter 1200 this gave measured clearance: LF=6.17cm, LB=1.43cm, RF=1.11cm, RB=6.16cm.
    calf_pair_diff = torch.abs((actions[:, 8] + actions[:, 11]) - (actions[:, 9] + actions[:, 10]))
    # hip_pair_diff prevents one diagonal pair from using aggressive lateral correction while the other stays neutral
    hip_pair_diff = torch.abs((actions[:, 4] + actions[:, 7]) - (actions[:, 5] + actions[:, 6]))

    # With the Kinematic CPG differential steering & crabbing prior handling nominal
    # turning/crabbing inside _cpg_to_joints(), the policy's residual actions should stay
    # diagonally and laterally balanced across all commands (1.0 full symmetry regularization).
    rew_action_diag_asym = rew_scale_action_diag_asym * (
        thigh_diag_diff + hip_diag_diff + calf_diag_diff + offset_diag_diff
        + thigh_pair_diff + offset_pair_diff + calf_pair_diff + hip_pair_diff
    )

    # ── Per-leg individual hip L2 (v57 circles fix) ─────────────────────────
    # Complements rew_hip_asym: fires on each hip dim independently so a single
    # leg locked at ±1.0 is penalised even if left-right mean difference is small.
    rew_hip_indiv = rew_scale_hip_indiv * torch.sum(actions[:, 4:8] ** 2, dim=1)

    # ── Hip Lateral Span Asymmetry Penalty ────────────────────────────────────
    # Penalises imbalance between the total hip excursion on the LEFT legs vs RIGHT legs.
    # actions[:, 4:8] = hip logits [lf, lb, rf, rb] (indices 4=LF, 5=LB, 6=RF, 7=RB).
    # left_total  = |LF_hip| + |LB_hip|   (policy dims 4 & 5)
    # right_total = |RF_hip| + |RB_hip|   (policy dims 6 & 7)
    # Hardware motivation: FR_hip (right-front) ran at max PWM span=139 while
    # BL_hip (left-back) was pinned at span=87 across v69, v70, v71. The 52-unit diagonal
    # mismatch directly drives sustained roll asymmetry observed in all three runs.
    left_hip_mag  = torch.abs(actions[:, 4]) + torch.abs(actions[:, 5])   # LF + LB
    right_hip_mag = torch.abs(actions[:, 6]) + torch.abs(actions[:, 7])   # RF + RB
    rew_hip_lateral_asym = rew_scale_hip_lateral_asym * torch.abs(left_hip_mag - right_hip_mag)

    # ── Lateral (Left vs Right) Thigh Stride and Offset Symmetry Penalty ──────
    # Prevents "pivot peg" circling where one side (or leg) takes larger strides than the other.
    # Front pair (LF vs RF): actions[:, 0] vs actions[:, 2], offsets actions[:, 12] vs actions[:, 14]
    # Rear pair  (LB vs RB): actions[:, 1] vs actions[:, 3], offsets actions[:, 13] vs actions[:, 15]
    thigh_lateral_diff = torch.abs(actions[:, 0] - actions[:, 2]) + torch.abs(actions[:, 1] - actions[:, 3])
    offset_lateral_diff = torch.abs(actions[:, 12] - actions[:, 14]) + torch.abs(actions[:, 13] - actions[:, 15])
    rew_thigh_lateral_asym = rew_scale_thigh_lateral_asym * (thigh_lateral_diff + offset_lateral_diff)

    # Penalize extreme action outputs (encourages the policy to stay near 0 unless needed)
    rew_action_l2 = rew_scale_action_l2 * torch.sum(
        actions[:, 0:4] ** 2 + actions[:, 12:16] ** 2, dim=1
    )

    tier3_sum = (
        rew_torque
        + rew_base_orientation
        + rew_joint_deviation
        + rew_joint_pos_err
        + rew_swing_overtime
        # NOTE: rew_action_rate, rew_action_diag_asym, and rew_foot_drag are NOT in tier3.
        # They are behavioral shaping signals that need an uncapped gradient.
        # When tier3_sum reaches -21, soft-clip gradient = 0.002 — the policy
        # is blind to worsening chattering. Apply both directly in total_reward.
    )
    # Rational soft-clip to bound catastrophic penalties to -1.0 asymptotically.
    # f(x) = x / (1 - x) for x <= 0.
    tier3_clamped = tier3_sum / (1.0 - tier3_sum)
    
    total_reward = (
        rew_alive
        + rew_termination
        + rew_lin_vel_x
        + rew_lin_vel_y
        + rew_ang_vel_z
        + rew_base_height
        + rew_foot_clearance
        + rew_foot_height
        + rew_foot_drag          # direct, uncapped — anti-slide
        + rew_calf_excursion     # small, direct calf-motion regularizer
        + rew_knee_collision
        + rew_yaw_drift
        + rew_hip_indiv
        + rew_hip_lateral_asym
        + rew_thigh_lateral_asym # direct, uncapped — lateral stride balance
        + rew_action_l2
        + rew_action_rate        # direct, uncapped — must be visible to policy
        + rew_action_diag_asym   # direct, uncapped — must be visible to policy
        + tier3_clamped
    )
    return _RewardTerms(
        total=total_reward,
        alive=rew_alive,
        termination=rew_termination,
        lin_vel_x=rew_lin_vel_x,
        lin_vel_y=rew_lin_vel_y,
        ang_vel_z=rew_ang_vel_z,
        yaw_drift=rew_yaw_drift,
        action_rate=rew_action_rate,
        torque=rew_torque,
        base_height=rew_base_height,
        base_orientation=rew_base_orientation,
        joint_deviation=rew_joint_deviation,
        joint_pos_err=rew_joint_pos_err,
        foot_clearance=rew_foot_clearance,
        foot_drag=rew_foot_drag,
        calf_excursion=rew_calf_excursion,
        foot_height=rew_foot_height,
        knee_collision=rew_knee_collision,
        swing_overtime=rew_swing_overtime,
        action_diag_asym=rew_action_diag_asym,
        hip_indiv=rew_hip_indiv,
        hip_lateral_asym=rew_hip_lateral_asym,
        thigh_lateral_asym=rew_thigh_lateral_asym,
        action_l2=rew_action_l2,
    )
