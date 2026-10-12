# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from rospug.robots.rospug import ROSPUG_CONFIG

from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import DirectRLEnvCfg, ViewerCfg
from isaaclab.managers import EventTermCfg as EventTerm, SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg
import isaaclab.sim as sim_utils
from isaaclab_physx.physics import PhysxCfg
from isaaclab.utils.configclass import configclass
import isaaclab.envs.mdp as mdp


# ═══════════════════════════════════════════════════════════════════════════════
# DR Stage Gate (Actuator-Net Integrated)
#   0 = no randomization (deterministic training — start here, confirm convergence)
#   1 = + ground friction & init state randomization (handle slipping)
#   2 = + link mass + push perturbations (handle external forces)
#
# NOTE: We no longer randomize actuator gains, joint friction, or armature!
# The PyTorch Actuator-Net natively models the real-world servo lag, backlash,
# and friction based on the Jetson Nano hardware telemetry dataset.
#
# ⚠️  DO NOT advance stages until:
#   Stage 0→1: Policy converges (reward plateau, stable gait)
#   Stage 1→2: Friction DR is stable; Stage 2 adds mild mass/CoM/leg-mass variation.
# ═══════════════════════════════════════════════════════════════════════════════
DR_STAGE: int = 1  # Stage 1: ground friction. Stage 2 adds mild base/leg mass and ±5 mm CoM.


@configclass
class RospugEnvCfg(DirectRLEnvCfg):
    # env
    decimation = 6
    episode_length_s = 20.0
    # PMTG Action space = 16, Obs space = 60
    # Policy outputs absolute amplitudes (PMTG-style) instead of residual deltas:
    #   thigh_amp(4): sigmoid → [THIGH_AMP_MIN, THIGH_AMP_MAX] per leg
    #   hip_signed(4): tanh   → [-HIP_AMP_MAX, +HIP_AMP_MAX]  per leg
    #   calf_amp(4):  sigmoid → [CALF_AMP_MIN, CALF_AMP_MAX]  per leg
    #   thigh_offset(4): sigmoid → [0.0, THIGH_OFFSET_MAX] per leg  (non-negative only — prevents CoM collapse)
    # obs breakdown: vel_cmd(3) + lin_vel(3) + ang_vel(3) + grav(3)
    #              + joint_pos_err(12) + joint_vel(12) + prev_action(16)
    #              + cpg_sin(4) + cpg_cos(4)  = 60
    # Privileged obs (sim-only, critic only): true_lin_vel(3) + true_height(1)
    #              + applied_torque(12) + foot_contact(4)  = 20
    action_space = 16  # thigh_amp(4) + hip_signed(4) + calf_amp(4) + thigh_offset(4)
    observation_space = 60  # actor obs — hardware-available only
    state_space = (
        20  # privileged obs — sim-only, concatenated with actor obs for critic
    )

    # simulation
    # NOTE: decimation=6 at dt=1/120 → policy runs at 20 Hz (control step = 50 ms).
    # Matches hardware deployment default (ctrl_hz=20 in pug_rl_hw.launch).
    # The delay DR range (16.9–23.2 ms) is calibrated directly to measured hardware RTT.
    sim: SimulationCfg = SimulationCfg(
        dt=1 / 120,
        render_interval=decimation,
        physics=PhysxCfg(
            gpu_max_rigid_patch_count=10 * 2**15,
        ),
    )

    robot_cfg: ArticulationCfg = ROSPUG_CONFIG.replace(
        prim_path="/World/envs/env_.*/Robot",
    )

    # viewer — positions the camera at a useful angle to watch the robot walk
    viewer: ViewerCfg = ViewerCfg(
        eye=(2.0, 2.0, 1.0),  # camera position (x, y, z) in world frame
        lookat=(0.0, 0.0, 0.15),  # look-at target: robot CoM height ~0.15m
    )

    # scene
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=4096, env_spacing=4.0, replicate_physics=True
    )

    # ── Custom parameters ──────────────────────────────────────────────────────
    velocity_command = [
        0.20,
        0.0,
        0.0,
    ]  # [v_x, v_y, omega_yaw] m/s, rad/s — reduced from 0.30 to allow flatter trot while suppressing roll sway
    # Current Trot period is 1.90 s (~0.53 Hz), not the older 2 Hz estimate.
    # Training range: vx ∈ [0.20, 0.40] with σ²=0.05 reward kernel; validate
    # achievable speed from measured simulation/hardware rather than the old estimate.
    #   Raised floor from 0.0 → 0.20: at cmd=0.15 and σ²=0.25, standing still earned 91%
    #   of max reward. The policy rationally preferred stillness. New range forces real motion.
    # ⚠️  Must be within training range: vx ∈ [0.20, 0.40]
    # Used as play.py eval command (training randomizes this on reset)
    action_scale = (
        0.5  # CPG delta scale [rad] (legacy; PMTG uses per-dim sigmoid/tanh bounds)
    )

    # ── PMTG amplitude bounds ─────────────────────────────────────────────────
    # These bounds define the physical range each leg's amplitude can take.
    # sigmoid maps raw policy logits → (0,1) → scaled to [min, max].
    # tanh  maps raw policy logits → (-1,1) → scaled to [-max, +max].
    #
    # Thigh: base was THIGH_AMP=0.125 rad ± 0.15*delta. Now the policy owns the
    #   full range [0.06, 0.35] rad. At GPO start (beta_t=0.1), sigmoid(0)=0.5
    #   → init amp = (0.06+0.35)/2 = 0.205 rad — a valid trot stride.
    # Hip: same max as old HIP_DELTA_SCALE=0.20 rad. Starts near zero (tanh(0)=0).
    # Calf (SYMMETRIC INIT): front and rear BOTH use [0.40, 0.80] rad in SIM.
    #   sigmoid(0)=0.5 → init_amp = (0.40+0.80)/2 = 0.60 rad for ALL 4 legs.
    #   This eliminates the asymmetric init (front=0.60 vs rear=1.025) that caused
    #   structural forward pitch (tilt_gy > max_roll_pitch) within the first 33 steps.
    #   Hardware mapping: pug_rl_node.py applies its own cubic polynomial per leg,
    #   so rear legs still physically move to their 1.65-rad equivalent on hardware.
    #   The old 1.65 in sim was a hardware-compensation artifact, not a SIM requirement.
    pmtg_thigh_amp_min: float = 0.06
    pmtg_thigh_amp_max: float = 0.35  # rad (20.05 deg) — hardware safe upper limit
    pmtg_thigh_offset_max: float = (
        0.20  # rad (11.46 deg) — dynamic forward/backward center shift
    )
    pmtg_hip_amp_max: float = 0.20  # rad — max lateral hip (unchanged from delta scale)
    pmtg_hip_command_limit: float = 0.15  # rad — match deployment's physical ±36-PWM cap
    pmtg_calf_amp_min: float = 0.40  # rad — min calf swing (all legs)
    pmtg_calf_amp_max_front: float = (
        1.55  # rad — increased to reach physical joint limits under 3.0 action clamp
    )
    pmtg_calf_amp_max_rear: float = (
        1.55  # rad — increased to reach physical joint limits under 3.0 action clamp
    )
    # Bound stance knee flexion independently of swing amplitude: high swing
    # amplitudes should not crouch the robot or drive knees into the ground.
    pmtg_calf_stance_amp_max: float = 0.50  # rad; conservative pending hardware clearance validation
    # Bound the opposite (swing/lift) side separately; front legs were over-lifting
    # in hardware despite using lower calf amplitudes than the rear legs.
    pmtg_calf_swing_ctrl_limit_front: float = 0.28  # rad; v124 trims peak lift, not stance
    pmtg_calf_swing_ctrl_limit_rear: float = 0.28  # rad; match front lift limit
    ctrl_delay_range_ms = (
        25.0,
        50.0,
    )  # Hardware RTT DR range: p5 (25ms) to measured max spike (40.4ms) + margin.
    # Source: hw_characterisation.json test8_rtt: mean=20.1ms, std=3.1ms, max=40.4ms.
    # IMPORTANT: Keep the upper bound at 50ms (= 1 full 20Hz control step), NOT tightened
    # to the p95 (23.2ms). The wider range forces the policy to pre-commit to foot lifts
    # and use proactive, higher-amplitude motions to hedge against delayed observations.
    # When narrowed to (16.9, 23.2ms), the policy degrades to reactive flat shuffling
    # because near-perfect observations make minimal-amplitude corrections sufficient.
    max_roll_pitch = 0.3491  # 20 deg; terminate unsafe high-tilt episodes earlier
    max_yaw_rate = 1.0  # rad/s - terminates episode if robot spins wildly out of control (prevents spinning exploit)
    resume_start_iter: int = 0
    # ↑ Set to the checkpoint iteration when resuming (e.g. 400 for model_400.pt).
    # Offsets the GPO Gompertz schedule so beta_t doesn't restart at 0.11 after resume.
    # Leave at 0 for fresh training from scratch.
    max_iterations: int = (
        10800  # Must match PPORunnerCfg.max_iterations; used by GPO beta_t schedule
    )
    num_steps_per_env: int = (
        24  # Must match PPORunnerCfg.num_steps_per_env; used by GPO beta_t schedule
    )

    # Reward scales
    rew_scale_lin_vel_xy = 6.0  # Increased velocity bonus
    rew_scale_ang_vel_z = (
        1.5  # Increased to force precise heading tracking and eliminate drift
    )
    rew_scale_yaw_drift = (
        -4.5  # Balanced anti-yaw penalty. At -8.0, a 0.9 rad/s wiggle costs -6.5/step
        # — strong enough to deter circling without overwhelming the velocity signal.
        # (was -15.0 which may over-constrain the gait; -8.0 keeps the exploit unprofitable
        # while leaving headroom for legitimate heading corrections).
    )  # Penalty for angular velocity when commanded to go straight.
    rew_scale_action_l2 = (
        -0.10  # Fresh training value. The -0.20 (v74) is for fine-tuning only — at that scale during
        # early training (iter <1000), the policy freezes all thigh actions near zero to avoid
        # penalties, killing locomotion and causing guaranteed falls. Restore to -0.20 at iter ~3000+
        # once a stable gait is established.
        # NOTE: rew_action_l2 covers actions[:,0:4] (thigh_amp) + actions[:,12:16] (thigh_offset) only.
    )
    rew_scale_hip_lateral_asym = (
        -0.5  # Penalises |left_hip_mag - right_hip_mag| where left/right = sum of |hip action| per side.
        # Hardware ground truth: FR_hip (right-front) ran at PWM span=139 vs BL_hip (left-back) at 87
        # across v69/v70/v71 — a persistent 52-unit lateral imbalance that correlates with roll degradation.
        # Scale calibration: at imbalance=0.5 (one side at 0.5 rad, other at 0.0): penalty=-0.5*0.5=-0.25/step.
        # At maximum imbalance (one side at 2.0, other at 0.0): penalty=-0.5*2.0=-1.0/step — significant but
        # not dominant relative to velocity reward (~5/step). Start conservative; increase to -1.0 if FR/BL
        # asymmetry persists in hardware runs after this retrain.
    )
    rew_scale_action_diag_asym = (
        -0.10  # Reduced from -0.25. At iter 1504 it was the single largest penalty (-4.47/step,
        # raw signal ~17.9). This overconstrained the policy: the penalty was so large it
        # prevented legitimate asymmetric balance corrections, forcing rapid symmetric
        # oscillations (chattering) instead. At -0.10 it still deters gross polarisation
        # but allows the policy to use asymmetric actions for active stabilisation.
    )
    rew_scale_hip_indiv = (
        -3.0  # Tripled from -1.0 to crush the LF/RB hip asymmetry exploit seen in v69.
        # v69 analysis: LF hip mean=-0.1023, RB pinned at -1.0 for 81% of steps.
        # At -3.0, a hip dim at 0.1 rad costs -3.0*(0.1^2) = -0.03/step per leg.
        # At full saturation (0.9 rad): -3.0*(0.9^2) = -2.43/step — makes pinning very expensive.
    )
    rew_scale_action_rate = (
        -0.05  # Applied DIRECTLY (not via tier3 soft-clip). At raw signal ~188/step this
        # gives ~-9.4/step — expensive enough to deter chattering without dominating
        # the +6.0 velocity reward. Was -0.10 (gave -18.8/step, too dominant) and
        # -0.015 (gave -2.35/step, essentially free to chatter due to tier3 saturation).
    )

    # ── Calf linkage backlash (four-bar hysteresis, Test 13) ─────────────────
    # Physical deadband: 3°–5° (0.052–0.087 rad) measured from hw_characterisation_angles.json.
    # Sampled per-env on reset. Applied as stateful directional deadband in _apply_action().
    calf_backlash_range_rad: tuple = (0.052, 0.087)  # (3°, 5°) physical calf slop
    rew_scale_alive = 0.1  # Decreased alive bonus
    rew_scale_terminated = -200.0  # Massive penalty for falling or collapsing
    rew_scale_base_height = 1.0  # exp-kernel with sigma=0.004 (see rospug_env.py).
    # Gradient at 0.095m: 47% of max. Gradient at 0.14m: 97.5% of max.
    # Wide enough to provide signal across the full [0.09, 0.15]m range without
    # a dead zone. Reverted from asymmetric penalty (pure penalty always negative
    # — shifts baseline without giving a clear "stand up first" signal).
    rew_scale_base_orientation = (
        -8.0
    )  # Stronger continuous shaping to discourage roll/pitch before termination.
    # At tilt_gy=0.209 (12 deg): -8.0 × 0.209² = -0.35/step — deter sway
    # without overwhelming the velocity reward (5.0 scale). Velocity tracking is still dominant.
    # Reverted to original -4.0 for flat-torso fine-tuning phase.
    rew_scale_joint_deviation = (
        -0.04
    )  # Penalty for large excursions from nominal joint pos
    rew_scale_joint_pos_err = (
        -0.10
    )  # Penalty for commanded vs actual joint position tracking error (Rule 9)
    rew_scale_foot_clearance = (
        0.5  # Run 35 fix: reduced from 2.0. At 2.0 with 4 fast-swinging legs,
        # this alone earned ~4-8/step from spinning in place, outweighing the
        # velocity reward (+5.0). The foot_clearance reward must stay clearly
        # subordinate to the velocity tracking reward.
    )
    rew_scale_foot_drag = (
        -2.00  # Cranked heavily to force the policy out of its 1.3cm shuffle optimum.
        # Now, failing to lift the foot high enough will massively tank the reward,
        # forcing the policy to find a new equilibrium that prioritizes physical height.
    )
    rew_scale_foot_height = (
        0.75  # Unified anti-slide reward (normalized via clearance_fraction)
    )
    rew_scale_knee_collision = (
        -20.0
    )  # Strong penalty if knee drops below 3cm above ground
    rew_scale_swing_overtime = (
        -0.15  # Penalty after the current nominal trot swing plus ~50% headroom.
        # At vx=0.20–0.40 m/s, the updated duty formula gives ~10.3–11.0 swing steps;
        # threshold 17 leaves roughly 55–65% headroom.
        # The actual penalty still depends on measured foot height/contact duration.
        # Directly targets the 3-legged balance local optimum (one foot held aloft).
    )
    foot_clearance_target = (
        0.025  # Relative clearance [m] above the lowest foot to earn max reward (2.5 cm).
        # Lowered from 3.0cm: policy was stuck at ~2.3cm avg with 3.0cm target causing flat
        # gradient. 2.5cm is within reliable reach of the 1.55rad calf amp bounds.
        # Physical CPG/linkage caps maximum clearance to ~3.2cm.
        # Used for the normalized zero-sum foot height/drag objective.
    )
    knee_clearance_target = (
        0.03  # Min clearance [m] for knees to prevent scraping (3 cm)
    )
    # rew_scale_torque: L2 on all 12 applied joint torques (general effort)
    # rew_scale_calf_torque: L2 on calf PD demand (kp*(target-pos)), scaled
    #   strongly to prevent stiff calf hyperextension on hard landings.
    rew_scale_torque = -0.0005  # Normalized against HTS-30HS stall torque (2.94 N·m):
    # k_τ = 0.0005 / (2.94)² = 5.79e-5 per (N·m)². Matches CASE 2025 actual value.
    # Keep fixed across DR stages and frequency ablations — only the effective
    # torque magnitude changes, not this coefficient.
    # rew_scale_calf_torque deleted  # REMOVED: structural contradiction with CALF_AMP=0.90.
    # Calf MUST produce high PD demand during swing by design (kp*(target-pos) is large
    # when theta folds at 0.90 rad). Penalizing this fights our own CPG design.
    # Hyperextension protection is already covered by: rew_knee_collision + URDF limits.

    # ── Domain Randomization ───────────────────────────────────────────────────
    # All terms are defined here. The DR_STAGE gate in __post_init__ below
    # activates them incrementally. Stages must be advanced manually and
    # only after the policy demonstrates stable learning at the current stage.

    @configclass
    class EventCfg:
        # ── STAGE 1: Ground friction ─────────────────────────────────────────
        # Root cause of previous collapses:
        #   Ground plane friction = 1.0 (fixed). Robot default feet friction = 1.0.
        #   PhysX combined friction = min(foot, ground).
        #   → Range (1.1, 1.35): min(1.1–1.35, 1.0) = always 1.0 → no-op!
        #   → Range (0.95, 1.1): min(0.95–1.1, 1.0) = 0.95–1.0 → only 5% variation!
        #   → Range (0.3, 0.8): min(0.3–0.8, 1.0) = 0.3–0.8 → full realistic slip range!
        # FIX: target only the foot/calf links, range (0.3, 0.8).
        # This captures rubber-tip-on-smooth-floor to rubber-tip-on-carpet variation.
        ground_friction: EventTerm = EventTerm(
            func=mdp.randomize_rigid_body_material,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    body_names=["calf_Link_.*"],  # Only foot contact bodies
                ),
                "num_buckets": 64,
                "static_friction_range": (
                    0.25,
                    0.7,
                ),
                "dynamic_friction_range": (0.25, 0.7),
                "restitution_range": (0.0, 0.0),
            },
        )

        # ⚠️  NOTE: body_velocity_reset and joint_pos_init below are currently DEAD CODE.
        # They run inside super()._reset_idx() via EventManager (mode='reset'), but the custom
        # _reset_idx() then calls write_root_velocity_to_sim(default_state) and
        # write_joint_state_to_sim(default_joint_pos) AFTER, overwriting both.
        # Only ground_friction (material property, not state) actually persists.
        # TODO: Move joint/vel noise into _reset_idx() directly if needed.
        body_velocity_reset: EventTerm = EventTerm(
            func=mdp.reset_root_state_uniform,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "pose_range": {"x": (-0.0, 0.0), "y": (-0.0, 0.0)},
                "velocity_range": {
                    "x": (-0.05, 0.05),
                    "y": (-0.05, 0.05),
                    "z": (-0.02, 0.02),
                },
            },
        )

        joint_pos_init: EventTerm = EventTerm(
            func=mdp.reset_joints_by_offset,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", joint_names=[".*_(joint|thigh|calf)"]
                ),
                "position_range": (
                    -0.08,
                    0.08,
                ),  # Dead code — overwritten by custom _reset_idx.
                "velocity_range": (
                    -0.5,
                    0.5,
                ),  # Dead code — overwritten by custom _reset_idx.
            },
        )

        # ── STAGE 2a: Link mass and CoM ───────────────────────────────────────
        # base_link mass distributed appropriately (fixed during URDF refinement).
        # Stage 2 base mass scale is intentionally mild: 0.98–1.05 of nominal.
        base_mass: EventTerm = EventTerm(
            func=mdp.randomize_rigid_body_mass,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=["base_link"]),
                "mass_distribution_params": (
                    0.98,
                    1.05,
                ),  # Mild per-episode variation
                "operation": "scale",
                "distribution": "uniform",
                "recompute_inertia": False,  # MUST BE FALSE! True discards URDF inertias!
            },
        )

        # Stage 2 only: modest per-episode CoM offset, up to ±5 mm on each axis.
        # This models small assembly/battery imbalance without a large destabilizing shift.
        base_com: EventTerm = EventTerm(
            func=mdp.randomize_rigid_body_com,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=["base_link"]),
                "com_range": {
                    "x": (-0.005, 0.005),
                    "y": (-0.005, 0.005),
                    "z": (-0.005, 0.005),
                },
            },
        )

        leg_mass: EventTerm = EventTerm(
            func=mdp.randomize_rigid_body_mass,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", body_names=[".*(joint|thigh|calf)_Link.*"]
                ),
                "mass_distribution_params": (
                    0.98,
                    1.05,
                ),  # Mild per-episode variation
                "operation": "scale",
                "distribution": "uniform",
                "recompute_inertia": False,  # MUST BE FALSE! True discards URDF inertias!
            },
        )

        # ── STAGE 2b: Push perturbations (currently disabled by zero ranges) ──
        # Set nonzero ranges only after stable base locomotion is confirmed.
        push_robot: EventTerm = EventTerm(
            func=mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=(12.0, 18.0),  # Less frequent
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "velocity_range": {
                    "x": (0.0, 0.0),
                    "y": (0.0, 0.0),
                    "z": (0.0, 0.0),
                    "roll": (0.0, 0.0),
                    "pitch": (0.0, 0.0),
                    "yaw": (0.0, 0.0),
                },
            },
        )

        # (Joint friction and armature randomization removed: handled by Actuator-Net)

    events: EventCfg = EventCfg()

    def __post_init__(self):
        """Activate only the EventTerms appropriate for the current DR_STAGE.

        Disabled terms are deleted from the config so they consume zero compute
        and have zero effect on training — no silent zero-magnitude gotcha.
        """
        if DR_STAGE < 1:
            del self.events.ground_friction
            del self.events.body_velocity_reset
            del self.events.joint_pos_init

        if DR_STAGE < 2:
            del self.events.base_mass
            del self.events.base_com
            del self.events.leg_mass
            del self.events.push_robot
