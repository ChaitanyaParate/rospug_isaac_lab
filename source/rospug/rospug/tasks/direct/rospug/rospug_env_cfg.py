# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from rospug.robots.rospug import ROSPUG_CONFIG

from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm, SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg
import isaaclab.sim as sim_utils
from isaaclab_physx.physics import PhysxCfg
from isaaclab.utils.configclass import configclass
import isaaclab.envs.mdp as mdp


# ═══════════════════════════════════════════════════════════════════════════════
# DR Stage Gate
#   0 = no randomization (deterministic training — start here, confirm convergence)
#   1 = + ground friction
#   2 = + actuator gains (log-uniform ±25%)
#   3 = + link mass + push perturbations
#   4 = + joint friction/armature + observation noise
#
# Hardware basis for gain distributions (from hw_characterisation.json):
#   - Bode neg3dB bandwidth: 5.5 Hz across hip, thigh, and calf joints
#   - Implied first-order time constant τ = 1/(2π×5.5) ≈ 0.029 s
#   - Stall torque @ 12V: 2.94 N·m; Velocity limit: 10.47 rad/s
#   - RTT: mean=21ms, p95=31ms → effective control: ~36-47 Hz (NOT 100Hz!)
#   - Stiffness nominal=3.0, Damping nominal=0.8 are the USD-validated values
#
# ⚠️  DO NOT advance stages until:
#   Stage 0→1: Policy converges (reward plateau, stable gait)
#   Stage 1→2: Friction DR doesn't destabilize
#   Stage 2→3: Gain DR doesn't destabilize; fix base_footprint mass bug first
#   Stage 3→4: Mass DR stable; VecNormalize pipeline verified
# ═══════════════════════════════════════════════════════════════════════════════
DR_STAGE: int = 3  # Stage 3: Link mass + push perturbations (fresh retry with height fix)


@configclass
class RospugEnvCfg(DirectRLEnvCfg):
    # env
    decimation = 4
    episode_length_s = 20.0
    # CPG Action space = 9, Obs space = 53
    # obs breakdown: vel_cmd(3) + lin_vel(3) + ang_vel(3) + grav(3)
    #              + joint_pos_err(12) + joint_vel(12) + prev_action(9)
    #              + cpg_sin(4) + cpg_cos(4)  = 53
    action_space = 9
    observation_space = 53
    state_space = 0

    # simulation
    # NOTE: decimation=4 at dt=1/120 → policy runs at 30 Hz.
    # Real hardware achieves ~36-47 Hz (hw_characterisation test8_rtt).
    # Keep sim at 30 Hz to be conservative — slightly below real, which
    # gives more robustness margin than training above real rate.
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

    # scene
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=4096, env_spacing=4.0, replicate_physics=True
    )

    # ── Custom parameters ──────────────────────────────────────────────────────
    velocity_command = [0.6, 0.0, 0.0]  # [v_x, v_y, omega_yaw] m/s, rad/s
    # ⚠️  Must be within training range: vx ∈ [-0.5, 0.8]
    # Used as play.py eval command (training randomizes this on reset)
    action_scale = 0.5  # CPG delta scale [rad]
    max_roll_pitch = 0.349  # 20 deg (0.349 rad) - strict threshold to prevent wobbling
    max_iterations: int = (
        4000  # Must match PPORunnerCfg.max_iterations; used by GPO beta_t schedule
    )

    # Reward scales
    rew_scale_lin_vel_xy = 5.0  # Increased velocity bonus
    rew_scale_ang_vel_z = (
        1.5  # Increased to force precise heading tracking and eliminate drift
    )
    rew_scale_yaw_drift = (
        -3.0
    )  # Penalty for angular velocity when commanded to go straight.
    rew_scale_action_rate = -0.5  # Tightened from -0.01 (CASE 2025 uses -1.5)
    rew_scale_alive = 0.1  # Decreased alive bonus
    rew_scale_terminated = -200.0  # Massive penalty for falling or collapsing
    rew_scale_base_height = 4.0  # Increased from 1.0: previous value was too weak to
       # compete with mass-randomization crouching discovered at Stage 3/4.
       # Robot settled at 0.093m (43% of 0.22m target) because crouching gave more
       # push-recovery stability than any height reward at scale=1.0 could prevent.
       # At scale=4.0, height reward ~16pts/step at correct height vs ~4pts before.
    rew_scale_base_orientation = -4.0  # Penalty for XY tilt (CASE 2025 uses -5.0)
    rew_scale_joint_deviation = (
        -0.5
    )  # Penalty for large excursions from nominal joint pos
    rew_scale_foot_clearance = (
        2.0  # Reward proportional to foot height × swing speed (sensor-free)
    )
    rew_scale_foot_drag = -3.0  # Weak backstop penalty for sliding feet
    rew_scale_foot_height = (
        3.0  # Exponential reward on foot height during swing — must rival vel reward
    )
    rew_scale_knee_collision = (
        -20.0
    )  # Strong penalty if knee drops below 3cm above ground
    foot_clearance_target = (
        0.025  # Min clearance [m] above ground to earn reward (2.5 cm)
    )
    knee_clearance_target = (
        0.03  # Min clearance [m] for knees to prevent scraping (3 cm)
    )
    # rew_scale_torque: L2 on all 12 applied joint torques (general effort)
    # rew_scale_calf_torque: L2 on calf PD demand (kp*(target-pos)), scaled
    #   strongly to prevent stiff calf hyperextension on hard landings.
    rew_scale_torque = -0.0005  # Matched to CASE 2025 paper actual value (-0.0005)
    rew_scale_calf_torque = -0.01  # Reduced drastically from -0.18

    # ── Domain Randomization ───────────────────────────────────────────────────
    # All terms are defined here. The DR_STAGE gate in __post_init__ below
    # activates them incrementally. Stages must be advanced manually and
    # only after the policy demonstrates stable learning at the current stage.

    @configclass
    class EventCfg:
        # ── STAGE 1: Ground friction ─────────────────────────────────────────
        # Low-risk. Captures real-world surface variability without needing
        # calibrated physical measurements. No blocking dependencies.
        ground_friction: EventTerm = EventTerm(
            func=mdp.randomize_rigid_body_material,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "num_buckets": 64,
                "static_friction_range": (0.4, 1.1),
                "dynamic_friction_range": (0.4, 1.1),
                "restitution_range": (0.0, 0.0),
            },
        )

        # ── STAGE 2: Actuator gains — log-uniform ────────────────────────────
        # Basis: hw_characterisation.json Bode data → τ ≈ 0.029 s at 5.5 Hz
        # Log-uniform because gain *ratios* matter, not additive error.
        # ±25% range accounts for: Bode sampling error, batch-to-batch servo
        # variance, and uncharacterised voltage-dependent behavior (test4).
        # Range: stiffness [2.25, 3.75], damping [0.60, 1.00]
        actuator_gains: EventTerm = EventTerm(
            func=mdp.randomize_actuator_gains,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", joint_names=[".*_(joint|thigh|calf)"]
                ),
                "stiffness_distribution_params": (0.75, 1.25),  # scale factor range
                "damping_distribution_params": (0.75, 1.25),
                "operation": "scale",
                "distribution": "log_uniform",
            },
        )

        body_velocity_reset: EventTerm = EventTerm(
            func=mdp.reset_root_state_uniform,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "pose_range": {"x": (-0.0, 0.0), "y": (-0.0, 0.0)},
                "velocity_range": {
                    "x": (-0.25, 0.25),
                    "y": (-0.25, 0.25),
                    "z": (-0.05, 0.05),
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
                "position_range": (-0.3, 0.3),
                "velocity_range": (-2.5, 2.5),
            },
        )

        # ── STAGE 3a: Link mass ───────────────────────────────────────────────
        # base_link mass distributed appropriately (fixed during URDF refinement).
        # base_mass range: 0.8 to 1.3 (Matches CASE 2025 paper)
        base_mass: EventTerm = EventTerm(
            func=mdp.randomize_rigid_body_mass,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=["base_link"]),
                "mass_distribution_params": (0.80, 1.30),  # Matches CASE 2025 paper
                "operation": "scale",
                "distribution": "uniform",
                "recompute_inertia": True,
            },
        )

        leg_mass: EventTerm = EventTerm(
            func=mdp.randomize_rigid_body_mass,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", body_names=[".*(joint|thigh|calf)_Link.*"]
                ),
                "mass_distribution_params": (0.85, 1.15),  # ±15% scale
                "operation": "scale",
                "distribution": "uniform",
                "recompute_inertia": True,
            },
        )

        # ── STAGE 3b: Push perturbations ─────────────────────────────────────
        # Add only AFTER stable base locomotion is confirmed.
        push_robot: EventTerm = EventTerm(
            func=mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=(10.0, 15.0),
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "velocity_range": {
                    "x": (-0.15, 0.15),
                    "y": (-0.15, 0.15),
                    "z": (0.0, 0.0),
                    "roll": (-0.05, 0.05),
                    "pitch": (-0.05, 0.05),
                    "yaw": (-0.1, 0.1),
                },
            },
        )

        # ── STAGE 4: Joint friction and armature ─────────────────────────────
        # ⚠️  Do NOT randomize position_limits — the URDF RL curriculum bounds
        # are incorrectly tagged as hardware limits. Fixing that is a blocker.
        joint_friction: EventTerm = EventTerm(
            func=mdp.randomize_joint_parameters,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", joint_names=[".*_(joint|thigh|calf)"]
                ),
                # friction: nominal 0.05, randomize ±60% (0.02–0.08)
                "friction_distribution_params": (0.02, 0.08),
                # armature: nominal 0.01, randomize ±50% (0.005–0.015)
                "armature_distribution_params": (0.005, 0.015),
                "operation": "abs",
                "distribution": "uniform",
            },
        )

    events: EventCfg = EventCfg()

    def __post_init__(self):
        """Activate only the EventTerms appropriate for the current DR_STAGE.

        Disabled terms are deleted from the config so they consume zero compute
        and have zero effect on training — no silent zero-magnitude gotcha.
        """
        if DR_STAGE < 1:
            del self.events.ground_friction
            del self.events.body_velocity_reset

        if DR_STAGE < 2:
            del self.events.actuator_gains
            del self.events.joint_pos_init

        if DR_STAGE < 3:
            del self.events.base_mass
            del self.events.leg_mass
            del self.events.push_robot

        if DR_STAGE < 4:
            del self.events.joint_friction
