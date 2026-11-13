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
DR_STAGE: int = (
    2  # Stage 2: friction + mild mass/CoM/leg-mass variation for robust retraining.
)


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
    #              + applied_torque(12) + foot_vertical_speed(4) = 20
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
    # Current Trot period is 1.25 s (25 steps @ 20 Hz, ~500ms swing) matching hardware v137 (1.0s @ omega 0.8).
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
    # Calf (MINIMAL MOTION): front [0.05, 0.35] rad, rear [0.05, 0.25] rad.
    #   Significantly constrained to avoid knee strikes and PWM truncation on hardware.
    #   Foot lift and clearance are driven predominantly by thigh hip pitch.
    #   Hardware mapping: pug_rl_node.py applies a calibrated per-leg cubic/LUT
    #   after these policy bounds; it changes PWM conversion, not the radian cap.
    pmtg_thigh_amp_min: float = 0.06
    pmtg_thigh_amp_max: float = 0.35  # rad (20.05 deg) — hardware safe upper limit
    pmtg_thigh_offset_max: float = (
        0.20  # rad (11.46 deg) — dynamic forward/backward center shift
    )
    pmtg_hip_amp_max: float = 0.20  # rad — max lateral hip (unchanged from delta scale)
    pmtg_hip_command_limit: float = (
        0.15  # rad — match deployment's physical ±36-PWM cap
    )
    pmtg_roll_comp_gain: float = (
        0.35  # Proportional roll feed-forward gain inside _cpg_to_joints; stabilizes support polygon
    )
    # Give the calves enough stroke to overcome 0.087 rad of linkage backlash + lift 3cm:
    pmtg_calf_amp_min: float = (
        0.38  # rad — raised from 0.25: policy settled at action≈-0.68→0.35rad→1cm clearance.
    )
    # At 0.38 rad minimum, action=0.0 → 0.40 rad (1.5 cm), action=+0.77 → 0.49 rad (2.5 cm).
    # Policy now only needs a ~6σ jump (not 10σ) to reach the clearance target.
    # Raise rear swing stroke & limit within CALF_CTRL_SAFE_LIMITS (lb<=0.5199,
    # rb<=0.6100) while moderating front so nose stays level and rear feet clear bumps.
    pmtg_calf_amp_max_front: float = 0.46  # rad — moderated front clearance (peak swing <= 0.30 rad)
    pmtg_calf_amp_max_rear: float = (
        0.75  # rad — raised rear stroke (at duty=0.60, 0.75*0.691=0.518 -> clipped at 0.50 rad)
    )
    # Asymmetric swing waveform clamps within CALF_CTRL_SAFE_LIMITS:
    pmtg_calf_stance_amp_max: float = 0.35
    pmtg_calf_stance_ctrl_limit: float = (
        0.20  # rad — matches hardware ground extension clamp
    )
    pmtg_calf_swing_ctrl_limit_front: float = 0.30  # rad (safe limit is 0.45-0.60; moderated front)
    pmtg_calf_swing_ctrl_limit_rear: float = 0.50  # rad (safe limit is 0.5199 lb / 0.6100 rb)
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

    # ── H3 Sim-to-Real Latency Mitigation Experimental Arms (RSS 2027) ─────────
    # Configures the training plant delay and observation path across the 5 ablation arms:
    #   Arm 1 (Nominal Baseline): plant_delay_mode="nominal_delay", observer_type="nominal_1st_order", observer_receives_delayed_target=False
    #   Arm 3 (Matched Plant Delay, Nominal Observer): plant_delay_mode="matched_50ms", observer_type="nominal_1st_order", observer_receives_delayed_target=False
    #   Arm 4 (Fully Matched Treatment): plant_delay_mode="matched_50ms", observer_type="calibrated_2nd_order", observer_receives_delayed_target=False
    #   Arm 5 (Broad Delay Domain Randomization): plant_delay_mode="broad_randomized", observer_type="nominal_1st_order", observer_receives_delayed_target=False
    plant_delay_mode: str = "nominal_delay"
    observer_receives_delayed_target: bool = False
    observer_type: str = "nominal_1st_order"
    observer_wn: float = 22.492  # rad/s (calibrated natural frequency)
    observer_zeta: float = 0.889  # damping ratio (sub-critical damping)
    observer_tau_nom: float = 0.04  # s (nominal 1st-order time constant)
    max_roll_pitch = 0.3491  # 20 deg; terminate unsafe high-tilt episodes earlier
    max_yaw_rate = 2.5  # rad/s (~143.2 deg/s); prevents normal high-stepping trot yaw oscillations (~1.8-2.1 rad/s) from triggering false spin terminations.

    # ── Omnidirectional Command & Kinematic CPG Tuning (Stage 1) ──────────────
    cmd_vx_range: tuple = (0.0, 0.28)
    cmd_vy_range: tuple = (-0.08, 0.08)
    cmd_yaw_range: tuple = (-0.45, 0.45)
    cmd_mode_probs: tuple = (0.40, 0.35, 0.15, 0.10)  # straight | arcs | crab | omni
    cmd_pivot_fraction: float = 0.5  # share of the omni mode that is pure stop-and-pivot
    # Full symmetry regularization (1.0) on policy residual actions since kinematic CPG
    # handles turning/crabbing directly inside _cpg_to_joints().
    asym_relax_scale: float = 1.0
    cmd_resample_interval_s: float = 5.0  # Mid-episode command resampling (100 steps @ 20Hz)

    # Analytical CPG differential steering & lateral crabbing prior (Option 2):
    # Injects ASL/Tank differential thigh stride + Oncilla AA hip splay + lateral crabbing
    # directly into _cpg_to_joints() in phase with theta_thigh (mirrors visualize_gaits.py).
    cpg_nom_vx: float = 0.20  # Nominal forward velocity [m/s] for 1.0x thigh stride scaling
    cpg_k_yaw_thigh: float = 0.11  # rad/(rad/s): calibrated so cmd_yaw causes 1:1 physical yaw rate
    cpg_k_yaw_hip: float = 0.08  # rad/(rad/s): Oncilla AA fore/hind hip splay per unit cmd_yaw
    cpg_k_crab_hip: float = 1.50  # rad/(m/s): calibrated so cmd_vy causes 1:1 physical lateral speed

    resume_start_iter: int = 0
    # ↑ Set to 0 for fresh training from scratch (allows GPO Gompertz schedule to start smoothly at beta_min).
    # Set to checkpoint iteration when resuming (e.g. 3000 for model_2999.pt to give 100% GPO authority).
    gpo_full_authority_iter: int = 2000
    # ↑ Gompertz authority schedule: beta_t scales from beta_min to 1.0 over first 2000 iterations.
    gpo_beta_min: float = 0.35
    # ↑ Starting authority for GPO (0.35 = 35% policy authority on CPG at iter 0).
    gpo_beta_max: float = 1.0
    max_iterations: int = 10800  # Must match PPORunnerCfg.max_iterations
    num_steps_per_env: int = (
        24  # Must match PPORunnerCfg.num_steps_per_env; used by GPO beta_t schedule
    )

    # Reward scales
    rew_scale_lin_vel_x = 6.0  # Reward for forward movement along body x axis
    rew_scale_lin_vel_y = (
        -4.5
    )  # Penalty for lateral drift along body y axis (penalizes crabbing/vy; doubled to crush lateral drift)
    rew_scale_ang_vel_z = 2.0  # Strengthened heading reward with tight σ² kernel
    rew_scale_yaw_drift = (
        -4.5  # Strengthened anti-spin/anti-drift penalty (increased from -3.0); stops uncancelled yaw moments.
    )  # Penalty for angular velocity when commanded to go straight.
    rew_scale_action_l2 = (
        -0.10  # Fresh training value. The -0.20 (v74) is for fine-tuning only — at that scale during
        # early training (iter <1000), the policy freezes all thigh actions near zero to avoid
        # penalties, killing locomotion and causing guaranteed falls. Restore to -0.20 at iter ~3000+
        # once a stable gait is established.
        # NOTE: rew_action_l2 covers actions[:,0:4] (thigh_amp) + actions[:,12:16] (thigh_offset) only.
    )
    rew_scale_thigh_lateral_asym = (
        -5  # Doubled from -4.0: right legs sit 0.044 rad more retracted than left.
        # At -4.0, offset asymmetry generated only -0.26/step while causing 13.9cm lateral drift.
        # At -8.0, generates -0.52/step — enough to equalize left-right stance symmetry.
    )
    rew_scale_hip_lateral_asym = (
        -0.8  # Relaxed from -2.0 to un-handcuff the hips for active lateral balance
    )
    rew_scale_action_diag_asym = (
        -1.2  # Reduced from -2.5: at -2.5 the raw signal was generating -3.46/step
        # which dominated all positive rewards and created a pathological gradient
        # that prevented any other skill from improving. -1.2 still enforces
        # diagonal synchronization but doesn't overwhelm the velocity objective.
    )
    rew_scale_hip_indiv = (
        -0.5  # Relaxed from -3.0 to allow active hip stepping for balance recovery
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
        -12.0  # Stronger continuous shaping to keep torso flat and prevent roll/pitch sway.
    )
    rew_scale_joint_deviation = (
        -0.04
    )  # Penalty for large excursions from nominal joint pos
    rew_scale_joint_pos_err = (
        -0.10
    )  # Penalty for commanded vs actual joint position tracking error (Rule 9)
    rew_scale_foot_clearance = (
        1.5  # Raised from 0.5: was returning 0.00 every step — too weak to compete
        # with foot_drag penalty (-1.09) or break the shuffling local optimum.
        # At 1.5 it can provide 0.3-0.6/step of lift signal during proper swing.
    )
    rew_scale_foot_drag = (
        -2.00  # Penalize horizontal foot-tip motion only during estimated ground contact.
        # The prior calf-origin/low-clearance proxy also penalized valid swing motion.
    )
    rew_scale_calf_excursion = (
        -0.03  # Relaxed from -0.25: allows necessary knee flexion to overcome backlash and clear ground
    )
    rew_scale_foot_height = (
        2.0  # Phase-gated continuous swing lift reward to achieve full 2.5cm clearance
        # and prevent policy from collapsing calf amplitude to the minimum 0.40 rad clamp.
    )
    rew_scale_knee_collision = (
        -20.0
    )  # Strong penalty if knee drops below 4cm above ground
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
        0.04  # Min clearance [m] for knees to prevent scraping (4 cm)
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

        # Stage 2: per-episode CoM offset, ±1 cm (±10 mm) on each axis.
        # Models physical battery placement, payload, and wiring asymmetry.
        base_com: EventTerm = EventTerm(
            func=mdp.randomize_rigid_body_com,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=["base_link"]),
                "com_range": {
                    "x": (-0.010, 0.010),
                    "y": (-0.010, 0.010),
                    "z": (-0.010, 0.010),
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
            interval_range_s=(8.0, 14.0),
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "velocity_range": {
                    "x": (-0.10, 0.10),
                    "y": (
                        -0.15,
                        0.15,
                    ),  # Crucial: forces lateral hip recovery & prevents roll collapse
                    "z": (-0.02, 0.02),
                    "roll": (-0.25, 0.25),  # Direct angular roll impulse
                    "pitch": (-0.15, 0.15),
                    "yaw": (-0.10, 0.10),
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
