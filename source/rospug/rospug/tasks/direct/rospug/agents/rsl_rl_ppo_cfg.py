# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils.configclass import configclass

from isaaclab_rl.rsl_rl import (
    RslRlMLPModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
)


@configclass
class PPORunnerCfg(RslRlOnPolicyRunnerCfg):
    # ── Runner ────────────────────────────────────────────────────────────────
    # 24 steps × 4096 envs = 98,304 transitions per iteration.
    # At ~20 Hz policy rate, 24 steps = 1.2 s of experience per env per iter.
    num_steps_per_env = 24
    max_iterations = 10800  # Full training budget (Runs 24/25 used this)
    save_interval = 100
    experiment_name = "rospug_cpg_rl"
    empirical_normalization = False  # Use obs_normalization in actor/critic instead

    # ── Observation routing (asymmetric actor/critic) ─────────────────────────
    # actor  → sees only "policy" (60-dim, hardware-available)
    # critic → sees "policy" + "privileged" (60 + 20 = 80-dim, sim-only)
    # The "privileged" key is populated in _get_observations() in rospug_env.py.
    # At deployment, only the actor is queried — the critic and privileged data
    # are discarded after training.
    obs_groups = {
        "actor": ["policy"],
        "critic": ["policy", "privileged"],
    }

    # ── Actor (policy) network ────────────────────────────────────────────────
    # Input:  60-dim observation (vel_cmd + IMU + joint_pos_err + joint_vel + prev_action + CPG phases)
    # Output: 16-dim action (thigh_amp×4 + hip_signed×4 + calf_amp×4 + thigh_offset×4)
    #
    # Architecture rationale:
    #   - [256, 128, 64]: wide first layer to capture CPG phase correlations,
    #     tapering to force compression before the 16-dim PMTG output.
    #   - obs_normalization=True: running mean/std normalization per obs dim.
    #     The exported ONNX actor embeds EmpiricalNormalization; deployment must
    #     pass raw observations and must not apply a second external normalizer.
    #   - init_std=1.0: GPO now expands authority conservatively (beta≈0.25 at iter 500,
    #     ≈0.61 at 1000). Preserve enough exploration for the policy to adapt as the
    #     action range grows instead of locking into the early shuffle.
    actor = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(
            init_std=1.0,
            # std_type="log" is incompatible with scalar checkpoints (different param name).
            # Collapse prevention is via entropy_coef=0.055 + reduced diag_asym reward scale.
        ),
    )

    # ── Critic (value) network ────────────────────────────────────────────────
    # ASYMMETRIC: critic receives 80-dim input (60 actor obs + 20 privileged sim-only).
    # Privileged dims: true_lin_vel(3) + true_height(1) + applied_torque(12) + foot_contact(4)
    # NOTE: hidden_dims currently identical to actor — first layer will be implicitly
    # wider due to the critic's 80-dim input vs the actor's 60-dim input.
    # TODO: Increase to [512, 256, 128] once privileged obs are confirmed wired correctly.
    critic = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=True,
    )

    # ── PPO algorithm ─────────────────────────────────────────────────────────
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        # Fresh training: maintain exploration while the slower GPO warm-up grows
        # authority over the first ~2,700 iterations.
        # Restored exploration budget: prevents premature action std collapse (was collapsing to 0.09)
        clip_param=0.2,
        entropy_coef=0.06,  # 0.08 caused runaway std growth (1.78→2.87 in 26 iters, reward→-43K).
        # Original iter-1200 collapse was due to diag_asym dominating rewards (now fixed at -1.2).
        # 0.005 prevents std collapse without overwhelming the surrogate loss.
        num_learning_epochs=5,
        num_mini_batches=4,  # 98304 / 4 = 24576 samples per mini-batch
        learning_rate=3.0e-4,
        schedule="adaptive",  # Adaptive KL: reduces LR if policy updates too large
        gamma=0.99,  # Discount: horizon ~100 steps at 20 Hz = 5s
        lam=0.95,  # GAE lambda: standard for locomotion tasks
        desired_kl=0.013,  # Relaxed from 0.010: gives more room to re-explore after std collapse
        max_grad_norm=1.0,
    )
