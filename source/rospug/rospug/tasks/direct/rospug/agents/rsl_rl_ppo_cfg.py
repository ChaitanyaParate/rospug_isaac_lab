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
    #   - init_std=1.0: We need high initial variance. Because GPO bounds the physical
    #     actions early on, if std decays too fast, the policy will fossilize
    #     before it fully unlocks at iteration 500. We must keep std high enough!
    actor = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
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
        # Fresh training: wide exploration budget — GPO bounds physical actions early,
        # so entropy must stay high long enough to unlock the full action range by iter ~500.
        # High-stepping pass: restore exploration budget so policy can break out of the shuffle
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,  # 98304 / 4 = 24576 samples per mini-batch
        learning_rate=3.0e-4,
        schedule="adaptive",  # Adaptive KL: reduces LR if policy updates too large
        gamma=0.99,  # Discount: horizon ~100 steps at 20 Hz = 5s
        lam=0.95,  # GAE lambda: standard for locomotion tasks
        desired_kl=0.002,
        max_grad_norm=1.0,
    )
