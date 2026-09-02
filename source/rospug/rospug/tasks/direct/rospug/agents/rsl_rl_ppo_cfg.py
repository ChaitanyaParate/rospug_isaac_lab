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
    # At ~30 Hz policy rate, 24 steps = 0.8 s of experience per env per iter.
    num_steps_per_env = 24
    max_iterations = 10800  # Full training budget (Runs 24/25 used this)
    save_interval = 100
    experiment_name = "rospug_cpg_rl"
    empirical_normalization = False  # Use obs_normalization in actor/critic instead

    # ── Observation routing (asymmetric actor/critic) ─────────────────────────
    # actor  → sees only "policy" (52-dim, hardware-available) — 52D since Run 41
    # critic → sees "policy" + "privileged" (52 + 20 = 72-dim, sim-only)
    # The "privileged" key is populated in _get_observations() in rospug_env.py.
    # At deployment, only the actor is queried — the critic and privileged data
    # are discarded after training.
    obs_groups = {
        "actor": ["policy"],
        "critic": ["policy", "privileged"],
    }

    # ── Actor (policy) network ────────────────────────────────────────────────
    # Input:  52-dim observation (vel_cmd + IMU + joints + CPG phases) — 52D since Run 41
    # Output: 8-dim action (4 delta_thigh + 4 delta_hip) — alpha blend removed in Run 41
    #
    # Architecture rationale:
    #   - [256, 128, 64]: wide first layer to capture CPG phase correlations,
    #     tapering to force compression before the 9-dim output.
    #   - obs_normalization=True: running mean/std normalization per obs dim.
    #     CRITICAL: VecNormalize stats must be saved and loaded at deployment.
    #     The hardware node (pug_rl_node.py) must apply the same normalization.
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
    # ASYMMETRIC: critic receives 73-dim input (53 actor obs + 20 privileged sim-only).
    # Privileged dims: true_lin_vel(3) + true_height(1) + applied_torque(12) + foot_contact(4)
    # NOTE: hidden_dims currently identical to actor — first layer will be implicitly
    # wider due to 73-dim input vs 53-dim actor input.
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
        # Fresh training config. For fine-tuning from a checkpoint, use:
        #   clip_param=0.1, learning_rate=5e-5, entropy_coef=0.007, schedule="fixed"
        clip_param=0.2,  # Standard PPO clip for fresh training
        entropy_coef=0.007,  # Reduced for fine-tuning stability (was 0.015)
        num_learning_epochs=5,
        num_mini_batches=4,  # 98304 / 4 = 24576 samples per mini-batch
        learning_rate=3.0e-4,  # Standard for fresh training; adaptive schedule will reduce
        schedule="adaptive",  # Adaptive KL: reduces LR if policy updates too large
        gamma=0.99,  # Discount: horizon ~100 steps at 30 Hz = 3.3s
        lam=0.95,  # GAE lambda: standard for locomotion tasks
        desired_kl=0.01,  # Target KL for adaptive schedule
        max_grad_norm=1.0,
    )
