# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils.configclass import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class PPORunnerCfg(RslRlOnPolicyRunnerCfg):
    # ── Runner ────────────────────────────────────────────────────────────────
    # 48 steps × 4096 envs = 196,608 transitions per iteration.
    # At ~30 Hz policy rate, 48 steps = 1.6 s of experience per env per iter.
    num_steps_per_env = 48
    max_iterations    = 4000     # Must match RospugEnvCfg.max_iterations (GPO β_t schedule uses T)
    save_interval     = 100
    experiment_name   = "rospug_cpg_rl"
    empirical_normalization = False  # Use obs_normalization in actor instead

    # ── Actor (policy) network ────────────────────────────────────────────────
    # Input:  53-dim observation (vel_cmd + IMU + joints + CPG phases)
    # Output: 9-dim action (4 delta_thigh + 4 delta_hip + 1 alpha_blend)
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
    # Slightly larger than actor to give a more accurate value baseline,
    # which reduces variance in the policy gradient estimate.
    critic = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=True,
    )

    # ── PPO algorithm ─────────────────────────────────────────────────────────
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef    = 1.0,
        use_clipped_value_loss = True,
        clip_param         = 0.2,       # Standard PPO clip; reduce to 0.1 if unstable
        entropy_coef       = 0.005,     # Stage 3 fix: reduced from 0.02 to stop the policy
                                        # from exploiting high action_std for survival.
                                        # 0.02 was creating perverse incentive to keep σ high
                                        # so random kicks accidentally recover balance (exploration drift).
                                        # 0.005 matches ETH ANYmal Stage 3+ DR training.
        num_learning_epochs  = 5,
        num_mini_batches     = 4,       # 98304 / 4 = 24576 samples per mini-batch
        learning_rate        = 3.0e-4,  # Lower than 1e-3 default; more stable for
                                        # locomotion with a shaped torque penalty
        schedule             = "adaptive",
        gamma                = 0.99,    # Discount: horizon ~100 steps at 30 Hz = 3.3s
        lam                  = 0.95,    # GAE lambda: standard for locomotion tasks
        desired_kl           = 0.005,  # Stage 3 fix: tightened from 0.01. The adaptive LR
                                       # scheduler halves LR whenever KL > 2×desired_kl, which
                                       # directly clamps the large entropy-increasing updates
                                       # that caused action_std to grow 0.24→0.33 in prev run.
        max_grad_norm        = 1.0,
    )