# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RSL-RL PPO Runner Configuration for Stage 2B High-Level Navigation & Obstacle Avoidance."""

from isaaclab.utils.configclass import configclass
from isaaclab_rl.rsl_rl import (
    RslRlMLPModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
)


@configclass
class NavPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    # ── Runner ────────────────────────────────────────────────────────────────
    # At 4 Hz high-level policy rate (0.25 s per step), 32 steps = 8.0 s of
    # trajectory horizon per environment per PPO iteration.
    num_steps_per_env = 32
    max_iterations = 1500
    save_interval = 100
    experiment_name = "rospug_nav_stage2b"
    empirical_normalization = False

    # ── Observation routing (asymmetric actor/critic) ─────────────────────────
    # actor  -> sees "policy" (48-dim hardware-available: 36 LiDAR + 12 nav/IMU/cmd state)
    # critic -> sees "policy" + "privileged" (48 + 9 = 57-dim sim-only)
    obs_groups = {
        "actor": ["policy"],
        "critic": ["policy", "privileged"],
    }

    # ── Actor (High-Level Navigation Policy) ──────────────────────────────────
    # Input:  48-dim observation
    # Output: 3-dim action logits mapped to [cmd_vx, cmd_vy, cmd_wz]
    actor = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(
            init_std=0.8,
        ),
    )

    # ── Critic (Value Network) ────────────────────────────────────────────────
    critic = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=True,
    )

    # ── PPO Algorithm ─────────────────────────────────────────────────────────
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.0065,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=3.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.010,
        max_grad_norm=1.0,
    )
