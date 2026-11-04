"""Omnidirectional velocity-command sampler (pure torch; no Isaac Lab dependency).

Shared by the environment and scripts/prepare_omni_checkpoint.py so the training
distribution and the normalizer statistics can never diverge. All ranges come
from RospugEnvCfg (cmd_vx_range, cmd_vy_range, cmd_yaw_range, cmd_mode_probs,
cmd_pivot_fraction).
"""
from __future__ import annotations

import torch


def sample_commands(
    n: int,
    vx_range=(0.0, 0.28),
    vy_range=(-0.08, 0.08),
    yaw_range=(-0.45, 0.45),
    mode_probs=(0.40, 0.35, 0.15, 0.10),
    pivot_fraction: float = 0.5,
    device="cpu",
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Return an (n, 3) tensor of [vx, vy, yaw] commands.

    Modes: 0 straight line | 1 turning arcs | 2 diagonal crabbing |
           3 omni (a `pivot_fraction` of it is pure stop-and-pivot, vx=vy=0).
    """
    vx_min, vx_max = float(vx_range[0]), float(vx_range[1])
    vy_max = float(max(abs(vy_range[0]), abs(vy_range[1])))
    yaw_max = float(max(abs(yaw_range[0]), abs(yaw_range[1])))

    def U(lo, hi, k):
        return lo + (hi - lo) * torch.rand(k, device=device, generator=generator)

    u = torch.rand(n, device=device, generator=generator)
    p = torch.tensor(mode_probs, dtype=torch.float32)
    c = torch.cumsum(p / p.sum(), dim=0).tolist()
    m0 = u < c[0]
    m1 = (u >= c[0]) & (u < c[1])
    m2 = (u >= c[1]) & (u < c[2])
    m3 = u >= c[2]

    vx = torch.zeros(n, device=device)
    vy = torch.zeros(n, device=device)
    yaw = torch.zeros(n, device=device)

    # Upper vx per mode is capped so faster commands are only asked for straight walking.
    vx[m0] = U(min(0.15, vx_max), vx_max, int(m0.sum()))
    vx[m1] = U(max(vx_min, 0.10), min(0.25, vx_max), int(m1.sum()))
    yaw[m1] = U(-yaw_max, yaw_max, int(m1.sum()))
    vx[m2] = U(max(vx_min, 0.10), min(0.22, vx_max), int(m2.sum()))
    vy[m2] = U(-vy_max, vy_max, int(m2.sum()))
    vx[m3] = U(vx_min, min(0.20, vx_max), int(m3.sum()))
    vy[m3] = U(-0.75 * vy_max, 0.75 * vy_max, int(m3.sum()))
    yaw[m3] = U(-yaw_max, yaw_max, int(m3.sum()))

    # Pure stop-and-pivot: exactly what the Stage 2A navigator commands on emergency stop.
    pivot = m3 & (torch.rand(n, device=device, generator=generator) < pivot_fraction)
    k = int(pivot.sum())
    if k > 0:
        sign = torch.where(torch.rand(k, device=device, generator=generator) < 0.5, -1.0, 1.0)
        vx[pivot] = 0.0
        vy[pivot] = 0.0
        yaw[pivot] = sign * U(min(0.20, yaw_max), yaw_max, k)

    return torch.stack([vx, vy, yaw], dim=1)

