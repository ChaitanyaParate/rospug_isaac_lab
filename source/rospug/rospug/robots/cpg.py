import torch
import numpy as np
import math

# ═══════════════════════════════════════════════════════════════════════════════
# Configuration & Globals
# ═══════════════════════════════════════════════════════════════════════════════

# CPG internal state indices (leg-first ordering used inside the Hopf oscillator)
# These index into the 12D (x, y) state tensors computed by step().
IDX = {
    'lf': (0, 1, 2),
    'lb': (3, 4, 5),
    'rf': (6, 7, 8),
    'rb': (9, 10, 11),
}

# Joint output indices — the ordering Isaac Lab assigns joints from the USD.
# Isaac Sim groups by type (all hips first, then thighs, then calves),
# sorted alphabetically within each type:
#   lf_joint=0, lb_joint=1, rf_joint=2, rb_joint=3  (hips)
#   lf_thigh=4,  lb_thigh=5,  rf_thigh=6,  rb_thigh=7  (thighs)
#   lf_calf=8,   lb_calf=9,   rf_calf=10,  rb_calf=11  (calves)
JOINT_IDX = {
    'lf': (0, 4, 8),
    'lb': (1, 5, 9),
    'rf': (2, 6, 10),
    'rb': (3, 7, 11),
}
LEG_ORDER = ['lf', 'lb', 'rf', 'rb']

# ── Sign Conventions (authoritative source: visualize_gaits.py, verified against foot_scan) ──
# Comment from visualize_gaits.py:
#   THIGH: negative → forward for LF/LB; positive → forward for RF/RB
#   CALF : negative → lift for LF/LB;    positive → lift for RF/RB
# HIP_SIGN: front/back grouping (LF+RF share a sign, LB+RB share a sign)
HIP_SIGN   = {'lf': +1, 'lb': -1, 'rf': +1, 'rb': -1}
THIGH_SIGN = {'lf': -1, 'lb': -1, 'rf': +1, 'rb': +1}
CALF_SIGN  = {'lf': -1, 'lb': -1, 'rf': +1, 'rb': +1}

# Physical output scaling (applied to the unit CPG output)
# ⚠️ HIP_AMP is DEAD CODE — it is not referenced in rospug_env.py._cpg_to_joints().
# Hip motion is 100% RL-driven via: curr_hip_amp = delta_hip * HIP_DELTA_SCALE
# Do NOT wire HIP_AMP into the formula without first resolving the sign convention
# for the hip joint axes in the URDF.
HIP_AMP        = 0.00   # DEAD CODE — not used in _cpg_to_joints()
HIP_DELTA_SCALE = 0.28  # actual hip gain: scales RL delta_hip action → radians
THIGH_AMP  = 0.125  # 7.2° — within hardware 5.5 Hz Bode bandwidth at 30 Hz (was 0.25 = 14.3°, too fast)
CALF_AMP   = 0.56   # 45.8° — hardware-validated open-loop value (visualize_gaits.py).
                    # Previously 0.90 in sim, but HW used 0.80. Aligning to 0.80 ensures
                    # RL delta_thigh actions modulate the same physical amplitude.
FRONT_THIGH_OFFSET = 0.00    # MUST stay 0.0! The forward lean is encoded in init_state
                               # (lf_thigh=-0.15, rf_thigh=+0.15). Applying ANY offset here
                               # via ts*(theta+offset) CANCELS the init_state lean because
                               # ts*offset = +0.15 for lf and -0.15 for rf, perfectly undoing
                               # the init_state ±0.15. Validated: visualize_gaits.py also uses 0.0.
BACK_THIGH_OFFSET  = 0.00   # Rear legs: RL discovers correct stance geometry via foot_drag penalty.

# ── Gait definitions ────────────────────────────────────────────────
# Periods from visualize_gaits.py — hardware-validated on physical ROSPug.
# 0.80s trot = 24 ctrl steps/cycle at 30Hz (safe for servo bandwidth).
# Isaac Lab's previous 0.50s trot = only 15 steps/cycle (too fast, never HW-validated).
# duty_factor is computed dynamically in _cpg_to_joints() based on cmd velocity,
# so it is NOT stored here.
GAITS = [
    {
        'name': 'Trot',   'gait_id': 1,
        'period': 0.80,   # hardware-validated (was 0.50 — too fast, 15 steps/cycle at 30Hz)
    },
    {
        'name': 'Walk',   'gait_id': 3,
        'period': 1.10,   # hardware-validated (was 0.72)
    }
]

CPG_ALPHA   = 10.0   
CPG_K_INTER = 0.15   
CPG_K_INTRA = 0.5    

def _build_phi(gait_id: int):
    phi = np.zeros((12, 12))
    adj = np.zeros((12, 12))

    LF_t, LB_t, RF_t, RB_t = 1, 4, 7, 10

    if gait_id == 1:
        phase = {LF_t: 0.0, LB_t: np.pi, RF_t: np.pi, RB_t: 0.0}
    else:
        phase = {LF_t: 0.0, RB_t: np.pi/2, RF_t: np.pi, LB_t: 3*np.pi/2}
    
    thighs = [LF_t, LB_t, RF_t, RB_t]
    inter = {(i, j): phase[j] - phase[i] for i in thighs for j in thighs if i < j}

    for (i, j), p in inter.items():
        phi[i, j] =  p
        phi[j, i] = -p
        adj[i, j] = 1
        adj[j, i] = 1

    for h, t, c in [(0, 1, 2), (3, 4, 5), (6, 7, 8), (9, 10, 11)]:
        phi[t, c] = -np.pi/2  
        phi[c, t] = np.pi/2   
        adj[t, c] = 1
        adj[c, t] = 1

    return phi, adj

class VectorizedCPGController:
    def __init__(self, num_envs: int, gait_id: int, device: str):
        self.num_envs = num_envs
        self.device = device
        self.gait_id = gait_id
        
        self.x = torch.zeros((num_envs, 12), device=device, dtype=torch.float32)
        self.y = torch.zeros((num_envs, 12), device=device, dtype=torch.float32)
        
        self.A = torch.ones(12, device=device, dtype=torch.float32)
        self.b = torch.zeros(12, device=device, dtype=torch.float32)
        self.alpha = CPG_ALPHA
        
        self.set_gait(gait_id)
        
        # Initialize all envs
        env_ids = torch.arange(num_envs, device=device)
        self.reset_idx(env_ids, gait_id)

    def set_gait(self, gait_id: int):
        self.gait_id = gait_id
        gait = next(g for g in GAITS if g['gait_id'] == gait_id)
        T = gait['period']
        
        self.native_omega = 2 * math.pi / T
        self.omega = torch.full((self.num_envs, 12), self.native_omega, device=self.device, dtype=torch.float32)
        
        phi, adj = _build_phi(gait_id)
        cos_inter = adj * np.cos(phi) * CPG_K_INTER
        sin_inter = adj * np.sin(phi) * CPG_K_INTER

        scale = CPG_K_INTRA / max(CPG_K_INTER, 1e-9)
        for h, t, c in [(0, 1, 2), (3, 4, 5), (6, 7, 8), (9, 10, 11)]:
            cos_inter[t, c] *= scale
            cos_inter[c, t] *= scale
            sin_inter[t, c] *= scale
            sin_inter[c, t] *= scale

        np.fill_diagonal(cos_inter, 0.0)
        np.fill_diagonal(sin_inter, 0.0)
        
        self._cos_inter = torch.tensor(cos_inter, device=self.device, dtype=torch.float32)
        self._sin_inter = torch.tensor(sin_inter, device=self.device, dtype=torch.float32)

    def reset_idx(self, env_ids: torch.Tensor, gait_id: int):
        if len(env_ids) == 0: return
        
        self.x[env_ids] = 0.0
        self.y[env_ids] = 0.0

        LF_h, LB_h, RF_h, RB_h = 0, 3, 6, 9
        LF_t, LB_t, RF_t, RB_t = 1, 4, 7, 10
        LF_c, LB_c, RF_c, RB_c = 2, 5, 8, 11

        if gait_id == 1:   
            ph = {LF_t: 0.0, RB_t: 0.0, RF_t: np.pi, LB_t: np.pi}
            calf_ph = {LF_c: 0.0, RB_c: 0.0, RF_c: np.pi, LB_c: np.pi}
            hip_ph = {LF_h: np.pi/2, RB_h: np.pi/2, RF_h: 3*np.pi/2, LB_h: 3*np.pi/2}
        else:           
            ph = {LF_t: 0.0, RB_t: np.pi/2, RF_t: np.pi, LB_t: 3*np.pi/2}
            calf_ph = {LF_c: 0.0, RB_c: np.pi/2, RF_c: np.pi, LB_c: 3*np.pi/2}
            hip_ph = {LF_h: np.pi/2, RB_h: np.pi, RF_h: 3*np.pi/2, LB_h: 0.0}

        for idx, p0 in {**ph, **calf_ph, **hip_ph}.items():
            r0 = self.A[idx].item()
            self.x[env_ids, idx] = r0 * math.cos(p0)
            self.y[env_ids, idx] = r0 * math.sin(p0)

    def step(self, dt: float) -> torch.Tensor:
        Y = self.y - self.b
        r2 = self.x**2 + Y**2

        # (num_envs, 12)
        dx = self.alpha * (self.A**2 - r2) * self.x - self.omega * Y
        dy = self.alpha * (self.A**2 - r2) * Y + self.omega * self.x

        # Coupling
        dx += torch.matmul(self.x, self._cos_inter.T) - torch.matmul(Y, self._sin_inter.T)
        dy += torch.matmul(self.x, self._sin_inter.T) + torch.matmul(Y, self._cos_inter.T)

        self.x += dx * dt
        self.y += dy * dt
        return self.y.clone()
