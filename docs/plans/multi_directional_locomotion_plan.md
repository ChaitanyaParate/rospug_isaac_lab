# State-of-the-Art Implementation Plan: Multi-Directional Locomotion & Autonomous Obstacle Avoidance

> [!NOTE]
> **Status: ARCHIVED** (October 21, 2026)  
> Preserved as the reference specification and roadmap for multi-directional quadruped locomotion (forward, backward, turning, in-place pivot, station-keeping) and ROS `/cmd_vel` reactive obstacle avoidance integration.

> **Target Platform**: Hiwonder ROSpug (12-DOF Quadruped, 12× HTS-30HS Servos, Jetson Nano, Ubuntu 18.04 / ROS Melodic, NVIDIA Isaac Lab PhysX 5)  
> **Author**: Antigravity Pair Programmer  
> **Date**: October 19, 2026  
> **Baseline Checkpoint**: Golden Model [`model_1000.pt`](file:///home/chaitanya/rospug/logs/rsl_rl/rospug_cpg_rl/2026-10-16_11-34-38/model_1000.pt)  
> **Hardware Status**: Run v137 validated (59.09s continuous trot, 0 recovery aborts, -0.067°/s yaw drift, 0.0% thigh and rear-calf stance saturation)  
> **Theoretical Foundation**: Policies Modulating Trajectory Generators (PMTG, Iscen et al. 2018), `legged_gym` Task Reward Kernels (Rudin et al. 2022 / ETH Zürich RSL), and Non-Holonomic Legged Reactive Avoidance.

---

## 1. Executive Summary & Problem Formulation

The robot currently executes open/closed-loop straight-line trotting at a fixed operating point:
$$v_x = 0.20\text{ m/s}, \quad v_y = 0.0\text{ m/s}, \quad \omega_z = 0.0\text{ rad/s}$$

While this fixed-velocity baseline successfully resolved historical circling bugs (+29.7° yaw drift in `model_1500`–`model_5500`), calibrated rear-calf stance safety clamps ($[460, 540]\text{ PWM}$), and demonstrated $1.4\text{--}1.9\text{ cm}$ foot clearance on hardware, **autonomous obstacle avoidance requires dynamic, multi-directional command tracking**:

1. **Reversing ($v_x < 0$)**: Backing away from obstacles, corners, and dead-ends ($v_x \in [-0.25, -0.05]\text{ m/s}$).
2. **Yaw Steering ($\omega_z \neq 0$)**: Coordinated left/right turning while walking forward or backward ($\omega_z \in [-0.60, +0.60]\text{ rad/s} \approx \pm 34.4^\circ/\text{s}$).
3. **In-Place Pivoting ($v_x = 0, \omega_z \neq 0$)**: Zero-radius turning on the spot in tight corridors without linear translation.
4. **Station-Keeping ($v_x = 0, \omega_z = 0$)**: Controlled standing without knee scraping, foot slipping, or battery-draining continuous stepping.
5. **Reactive & Deliberative Navigation Interface**: Replacing hardcoded launch arguments (`~cmd_vx`) with an asynchronous, rate-limited `/cmd_vel` (`geometry_msgs/Twist`) subscriber, a 500ms safety watchdog, and reactive LiDAR obstacle reflex integration.

---

## 2. Theoretical Foundations: PMTG & Biomechanical Insights

### 2.1 The PMTG Architecture (Iscen et al., Google Brain)
In pure end-to-end reinforcement learning, teaching a quadruped to reverse, steer, and recover from arbitrary commands requires exploring massive state-action spaces, often resulting in unnatural gaits, foot dragging, or joint limit violations. 

Under the **PMTG (Policies Modulating Trajectory Generators)** paradigm:
1. **The Trajectory Generator (TG)** provides an inductive prior for periodic leg coordination. In our system, this is the **Hopf Vectorized CPG**, maintaining the fundamental diagonal trot coupling:
   $$\phi_{\text{LF}} = 0, \quad \phi_{\text{RB}} = 0, \quad \phi_{\text{RF}} = \pi, \quad \phi_{\text{LB}} = \pi$$
2. **The Policy Network ($\pi_\theta$)** does not synthesize high-frequency trajectories from scratch. Instead, it modulates low-frequency gait parameters:
   $$\mathbf{a}_t = \left[ A_{\text{thigh}}^{(0..3)}, \, A_{\text{hip}}^{(0..3)}, \, A_{\text{calf}}^{(0..3)}, \, \delta_{\text{thigh}}^{(0..3)} \right] \in \mathbb{R}^{16}$$
   - Thigh amplitude $A_{\text{thigh}} \in [0.06, 0.35]\text{ rad}$ (stride length)
   - Hip amplitude $A_{\text{hip}} \in [-0.20, +0.20]\text{ rad}$ (lateral steering & roll stability)
   - Calf amplitude $A_{\text{calf}} \in [0.40, 1.55]\text{ rad}$ (step height and ground clearance)
   - Thigh offset $\delta_{\text{thigh}} \in [0.0, 0.20]\text{ rad}$ (body center-of-mass pitch adjustment)
3. **Action Composition**: The target joint angles combine the CPG base trajectory and policy modulation:
   $$\mathbf{u}_{\text{target}} = \text{TG}(\boldsymbol{\theta}_{\text{CPG}}, \mathbf{a}_t) + \mathbf{u}_{\text{kinematic\_bias}}$$

### 2.2 Biomechanics of Backward Quadruped Trotting
A common misconception is that backward walking requires running the CPG in reverse time ($dt < 0$) or reversing footfall sequence. Biomechanical studies of quadrupeds (canines, felines, and equines) establish:
- **Phase Symmetry Remains Intact**: Diagonal pairs remain synchronized ($180^\circ$ out of phase with the opposing diagonal).
- **Kinematic Role Reversal**:
  - **Forward Trot**: During stance, the foot plants ahead of the hip and retracts backward relative to the torso, pushing the body forward. During swing, the foot sweeps forward in the air.
  - **Backward Trot**: During stance, the foot plants *behind* the hip and sweeps forward relative to the torso, pushing the body backward. During swing, the foot sweeps *rearward* in the air.
- **Morphological Workspace Limits**: Quadruped limbs have asymmetric workspaces (knees point forward, hocks angle rearward). In reverse motion, backward knee extension produces higher mechanical leverage; front toes risk catching the floor if swing lift is insufficient.

### 2.3 Turning Kinematics: Differential Stride vs. Hip Steering
For a quadruped with lateral track width $W \approx 0.18\text{ m}$:
$$v_{\text{left}} = v_x^{\text{cmd}} - \frac{W}{2}\omega_z^{\text{cmd}}, \qquad v_{\text{right}} = v_x^{\text{cmd}} + \frac{W}{2}\omega_z^{\text{cmd}}$$

1. **Differential Stride Modulation**:
   - To turn left ($\omega_z > 0$), right legs must generate greater forward linear displacement than left legs ($A_{\text{thigh, RF/RB}} > A_{\text{thigh, LF/LB}}$).
2. **In-Place Pivot ($v_x = 0, \omega_z \neq 0$)**:
   - Left legs execute reverse strides ($\text{dir}_{x, \text{left}} = -1$) while right legs execute forward strides ($\text{dir}_{x, \text{right}} = +1$).
3. **Hip Yaw/Abduction Assist**:
   - Hip servos contribute direct yaw torque by abducting front-left and rear-right legs outward while adducting front-right and rear-left legs inwards during swing placement.

---

## 3. Mathematical Formulation for Multi-Directional PMTG

### 3.1 Direction-Aware Thigh Modulation
To support forward ($v_x > 0$), reverse ($v_x < 0$), and pivot ($v_x = 0, \omega_z \neq 0$) motion without CPG limit-cycle discontinuities, we formulate a per-leg direction factor $\text{dir}_{x, i}$:

$$\text{dir}_{x, i} = \tanh\left(\frac{v_{x, i}^{\text{eff}}}{v_{\text{trans}}}\right)$$
where $v_{\text{trans}} = 0.05\text{ m/s}$ is a smooth transition boundary, and $v_{x, i}^{\text{eff}}$ is the effective linear velocity demand at leg $i$:
$$v_{x, i}^{\text{eff}} = v_x^{\text{cmd}} + \text{sign}_{\text{side}}(i) \cdot \frac{W}{2} \cdot \omega_z^{\text{cmd}}$$
$$\text{sign}_{\text{side}}(\text{LF, LB}) = -1, \qquad \text{sign}_{\text{side}}(\text{RF, RB}) = +1$$

The thigh target becomes:
$$\text{ctrl}_{\text{thigh}, i} = \text{ts}_i \cdot \left( \text{dir}_{x, i} \cdot \text{curr\_thigh\_amp}_i \cdot \theta_{\text{thigh}, i} + \text{curr\_thigh\_offset}_i \right)$$

**Behavioral Characteristics**:
- When $v_x^{\text{cmd}} = +0.20, \omega_z^{\text{cmd}} = 0$: $\text{dir}_{x} \approx +1.0$ (standard forward trot).
- When $v_x^{\text{cmd}} = -0.15, \omega_z^{\text{cmd}} = 0$: $\text{dir}_{x} \approx -1.0$ (smooth backward trot).
- When $v_x^{\text{cmd}} = 0.0, \omega_z^{\text{cmd}} = +0.50$: $\text{dir}_{x, \text{left}} \approx -0.76$, $\text{dir}_{x, \text{right}} \approx +0.76$ (in-place counter-rotating pivot).

### 3.2 Dynamic Duty Factor & Ground Overlap Schedule
The calibrated 4-leg support overlap schedule from Run v137 is generalized for absolute velocity:
$$v_{\text{norm}} = \sqrt{(v_x^{\text{cmd}})^2 + \left(\frac{W}{2}\omega_z^{\text{cmd}}\right)^2}$$
$$\text{duty\_factor} = \text{clamp}\left(0.60 - 0.10 \cdot (v_{\text{norm}} - 0.20), \, 0.52, \, 0.75\right)$$

At low speed or in-place pivot ($v_{\text{norm}} \to 0$), the duty factor increases to $\approx 0.65\text{--}0.70$, increasing the 4-leg support phase duration ($> 75\text{ ms}$) to maximize balance stability.

---

## 4. Isaac Lab Simulation Architecture ([`rospug`](file:///home/chaitanya/rospug))

### 4.1 Multi-Modal Command Sampling (`rospug_env.py`)
In [`rospug_env.py`](file:///home/chaitanya/rospug/source/rospug/rospug/tasks/direct/rospug/rospug_env.py#L986-L1002), we re-structure `_reset_idx()` with a 5-component distribution across 4,096 parallel environments:

```python
if self.num_envs >= 100:
    num_reset = len(env_ids)
    mode = torch.rand(num_reset, device=self.device)

    vx = torch.zeros(num_reset, device=self.device)
    vy = torch.zeros(num_reset, device=self.device)
    yaw = torch.zeros(num_reset, device=self.device)

    # Mode 1 (40%): Forward walking with variable steering
    m1 = mode < 0.40
    vx[m1] = torch.empty(m1.sum(), device=self.device).uniform_(0.10, 0.35)
    yaw[m1] = torch.empty(m1.sum(), device=self.device).uniform_(-0.60, 0.60)

    # Mode 2 (25%): Straight forward walking (critical for drift-free baseline)
    m2 = (mode >= 0.40) & (mode < 0.65)
    vx[m2] = torch.empty(m2.sum(), device=self.device).uniform_(0.15, 0.35)
    yaw[m2] = 0.0

    # Mode 3 (15%): Backward walking with steering
    m3 = (mode >= 0.65) & (mode < 0.80)
    vx[m3] = torch.empty(m3.sum(), device=self.device).uniform_(-0.25, -0.05)
    yaw[m3] = torch.empty(m3.sum(), device=self.device).uniform_(-0.40, 0.40)

    # Mode 4 (10%): In-place pivot turns
    m4 = (mode >= 0.80) & (mode < 0.90)
    vx[m4] = 0.0
    sign = torch.where(torch.rand(m4.sum(), device=self.device) > 0.5, 1.0, -1.0)
    yaw[m4] = sign * torch.empty(m4.sum(), device=self.device).uniform_(0.25, 0.60)

    # Mode 5 (10%): Station-keeping (idle stand)
    m5 = mode >= 0.90
    vx[m5] = 0.0
    yaw[m5] = 0.0

    self.velocity_command[env_ids] = torch.stack([vx, vy, yaw], dim=1)
```

### 4.2 Decoupled Task Reward Formulation (`rospug_env.py`)
In [`compute_rewards()`](file:///home/chaitanya/rospug/source/rospug/rospug/tasks/direct/rospug/rospug_env.py#L1100-L1235), the task rewards and symmetry constraints are reformulated using standard `legged_gym` Gaussian kernels:

```python
# 1. Commanded straight condition
is_straight = (torch.abs(velocity_command[:, 2]) < 0.02) & (torch.abs(velocity_command[:, 0]) > 0.05)
is_turning  = ~is_straight

# 2. Linear velocity tracking (symmetric for forward and reverse)
lin_vel_error_x = torch.square(velocity_command[:, 0] - root_lin_vel_b[:, 0])
rew_lin_vel_x = rew_scale_lin_vel_x * torch.exp(-lin_vel_error_x / 0.05)

# 3. Lateral velocity drift penalty (suppress unwanted crabbing)
lin_vel_drift_y = torch.abs(velocity_command[:, 1] - root_lin_vel_b[:, 1])
rew_lin_vel_y = rew_scale_lin_vel_y * lin_vel_drift_y

# 4. Angular velocity tracking (σ² = 0.04)
ang_vel_error = torch.square(velocity_command[:, 2] - root_ang_vel_b[:, 2])
rew_ang_vel_z = rew_scale_ang_vel_z * torch.exp(-ang_vel_error / 0.04)

# 5. Yaw drift penalty: ONLY fires when commanded straight
rew_yaw_drift = (
    rew_scale_yaw_drift
    * torch.abs(root_ang_vel_b[:, 2])
    * is_straight.float()
)

# 6. CRITICAL BUG FIX: Gate Asymmetry Penalties During Commanded Turns!
# In turning, left-right stride differential is MANDATORY. Do not penalize it!
rew_thigh_lateral_asym = (
    rew_scale_thigh_lateral_asym
    * (thigh_lateral_diff + offset_lateral_diff)
    * is_straight.float()
)
rew_hip_lateral_asym = (
    rew_scale_hip_lateral_asym
    * torch.abs(left_hip_mag - right_hip_mag)
    * is_straight.float()
)

# 7. Diagonal action symmetry: soften during pivot turns
rew_action_diag_asym = (
    rew_scale_action_diag_asym
    * (thigh_diag_diff + hip_diag_diff + calf_diag_diff + offset_diag_diff)
    * is_straight.float()
)

# 8. Zero-velocity station-keeping stability bonus
# When commanded to stand (vx=0, wz=0), reward zero joint motion & nominal standing height
is_standing = (torch.abs(velocity_command[:, 0]) < 0.02) & (torch.abs(velocity_command[:, 2]) < 0.02)
stand_height_err = torch.square(root_pos_w[:, 2] - 0.15)
stand_vel_err = torch.sum(torch.square(joint_vel), dim=1)
rew_stand = 2.0 * torch.exp(-stand_height_err / 0.002) * torch.exp(-stand_vel_err / 2.0) * is_standing.float()
```

---

## 5. Three-Stage Curriculum & Policy Progression

To guarantee stability and avoid catastrophic forgetting of the $1.4\text{--}1.9\text{ cm}$ foot clearance and flat pitch achieved in `model_1000.pt`, training will follow a gated 3-stage curriculum:

```mermaid
graph TD
    A["Golden Checkpoint model_1000.pt<br>(Stable trot, 0 circling, zero hip saturation)"] --> B["Stage 1: Steering Curriculum<br>vx ∈ [0.15, 0.35], wz ∈ [-0.40, +0.40]<br>Train 1,500 iterations"]
    B --> C["Stage 2: Reversing & Pivot Curriculum<br>vx ∈ [-0.25, +0.35], wz ∈ [-0.60, +0.60]<br>Train 2,000 iterations"]
    C --> D["Stage 3: Full Non-Holonomic Envelope + Stand<br>Add vx=0, wz=0 station-keeping & step transitions<br>Train 1,500 iterations"]
    D --> E["Multi-Directional Golden Policy<br>(Export policy.onnx & policy.pt)"]
```

### Stage Milestones & Validation Gates
| Stage | Parameter Scope | Target Metric | Stopping Gate |
| :--- | :--- | :--- | :--- |
| **Stage 1: Yaw Steering** | $v_x \in [0.15, 0.35]$, $\omega_z \in [-0.40, 0.40]$ | $\omega_z$ tracking error $< 0.08\text{ rad/s}$ | Mean reward $> 1,000$, hip excursion $< 0.12\text{ rad}$ |
| **Stage 2: Reversing & Pivot** | $v_x \in [-0.25, 0.35]$, $\omega_z \in [-0.60, 0.60]$ | $v_x$ tracking error $< 0.05\text{ m/s}$ in reverse | Foot clearance in reverse $> 1.2\text{ cm}$, 0 fall aborts |
| **Stage 3: Stand & Full Envelope** | $v_x \in [-0.25, 0.35]$, $\omega_z \in [-0.60, 0.60]$, $v=0$ | Base height $15.0 \pm 0.8\text{ cm}$ at stand | Zero fall rate across 4,096 envs over 10s episodes |

---

## 6. Hardware Deployment Node Overhaul ([`rospug-cpg-rl`](file:///home/chaitanya/rospug-cpg-rl))

### 6.1 ROS `/cmd_vel` Subscriber & Slew-Rate Limiter
In [`src/pug_bringup/scripts/pug_rl_node.py`](file:///home/chaitanya/rospug-cpg-rl/src/pug_bringup/scripts/pug_rl_node.py):

```python
# 1. Subscriber setup in __init__
self._sub_cmd_vel = rospy.Subscriber("/cmd_vel", Twist, self._cb_cmd_vel, queue_size=1)
self._target_vx = 0.0
self._target_yaw = 0.0
self._last_cmd_vel_time = rospy.Time.now()

# 2. Twist Callback with Safety Deadband
def _cb_cmd_vel(self, msg: Twist):
    vx = msg.linear.x
    wz = msg.angular.z

    # Deadband suppression (filters joystick jitter and numerical noise)
    self._target_vx = 0.0 if abs(vx) < 0.02 else float(np.clip(vx, -0.25, 0.35))
    self._target_yaw = 0.0 if abs(wz) < 0.03 else float(np.clip(wz, -0.60, 0.60))
    self._last_cmd_vel_time = rospy.Time.now()

# 3. Control Step Rate Limiting & Safety Watchdog (20 Hz loop)
dt = self._dt_ctrl
dvx_max = 0.40 * dt  # 0.02 m/s per step (max accel 0.40 m/s²)
dwz_max = 1.20 * dt  # 0.06 rad/s per step (max angular accel 1.20 rad/s²)

# Watchdog timeout: automatically stop if command source drops for > 500 ms
if (rospy.Time.now() - self._last_cmd_vel_time).to_sec() > 0.50:
    self._target_vx = 0.0
    self._target_yaw = 0.0

# Slew-rate limiter
self.cmd_vx += np.clip(self._target_vx - self.cmd_vx, -dvx_max, dvx_max)
self.cmd_yaw += np.clip(self._target_yaw - self.cmd_yaw, -dwz_max, dwz_max)
```

### 6.2 State Estimation During Multi-Directional Motion
- **Angular Velocity ($\omega_z$)**: Sourced directly from the calibrated onboard 6-DOF IMU gyroscope Z-axis (`board.get_imu()`). Gyroscopes do not suffer from translational integration drift, providing accurate instantaneous feedback to the actor observation `obs[8]`.
- **Linear Velocity ($v_x, v_y$)**:
  - Run `collect_ve_data_isaac.py` with the Stage 3 multi-directional policy (800,000 steps).
  - Train and export `ve_best_scripted.onnx`.
  - In `pug_rl_node.py`, the rate-limited commands $[v_x^{\text{cmd}}, 0, \omega_z^{\text{cmd}}]$ serve as the fallback/warmup velocity proxy until the 50-step history buffer fills.

---

## 7. Autonomous Obstacle Avoidance Architecture

```
               ┌────────────────────────────────────────────────────────┐
               │         Perception Sensors (Jetson Nano)               │
               │   • 2D LiDAR (RPLiDAR A1/A2, /scan @ 10 Hz)            │
               │   • Depth Camera (Intel RealSense D435, /depth)        │
               └───────────────────────────┬────────────────────────────┘
                                           │
                                           ▼
               ┌────────────────────────────────────────────────────────┐
               │             Obstacle Avoidance Layer                   │
               │                                                        │
               │ Tier 1: Reactive Safety Reflex (Node: pug_obstacle_avoid) │
               │   • Front clearance < 0.35m ➔ Emergency reverse (vx = -0.15) │
               │   • Left/Right clearance delta ➔ Steer away (wz = ±0.4) │
               │                                                        │
               │ Tier 2: Deliberative Path Planning (move_base)         │
               │   • costmap_2d (local & global obstacles)             │
               │   • DWA / TEB Local Planner (non-holonomic config)     │
               └───────────────────────────┬────────────────────────────┘
                                           │ /cmd_vel (Twist)
                                           ▼
               ┌────────────────────────────────────────────────────────┐
               │            RL Locomotion Controller (pug_rl_node)      │
               │   • Slew rate limiter & 500ms watchdog                 │
               │   • PMTG + Isaac Lab ONNX Actor Network (20 Hz)        │
               │   • Servo safety limiters & rear calf clamp [460, 540] │
               └───────────────────────────┬────────────────────────────┘
                                           │
                                           ▼
               ┌────────────────────────────────────────────────────────┐
               │        12× HTS-30HS Bus Servos (/dev/rrc @ 115200)     │
               └───────────────────────────┬────────────────────────────┘
```

### 7.1 Tier 1: Reactive LiDAR Reflex Node (`pug_obstacle_avoidance.py`)
A lightweight, zero-latency reactive node that guarantees hardware collision avoidance:

```python
#!/usr/bin/env python3
import rospy
import numpy as np
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import Twist

class PugObstacleAvoidance:
    def __init__(self):
        rospy.init_node("pug_obstacle_avoidance")
        self.pub_cmd = rospy.Publisher("/cmd_vel", Twist, queue_size=1)
        self.sub_scan = rospy.Subscriber("/scan", LaserScan, self._cb_scan, queue_size=1)
        
        self.stop_dist = rospy.get_param("~stop_dist", 0.25)       # meters
        self.slow_dist = rospy.get_param("~slow_dist", 0.50)       # meters
        self.reverse_speed = rospy.get_param("~reverse_speed", -0.15) # m/s
        self.turn_speed = rospy.get_param("~turn_speed", 0.40)     # rad/s

    def _cb_scan(self, msg: LaserScan):
        ranges = np.array(msg.ranges)
        ranges = np.where(np.isnan(ranges) | np.isinf(ranges), msg.range_max, ranges)
        
        # Sector indexing (assuming index 0 is front or standard angle_min)
        num_readings = len(ranges)
        front_idx = int(num_readings / 2)
        window = int(num_readings * (30.0 / 360.0)) # ±15° front cone
        
        front_ranges = ranges[max(0, front_idx - window): min(num_readings, front_idx + window)]
        left_ranges  = ranges[min(num_readings, front_idx + window): min(num_readings, front_idx + 3 * window)]
        right_ranges = ranges[max(0, front_idx - 3 * window): max(0, front_idx - window)]
        
        min_front = np.min(front_ranges) if len(front_ranges) > 0 else msg.range_max
        min_left  = np.min(left_ranges)  if len(left_ranges) > 0 else msg.range_max
        min_right = np.min(right_ranges) if len(right_ranges) > 0 else msg.range_max
        
        cmd = Twist()
        if min_front < self.stop_dist:
            # Immediate emergency reverse!
            cmd.linear.x = self.reverse_speed
            cmd.angular.z = 0.0
            rospy.logwarn_throttle(1.0, f"[Obstacle] Emergency reverse: front={min_front:.2f}m")
        elif min_front < self.slow_dist:
            # Steer toward the direction with more clearance
            cmd.linear.x = 0.08
            cmd.angular.z = self.turn_speed if min_left > min_right else -self.turn_speed
            rospy.loginfo_throttle(1.0, f"[Obstacle] Evading: front={min_front:.2f}m, steer={cmd.angular.z:.2f}")
        else:
            # Pass-through or nominal cruise
            cmd.linear.x = 0.20
            cmd.angular.z = 0.0
            
        self.pub_cmd.publish(cmd)

if __name__ == "__main__":
    PugObstacleAvoidance()
    rospy.spin()
```

### 7.2 Tier 2: Deliberative Navigation (`move_base` + `costmap_2d`)
- **Base Local Planner**: `teb_local_planner` configured with `holonomic_robot: false` and strict non-holonomic kinematics:
  ```yaml
  max_vel_x: 0.30
  max_vel_x_backwards: 0.20
  max_vel_theta: 0.60
  acc_lim_x: 0.40
  acc_lim_theta: 1.20
  min_turning_radius: 0.0 # Supports in-place pivoting
  ```

---

## 8. Step-by-Step Execution Checklist

```
Phase 1: Simulation Formulation (rospug)
  [ ] 1.1 Implement direction-aware thigh factor dir_x in rospug_env.py _cpg_to_joints()
  [ ] 1.2 Gate rew_thigh_lateral_asym, rew_hip_lateral_asym, and rew_action_diag_asym with is_straight
  [ ] 1.3 Add rew_stand reward term in compute_rewards() for zero-velocity stability
  [ ] 1.4 Update reset velocity command randomization in rospug_env.py for multi-modal distribution
  [ ] 1.5 Verify reward computation and gradient stability via scratch/test_cpg.py

Phase 2: Simulation Curriculum Training (Isaac Lab)
  [ ] 2.1 Stage 1 Run: Resume from model_1000.pt with steering curriculum (1,500 iters)
  [ ] 2.2 Stage 2 Run: Expand to reverse motion and pivot turns (2,000 iters)
  [ ] 2.3 Stage 3 Run: Full envelope + station-keeping (1,500 iters)
  [ ] 2.4 Play.py validation: verify forward, reverse, left-turn, right-turn, and in-place pivot
  [ ] 2.5 Export finalized policy: policy.onnx and policy.pt to deployment directory

Phase 3: State Estimation & VE Retraining
  [ ] 3.1 Run collect_ve_data_isaac.py with multi-directional policy (800k steps)
  [ ] 3.2 Train multi-directional Velocity Estimator neural network
  [ ] 3.3 Export ve_best_scripted.onnx to hardware deployment directory

Phase 4: Hardware Node & ROS 1 Integration (rospug-cpg-rl)
  [ ] 4.1 Implement /cmd_vel subscriber with slew-rate limiter and watchdog in pug_rl_node.py
  [ ] 4.2 Update pug_rl_hw.launch with default command topic and acceleration limits
  [ ] 4.3 Test bench-top execution with teleop_twist_keyboard to verify servo response in forward, reverse, and yaw
  [ ] 4.4 Live hardware run: test smooth 180° turns and reverse maneuvers on floor

Phase 5: Obstacle Avoidance Integration
  [ ] 5.1 Create reactive obstacle reflex node pug_obstacle_avoidance.py subscribing to /scan
  [ ] 5.2 Validate reflex override with live LiDAR sensor on Jetson Nano
```

---

## 9. Verification & Acceptance Criteria

| Capability | Metric | Target Threshold | Validation Tool |
| :--- | :--- | :--- | :--- |
| **Forward Locomotion** | Linear speed tracking ($v_x = 0.20$) | $0.18\text{--}0.22\text{ m/s}$ | Isaac `play.py` / Hardware JSONL |
| **Reverse Locomotion** | Linear speed tracking ($v_x = -0.15$) | $-0.12\text{ to } -0.17\text{ m/s}$ | Isaac `play.py` / Hardware JSONL |
| **Steering / Yaw Tracking** | Yaw rate error ($|\omega_z - \omega_z^{\text{cmd}}|$) | $< 0.08\text{ rad/s}$ ($< 4.6^\circ/\text{s}$) | Isaac `play.py` / Hardware IMU gyro |
| **Pivot in Place** | In-place turning ($v_x = 0, \omega_z = 0.5$) | Drift $< 0.05\text{ m}$ per $360^\circ$ turn | Isaac `play.py` / Hardware floor test |
| **Station-Keeping** | Base height at zero velocity | $15.0 \pm 0.8\text{ cm}$ without knee scraping | Isaac `play.py` / Hardware readback |
| **Hardware Safety** | Thigh & Rear-Calf Saturation | **0.0%** (Rear calf $[460, 540]\text{ PWM}$) | `pug_rl_node.py` telemetry |
| **Watchdog Response** | Time to zero command on topic loss | $< 550\text{ ms}$ | Benchtop ROS topic kill test |
