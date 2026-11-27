# ActuatorNet Training Dataset & Hardware Characterization

Data and training code used to bridge physical Hiwonder **HTS-30HS** serial-servo dynamics into NVIDIA Isaac Lab via `ActuatorNetMLPCfg` (`actuator_net.pt`).

---

## 1. Files in This Directory

| File | Description |
| :--- | :--- |
| `actuator_dataset_merged_corrected.json` | Sign-aligned hardware `(q_des, q_act, dq_act)` trajectory dataset across 12 joints |
| `trot_dataset.json` | Hardware joint telemetry logged during physical trotting trials |
| `walk_dataset.json` | Hardware joint telemetry logged during physical walking trials |
| `fix_merged.py` | Utility script used to reconcile sign conventions and neutral offsets across hardware captures |

---

## 2. Empirical Hardware Characterization Summary

Measured directly on the 1.65 kg Hiwonder ROSpug (Jetson Nano + STM32 `/dev/rrc` + 12× HTS-30HS @ 12 V nominal):

| Property | Measured Value | Modeling / Sim-to-Real Role |
| :--- | :--- | :--- |
| **Stall Torque & Speed** | `2.94 N·m` @ 12 V, `10.47 rad/s` no-load | Clamps `effort_limit` and `velocity_limit` in `ROSPUG_CONFIG` |
| **Closed-Loop Bandwidth** | `5.5 Hz` (`-3 dB` Bode); `~58°` lag @ 2 Hz | Constrains CPG step frequency and thigh swing amplitude |
| **STM32 Single-Servo Poll RTT** | `20.00 ± 0.95 ms/joint` (`~241 ms` per 12-servo sweep) | Prevents 20 Hz closed-loop readback; motivates open-loop software observers |
| **Step 0 Latency Law (`N=480`)** | 50% rise time $t_{50}(D) = 58.95\text{ ms} + 0.350 D$ (`±1.2 ms` across calves, thighs, hips) | Grounds discrete `50 ms` (1-step @ 20 Hz) plant transport delay |
| **Standing Load Effect** | Unchanged onset ($p=0.892$), `+27.7 ms` 50% rise time ($p=0.015$, excl. 9 stalls) | Explains slower stance/lift completion under chassis weight |
| **Four-Bar Linkage Play** | `3°–5°` upward vs. downward sweep separation (`0.087 rad` max) | Dominates sub-degree differences among calibrated observer models |
| **Standing Sweep Telemetry** | `7,200` steps across 12 joints (loaded/sagged voltage) | Empirical data source for torque-proxy supervised ActuatorNet training |

---

## 3. Training `actuator_net.pt`

[`../train_actuator_net.py`](../train_actuator_net.py) trains a **3-hidden-layer MLP** (`64` units per layer, `Softsign` activations, matching Dowdy & Chagas Vaz 2025/2026) mapping `[q_err, dq_act]` $\to$ `tau_proxy = clip(kp * q_err - kd * dq_act, -2.94, 2.94)` (`kp = 9.0, kd = 0.8`), with an 80/20 train-validation split, Adam optimizer, and TorchScript tracing for Isaac Lab compatibility:

```bash
python3 train_actuator_net.py \
  --data Actuator_net_training_dataset/actuator_dataset_merged_corrected.json \
  --epochs 200 \
  --batch_size 512 \
  --lr 3e-4 \
  --save_path actuator_net.pt
```

The resulting `actuator_net.pt` is loaded by `ActuatorNetMLPCfg` in [`source/rospug/rospug/robots/rospug.py`](../source/rospug/rospug/robots/rospug.py) with `armature = 0.01`, `friction = 0.05`.

