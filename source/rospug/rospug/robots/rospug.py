import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg
from isaaclab.actuators import ImplicitActuatorCfg, ActuatorNetMLPCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

ROSPUG_CONFIG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"/home/chaitanya/robots/pug_v5.usd",
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=100.0,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.18),
        joint_pos={
            # URDF ideal standing pose (0 = straight).
            # Do NOT use hardware neutral_offsets here — those are servo horn misalignments
            # specific to the physical robot. We apply those in pug_rl_node.py.
            ".*_calf": 0.0,
            "lf_thigh": -0.15,
            "rf_thigh": 0.15,
            "lb_thigh": 0.0,
            "rb_thigh": 0.0,
            ".*_joint": 0.0,
        }
    ),
    actuators={
        "leg_acts": ActuatorNetMLPCfg(
            joint_names_expr=[".*_(joint|thigh|calf)"],
            network_file="/home/chaitanya/rospug/actuator_net.pt",
            pos_scale=1.0, 
            vel_scale=1.0, 
            torque_scale=1.0,
            effort_limit=2.94,
            velocity_limit=10.47,  # 0.10s/60° no-load speed from datasheet/Test 7 slew measurement
            saturation_effort=2.94,
            input_order="pos_vel", 
            input_idx=[0],
            armature=0.01, 
            friction=0.05,
        )
    },
)
