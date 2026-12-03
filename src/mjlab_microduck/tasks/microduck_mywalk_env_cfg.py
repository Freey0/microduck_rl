"""My own walking task, built from scratch on the reward side.

What is inherited, what is mine
-------------------------------
INHERITED (do not touch unless you know why) from make_microduck_velocity_env_cfg:
  robot model + BAM servo actuators, domain randomization (CoM, mass, friction,
  armature, pushes, encoder bias, IMU misalignment), observation noise + delays,
  the 61D actor obs layout [48 proprio + twist(3) + head_pose(4) + body_pose(6)],
  command samplers, NaN guard, terminations. These are what make a sim policy
  survive on the real robot (see AGENTS.md "Invariants").

MINE: the whole reward stack (cfg.rewards is rebuilt from an empty dict below),
the reward-weight curriculum, and the PPO runner. That is where a gait is
"designed": the policy will discover whatever motion maximizes this sum.

How to read a run (wandb / tensorboard, Episode_Reward/<term>):
  - positive terms below (track_*, upright, posture, air_time, head) should RISE
  - every penalty term must stay <= 0 (sign check, AGENTS.md)
  - Episode length should climb toward 20 s (= 1000 steps) as it stops falling

Gait "style" knobs are the CONSTANTS right below — change them, re-run the
local smoke test, then train.
"""

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import CurriculumTermCfg, RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg
from mjlab.tasks.velocity import mdp

from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
    NUM_STEPS_PER_ENV,
    make_microduck_velocity_env_cfg,
)
from mjlab_microduck.tasks.symmetry import PpoWithSymmetryCfg

# ---------------------------------------------------------------------------
# Style knobs (the "姿态" of the gait)
# ---------------------------------------------------------------------------
# Command ranges the policy is trained to follow (m/s, m/s, rad/s).
LIN_VEL_X_RANGE = (-0.3, 0.3)
LIN_VEL_Y_RANGE = (-0.2, 0.2)
ANG_VEL_Z_RANGE = (-1.0, 1.0)

# Swing foot target height (m). Robot is ~25 cm tall; 1.5-2.5 cm is realistic.
FOOT_HEIGHT = 0.02
# Desired single-foot air time window (s): shorter = quicker, choppier steps.
AIR_TIME_MIN = 0.12
AIR_TIME_MAX = 0.30

# How tightly legs must stay near HOME pose (std in rad, smaller = stiffer
# posture). "standing" applies at zero command, "walking" when moving.
POSTURE_STD_STANDING = {
    r".*hip_yaw.*": 0.1,
    r".*hip_roll.*": 0.05,
    r".*hip_pitch.*": 0.15,
    r".*knee.*": 0.15,
    r".*ankle.*": 0.1,
}
POSTURE_STD_WALKING = {
    r".*hip_yaw.*": 0.3,
    r".*hip_roll.*": 0.05,
    r".*hip_pitch.*": 0.4,
    r".*knee.*": 0.4,
    r".*ankle.*": 0.25,
}

# Reward weights. Sign convention: these mjlab cost functions return >= 0,
# so penalties get NEGATIVE weights here.
W_TRACK_LIN = 2.0
W_TRACK_ANG = 2.0
W_UPRIGHT = 1.0
W_POSTURE = 1.0
W_AIR_TIME = 3.0
W_HEAD = 1.0
W_FOOT_CLEARANCE = -2.0
W_FOOT_SLIP = -0.1
W_BODY_ANG_VEL = -0.05
W_JOINT_LIMITS = -1.0
W_SELF_COLLISION = -1.0
# action_rate ramps up AFTER the gait exists (AGENTS.md: no attempt-tax early).
ACTION_RATE_STAGES = [  # (iteration, weight)
    (0, -0.05),
    (400, -0.2),
    (800, -0.5),
    (1200, -1.0),
]

# Velocity commands with exact zero (deployment idle state must be trained).
STANDING_FRACTION = 0.1
# Spin-in-place bucket (otherwise ~2% of experience and never learned).
TURN_IN_PLACE_FRACTION = 0.15

_COMMAND_THRESHOLD = 0.01  # below this |cmd|, "standing" logic applies


def make_microduck_mywalk_env_cfg(
    play: bool = False, rough: bool = False
) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_velocity_env_cfg(play=play, rough=rough)

    # --- Commands -----------------------------------------------------------
    twist = cfg.commands["twist"]
    twist.ranges.lin_vel_x = LIN_VEL_X_RANGE
    twist.ranges.lin_vel_y = LIN_VEL_Y_RANGE
    twist.ranges.ang_vel_z = ANG_VEL_Z_RANGE
    twist.rel_standing_envs = STANDING_FRACTION
    twist.rel_turn_in_place_envs = TURN_IN_PLACE_FRACTION
    # Fixed standing fraction instead of the inherited ramp (one less moving part).
    cfg.curriculum.pop("standing_envs", None)

    # --- Rewards: rebuilt from scratch -------------------------------------
    legs = SceneEntityCfg("robot", joint_names=(r"^(?!passive_|.*neck.*|.*head.*).*",))
    trunk = SceneEntityCfg("robot", body_names=("trunk_base",))
    feet = ["left_foot", "right_foot"]

    cfg.rewards = {
        # 1) TASK: follow the commanded velocity (Gaussian on the error).
        "track_lin_vel": RewardTermCfg(
            func=mdp.track_linear_velocity,
            weight=W_TRACK_LIN,
            params={"command_name": "twist", "std": math.sqrt(0.1)},
        ),
        "track_ang_vel": RewardTermCfg(
            func=mdp.track_angular_velocity,
            weight=W_TRACK_ANG,
            params={"command_name": "twist", "std": math.sqrt(0.5)},
        ),
        # 2) STAY UP: trunk z-axis aligned with gravity.
        "upright": RewardTermCfg(
            func=mdp.upright,
            weight=W_UPRIGHT,
            params={"std": math.sqrt(0.1), "asset_cfg": trunk},
        ),
        # 3) POSTURE: legs near HOME, tighter when standing than walking.
        "posture": RewardTermCfg(
            func=mdp.variable_posture,
            weight=W_POSTURE,
            params={
                "asset_cfg": legs,
                "command_name": "twist",
                "std_standing": POSTURE_STD_STANDING,
                "std_walking": POSTURE_STD_WALKING,
                "std_running": POSTURE_STD_WALKING,
                "walking_threshold": _COMMAND_THRESHOLD,
                "running_threshold": 1.5,
            },
        ),
        # 4) GAIT: pay for steps whose air time lands in the window. This is
        #    what turns "shuffle/slide" into actual stepping.
        "air_time": RewardTermCfg(
            func=mdp.feet_air_time,
            weight=W_AIR_TIME,
            params={
                "sensor_name": "feet_ground_contact",
                "threshold_min": AIR_TIME_MIN,
                "threshold_max": AIR_TIME_MAX,
                "command_name": "twist",
                "command_threshold": _COMMAND_THRESHOLD,
            },
        ),
        "foot_clearance": RewardTermCfg(
            func=mdp.feet_clearance,
            weight=W_FOOT_CLEARANCE,
            params={
                "target_height": FOOT_HEIGHT,
                "height_sensor_name": "foot_height_scan",
                "command_name": "twist",
                "command_threshold": _COMMAND_THRESHOLD,
                "asset_cfg": SceneEntityCfg("robot", site_names=feet),
            },
        ),
        "foot_slip": RewardTermCfg(
            func=mdp.feet_slip,
            weight=W_FOOT_SLIP,
            params={
                "sensor_name": "feet_ground_contact",
                "command_name": "twist",
                "command_threshold": _COMMAND_THRESHOLD,
                "asset_cfg": SceneEntityCfg("robot", site_names=feet),
            },
        ),
        # 5) HEAD: the head command slot is part of the shared obs contract;
        #    the runtime expects walking policies to follow it.
        "head_pose_tracking": RewardTermCfg(
            func=microduck_mdp.head_pose_tracking,
            weight=W_HEAD,
            params={"command_name": "head_pose", "std": 0.5},
        ),
        # 6) REGULARIZERS (costs >= 0, negative weights).
        "body_ang_vel": RewardTermCfg(
            func=mdp.body_angular_velocity_penalty,
            weight=W_BODY_ANG_VEL,
            params={"asset_cfg": trunk},
        ),
        "joint_limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=W_JOINT_LIMITS),
        "self_collisions": RewardTermCfg(
            func=mdp.self_collision_cost,
            weight=W_SELF_COLLISION,
            params={"sensor_name": "self_collision"},
        ),
        "action_rate": RewardTermCfg(
            func=mdp.action_rate_l2, weight=ACTION_RATE_STAGES[0][1]
        ),
    }

    # --- Curricula: drop the ones tied to the old reward names -------------
    cfg.curriculum.pop("action_rate_weight", None)
    cfg.curriculum.pop("head_pose_bias_weight", None)
    cfg.curriculum["action_rate_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "action_rate",
            "weight_stages": [
                {"step": it * NUM_STEPS_PER_ENV, "weight": w}
                for it, w in ACTION_RATE_STAGES
            ],
        },
    )
    return cfg


MicroduckMyWalkRlCfg = RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
        hidden_dims=(512, 256, 128),
        activation="elu",
        obs_normalization=True,  # baked into the ONNX by scripts/export.py
        distribution_cfg={
            "class_name": "GaussianDistribution",
            "init_std": 1.0,
            "std_type": "scalar",
        },
    ),
    critic=RslRlModelCfg(
        hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True
    ),
    algorithm=PpoWithSymmetryCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        symmetry_cfg=None,
    ),
    wandb_project="mjlab_microduck",
    experiment_name="mywalk",
    run_name="mywalk",
    save_interval=250,
    num_steps_per_env=NUM_STEPS_PER_ENV,
    max_iterations=3000,
)
