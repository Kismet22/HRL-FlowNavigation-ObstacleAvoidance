import gym
import csv
import pandas as pd
import os
import argparse
import atexit
import torch
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from termcolor import colored
import time
import math
import itertools
import pickle
import h5py

import my_ppo_net_1
from my_ppo_net_1 import Classic_PPO
from PIDcontroller import LowLevelState6PIDController
from repo_paths import resolve_existing_path, resolve_model_path, resolve_models_root


from env_new.env_hierarchical_navigation import HierarchicalNavigationEnv
from env_new.env_legacy_experiment_navigation import LegacyExperimentNavigationEnv
from env_new.env_benchmark_navigation import BenchmarkNavigationEnv
from env_new.env_e2e_navigation import EndToEndNavigationEnv

save_dir = './SuccessTest'
save_dir_1 = './model_output'


def register_env_cleanup(env):
    def _cleanup():
        try:
            env.close()
        except Exception:
            pass

    atexit.register(_cleanup)
    return _cleanup


####### HRL Subgoal #######
def compute_subgoal_forward(pos, angle, r):
    x, y = pos[0], pos[1]
    angle_1 = angle.item() + np.pi/2
    dx = r * np.cos(angle_1)
    dy = r * np.sin(angle_1)
    return x + dx, y + dy

def compute_subgoal(pos, angle, r):
    x, y = pos[0], pos[1]
    angle_1 = angle.item()
    dx = r * np.cos(angle_1)
    dy = r * np.sin(angle_1)
    return x + dx, y + dy
############################


PID_OVERRIDE_FIELDS = [
    "kp_vel",
    "ki_vel",
    "kd_vel",
    "kp_yaw",
    "ki_yaw",
    "kd_yaw",
]


def normalize_pid_overrides(pid_overrides=None, **kwargs):
    normalized = {}
    if pid_overrides is not None:
        normalized.update({key: value for key, value in pid_overrides.items() if value is not None})
    normalized.update({key: value for key, value in kwargs.items() if value is not None})
    return normalized


def build_low_level_state6_pid_controller(env, desired_speed=6.0, pid_overrides=None):
    sample_time = float(getattr(env, "dt", 0.075)) * float(getattr(env, "action_interval", 1))
    max_acc = float(env.lc_high[0]) if hasattr(env, "lc_high") else 15.0
    max_yaw_acc = float(env.lc_high[2]) if hasattr(env, "lc_high") and len(env.lc_high) >= 3 else 5.0
    pid_attr_map = {
        "kp_vel": "KP_vel",
        "ki_vel": "KI_vel",
        "kd_vel": "KD_vel",
        "kp_yaw": "KP_yaw",
        "ki_yaw": "KI_yaw",
        "kd_yaw": "KD_yaw",
    }
    controller = LowLevelState6PIDController(
        sample_time=sample_time,
        desired_speed=desired_speed,
        max_acc=max_acc,
        max_yaw_acc=max_yaw_acc,
        limit_mode="component",
        # Conservative local-target tracking: move toward the low-level target point while keeping body heading stable.
        align_heading=False,
        stabilize_heading=True,
        yaw_tracking_mode="heading_reference",
    )
    for key, value in normalize_pid_overrides(pid_overrides).items():
        attr_name = pid_attr_map.get(key, key)
        if not hasattr(controller, attr_name):
            raise ValueError(f"Unsupported PID override: {key}")
        setattr(controller, attr_name, float(value))
    return controller


def select_low_level_action(
    env,
    low_level_mode,
    low_state,
    desired_direction=None,
    ppo_agent_lc=None,
    pid_controller=None,
    desired_speed=None,
):
    if low_level_mode == "pid_direction":
        if pid_controller is None:
            raise ValueError("pid_controller is required when low_level_mode='pid_direction'.")
        low_action = pid_controller.control_from_low_state(
            low_state=low_state,
            desired_direction=desired_direction,
            desired_speed=desired_speed,
        )
    elif low_level_mode == "rl":
        if ppo_agent_lc is None:
            raise ValueError("ppo_agent_lc is required when low_level_mode='rl'.")
        low_action = ppo_agent_lc.select_action(low_state)
    else:
        raise ValueError(f"Unsupported low_level_mode: {low_level_mode}")

    return env.clip_action(low_action)


PID_FILENAME_FIELDS = [
    ("spd", "desired_speed"),
    ("kpv", "kp_vel"),
    ("kiv", "ki_vel"),
    ("kdv", "kd_vel"),
    ("kpy", "kp_yaw"),
    ("kiy", "ki_yaw"),
    ("kdy", "kd_yaw"),
    ("mhr", "max_heading_rate"),
    ("hfg", "heading_follow_gain"),
    ("heil", "heading_error_integral_limit"),
    ("sdb", "spin_rate_deadband"),
    ("msd", "min_speed_for_direction"),
    ("st", "sample_time"),
    ("ma", "max_acc"),
    ("mya", "max_yaw_acc"),
    ("lm", "limit_mode"),
    ("ah", "align_heading"),
    ("sh", "stabilize_heading"),
    ("ytm", "yaw_tracking_mode"),
]

PID_CSV_FIELDS = [
    ("PID_Config_Tag", "config_tag"),
    ("PID_Desired_Speed", "desired_speed"),
    ("PID_KP_Vel", "kp_vel"),
    ("PID_KI_Vel", "ki_vel"),
    ("PID_KD_Vel", "kd_vel"),
    ("PID_KP_Yaw", "kp_yaw"),
    ("PID_KI_Yaw", "ki_yaw"),
    ("PID_KD_Yaw", "kd_yaw"),
    ("PID_Max_Heading_Rate", "max_heading_rate"),
    ("PID_Heading_Follow_Gain", "heading_follow_gain"),
    ("PID_Heading_Error_Integral_Limit", "heading_error_integral_limit"),
    ("PID_Spin_Rate_Deadband", "spin_rate_deadband"),
    ("PID_Min_Speed_For_Direction", "min_speed_for_direction"),
    ("PID_Sample_Time", "sample_time"),
    ("PID_Max_Acc", "max_acc"),
    ("PID_Max_Yaw_Acc", "max_yaw_acc"),
    ("PID_Limit_Mode", "limit_mode"),
    ("PID_Align_Heading", "align_heading"),
    ("PID_Stabilize_Heading", "stabilize_heading"),
    ("PID_Yaw_Tracking_Mode", "yaw_tracking_mode"),
]


def format_filename_token(value):
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, (int, float, np.integer, np.floating)):
        return f"{float(value):g}".replace("-", "m").replace(".", "p")
    return str(value).replace("-", "m").replace(".", "p").replace("/", "_").replace(" ", "")


def format_cylinder_diameter_tag(cylinder_diameter):
    value = float(cylinder_diameter)
    if abs(value - round(value)) < 1e-6:
        return str(int(round(value)))
    return f"{value:g}"


def format_agent_major_axis_tag(agent_major_axis):
    return format_cylinder_diameter_tag(agent_major_axis)


def should_use_joint_d8_geometry_bundle(
    cylinder_diameter=None,
    flow_reference_diameter=None,
    agent_major_axis=None,
    reynolds_number=None,
):
    if (
        cylinder_diameter is None
        or flow_reference_diameter is None
        or agent_major_axis is None
        or reynolds_number is None
    ):
        return False

    return (
        abs(float(cylinder_diameter) - 8.0) < 1e-6
        and abs(float(flow_reference_diameter) - 8.0) < 1e-6
        and abs(float(agent_major_axis) - 8.0) < 1e-6
        and int(reynolds_number) == 250
    )


def get_joint_experiment_dir(
    agent_major_axis=8.0,
    cylinder_diameter=None,
    flow_reference_diameter=None,
    reynolds_number=None,
):
    if should_use_joint_d8_geometry_bundle(
        cylinder_diameter=cylinder_diameter,
        flow_reference_diameter=flow_reference_diameter,
        agent_major_axis=agent_major_axis,
        reynolds_number=reynolds_number,
    ):
        models_root = resolve_models_root(required=False) or os.path.join(".", "models")
        geometry_specific_dir = os.path.join(models_root, "extra_exp_1_1_a8_d8")
        if os.path.isdir(geometry_specific_dir):
            return geometry_specific_dir

    axis_tag = format_agent_major_axis_tag(agent_major_axis)
    models_root = resolve_models_root(required=False) or os.path.join(".", "models")
    return os.path.join(models_root, f"extra_exp_1_1_a{axis_tag}")


def get_joint_model_path(
    subgoal_radius,
    model_id,
    level,
    agent_major_axis=8.0,
    cylinder_diameter=None,
    flow_reference_diameter=None,
    reynolds_number=None,
):
    return os.path.join(
        get_joint_experiment_dir(
            agent_major_axis=agent_major_axis,
            cylinder_diameter=cylinder_diameter,
            flow_reference_diameter=flow_reference_diameter,
            reynolds_number=reynolds_number,
        ),
        f"r={subgoal_radius}",
        level,
        f"{model_id}.pth",
    )


def build_pid_run_filename_suffix(low_level_mode, pid_target_speed=6.0, pid_overrides=None):
    if low_level_mode != "pid_direction":
        return "_llrl"

    short_key_map = {
        "kp_vel": "kpv",
        "ki_vel": "kiv",
        "kd_vel": "kdv",
        "kp_yaw": "kpy",
        "ki_yaw": "kiy",
        "kd_yaw": "kdy",
    }
    normalized_overrides = normalize_pid_overrides(pid_overrides)
    parts = ["llpid", f"spd{format_filename_token(pid_target_speed)}"]
    for key in PID_OVERRIDE_FIELDS:
        value = normalized_overrides.get(key)
        if value is not None:
            parts.append(f"{short_key_map[key]}{format_filename_token(value)}")
    return "_" + "_".join(parts)


def build_success_rate_output_stem(
    control_mode,
    task_mode,
    random_seed,
    model_id,
    test_re,
    test_u_inf,
    low_level_mode,
    pid_target_speed,
    pid_overrides,
    pid_navigation_eval,
    subgoal_radius,
    max_ll_steps,
    lc_id,
    center_mode,
    geometry_filename_suffix="",
    joint_high_variant="high",
):
    parts = [
        control_mode.lower(),
        task_mode.lower(),
        f"s{random_seed}",
        f"m{format_filename_token(model_id)}",
        f"re{int(test_re)}",
        f"u{format_filename_token(test_u_inf)}",
    ]
    if pid_navigation_eval:
        parts.append(f"pidnav_r{format_filename_token(subgoal_radius)}_T{int(max_ll_steps)}")
    else:
        parts.append(f"tr_r{format_filename_token(subgoal_radius)}_lc{lc_id}")
    if joint_high_variant != "high":
        parts.append(f"h{joint_high_variant}")
    if center_mode:
        parts.append("center")

    output_stem = "_".join(parts)
    output_stem += geometry_filename_suffix
    output_stem += build_pid_run_filename_suffix(
        low_level_mode=low_level_mode,
        pid_target_speed=pid_target_speed,
        pid_overrides=pid_overrides,
    )
    return output_stem


def build_pid_config_details(pid_controller):
    if pid_controller is None:
        return "", {}

    if hasattr(pid_controller, "get_config"):
        pid_config = dict(pid_controller.get_config())
    else:
        pid_config = {}

    tag_parts = [
        f"{short_key}_{format_filename_token(pid_config[config_key])}"
        for short_key, config_key in PID_FILENAME_FIELDS
        if config_key in pid_config
    ]
    config_tag = "pid_" + "_".join(tag_parts)
    pid_config["config_tag"] = config_tag
    return f"_ll_{config_tag}", pid_config


def build_pid_csv_metadata(pid_config):
    if not pid_config:
        return [], []

    header = [column_name for column_name, _ in PID_CSV_FIELDS]
    row = []
    for _, config_key in PID_CSV_FIELDS:
        value = pid_config.get(config_key, "")
        if isinstance(value, bool):
            value = int(value)
        row.append(value)
    return header, row


def resolve_pid_navigation_model_path(
    control_mode,
    task_mode,
    low_level_mode,
    pid_kd_yaw=None,
    explicit_path=None,
):
    if explicit_path is not None:
        return resolve_existing_path(explicit_path)

    if control_mode == "JOINT" and task_mode == "free" and low_level_mode == "pid_direction":
        if pid_kd_yaw is None:
            raise ValueError(
                "JOINT + free + pid_direction requires --pid-kd-yaw so the matching "
                "navigation model can be selected from models/extra_exp_pid."
            )
        return resolve_model_path(
            os.path.join(".", "models", "extra_exp_pid", f"pid_{float(pid_kd_yaw):g}.pth")
        )

    return None


def build_default_tracking_trajectories():
    def generate_figure8_from_fixed_point(fixed_point=(180, 64), a=50, b=20, n_points=250):
        t = np.linspace(0, 2 * np.pi, n_points)
        x = a * np.sin(t)
        y = b * np.sin(2 * t)
        traj = np.vstack((x, y)).T
        traj += np.array(fixed_point)
        return traj

    def generate_circle_starting_at_point(start_point=(180, 64), radius=32, n_points=250):
        t = np.linspace(0, 2 * np.pi, n_points)
        x = radius * np.cos(t)
        y = radius * np.sin(t)
        traj = np.vstack((x, y)).T
        traj -= traj[0]
        traj += np.array(start_point)
        return traj

    def generate_ellipse_starting_at_right(start_point=(240, 64), a=40, b=20, n_points=250):
        t = np.linspace(0, 2 * np.pi, n_points)
        x = a * np.cos(t)
        y = b * np.sin(t)
        traj = np.vstack((x, y)).T
        traj += np.array(start_point) - traj[0]
        return traj

    def generate_two_half_circles_fixed(n_points_per_half=125):
        center1 = np.array([210, 64])
        radius1 = 30
        theta1 = np.linspace(0, -np.pi, n_points_per_half)
        x1 = center1[0] + radius1 * np.cos(theta1)
        y1 = center1[1] + radius1 * np.sin(theta1)

        center2 = np.array([150, 64])
        radius2 = 30
        theta2 = np.linspace(0, np.pi, n_points_per_half)
        x2 = center2[0] + radius2 * np.cos(theta2)
        y2 = center2[1] + radius2 * np.sin(theta2)

        return np.vstack((np.column_stack((x1, y1)), np.column_stack((x2, y2))))

    return [
        ("figure8_a50_b20_start_180_64", generate_figure8_from_fixed_point(fixed_point=(180, 64), a=50, b=20, n_points=250)),
        ("circle_r32_start_180_64", generate_circle_starting_at_point(start_point=(180, 64), radius=32, n_points=250)),
        ("ellipse_a40_b20_start_240_64", generate_ellipse_starting_at_right(start_point=(240, 64), a=40, b=20, n_points=250)),
    ]

####### Read Point #######
def read_and_check(file_path):
    """ read .csv flie,convert to numpy array """
    if not os.path.exists(file_path):
        print(f"File {file_path} Not Exist!")
        return None, 0
    try:
        df = pd.read_csv(file_path)
        df_numpy = df.to_numpy()
        _length = df.shape[0]
        return df_numpy, _length
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
        return None, 0
############################

########################### Mode 0: Single Navigation Rollout ###########################
def test(control_mode="HRL", _id_in=1, TASK_MODE="avoid", low_level_mode="rl", pid_target_speed=6.0, pid_kp_vel=None, pid_ki_vel=None, pid_kd_vel=None, pid_kp_yaw=None, pid_ki_yaw=None, pid_kd_yaw=None, direct_target=False, cylinder_diameter=None, flow_reference_diameter=None, agent_major_axis=None, test_re=500):
    """Mode 0: run one navigation rollout for HRL/HEADING/JOINT controllers."""
    print("============================================================================================")
    if cylinder_diameter is not None:
        cylinder_diameter = float(cylinder_diameter)
        if cylinder_diameter <= 0.0:
            raise ValueError(f"cylinder_diameter must be positive, got {cylinder_diameter}")
    if flow_reference_diameter is not None:
        flow_reference_diameter = float(flow_reference_diameter)
        if flow_reference_diameter <= 0.0:
            raise ValueError(f"flow_reference_diameter must be positive, got {flow_reference_diameter}")
    if agent_major_axis is not None:
        agent_major_axis = float(agent_major_axis)
        if agent_major_axis <= 0.0:
            raise ValueError(f"agent_major_axis must be positive, got {agent_major_axis}")
    test_re = int(test_re)
    if test_re <= 0:
        raise ValueError(f"test_re must be positive, got {test_re}")
    if cylinder_diameter is not None and flow_reference_diameter is None:
        flow_reference_diameter = 16.0
    if agent_major_axis is not None and flow_reference_diameter is None:
        flow_reference_diameter = 16.0
    effective_cylinder_diameter = 16.0 if cylinder_diameter is None else cylinder_diameter
    effective_agent_major_axis = 8.0 if agent_major_axis is None else agent_major_axis
    use_variable_cylinder_env = (
        cylinder_diameter is not None
        or flow_reference_diameter is not None
        or agent_major_axis is not None
    )
    print(
        f"[TEST MODE] control_mode={control_mode}, TASK_MODE={TASK_MODE}, "
        f"low_level_mode={low_level_mode}, seed={_id_in}, direct_target={direct_target}, "
        f"re={test_re}, "
        f"cylinder_diameter={effective_cylinder_diameter}, "
        f"flow_reference_diameter={effective_cylinder_diameter if flow_reference_diameter is None else flow_reference_diameter}, "
        f"agent_major_axis={effective_agent_major_axis}"
    )
    pid_overrides = normalize_pid_overrides(
        kp_vel=pid_kp_vel,
        ki_vel=pid_ki_vel,
        kd_vel=pid_kd_vel,
        kp_yaw=pid_kp_yaw,
        ki_yaw=pid_ki_yaw,
        kd_yaw=pid_kd_yaw,
    )

    ################ Lilypad Settings ################
    parser_1 = argparse.ArgumentParser()
    args_1, unknown = parser_1.parse_known_args()
    args_1.action_interval = 10
    #################################################

    ################ RL Hyperparameters ################
    has_continuous_action_space = True
    K_epochs = 40
    eps_clip = 0.2
    gamma = 0.99
    lr_actor = 0.0001
    lr_critic = 0.0002
    action_std_4_test = 0.04
    #################################################

    ################ Env Settings ################
    true_random = True
    random_seed = 0 if true_random else _id_in
    _is_head = False
    max_ll_steps = 5
    #################################################

    ##################################################### Task Selection #####################################################
    flow_seed = _id_in
    test_mode = True
    theta_mode = False
    _is_normalize = True
    _is_near = False
    _fov = np.pi
    switch_mode = False

    # --- Task mode switch ---
    switch_range = 8
    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if TASK_MODE == "avoid":
        _is_avoid = True
        random_range = 32
        max_steps = 600
        _start = np.array([220.0, 64.0])
        _target = np.array([64.0, 64.0])
        video_dir = os.path.join("./EXP_Obstacle", run_timestamp, "video_frames")
        ppo_path_1 = f'./models/exp/lc_dim6.pth'
    elif TASK_MODE == "free":
        _is_avoid = False
        random_range = 32
        max_steps = 600
        _start = np.array([240.0, 64.0])
        _target = np.array([160.0, 64.0])
        video_dir = os.path.join("./EXP_Free", run_timestamp, "video_frames")
    else:
        raise ValueError(f"Unknown TASK_MODE: {TASK_MODE}")

    max_ep_len = max_steps + 20
    force_range = 15.0
    force_clip = 15.0

    lc_id = 1
    base_subgoal_radius = 2 if TASK_MODE == "avoid" else 8
    ################ Model Paths ################
    # state_dim_mode = 8
    # _model_id = 1
    # ppo_path = f'./models/exp/easy_high/dim{state_dim_mode}_compare/{_model_id}.pth'
    # r_test = 2
    # new_obs8 = True

    state_dim_mode = 10
    _model_id = 1
    ppo_path = f'./models/exp/hrl/avoid/dim{state_dim_mode}/a15+fov180_{_model_id}.pth'
    # new_obs8 = False
    # r_test = 2

    # state_dim_mode = 6
    # ppo_path = get_joint_model_path(base_subgoal_radius, lc_id, "high", effective_agent_major_axis)
    # model_id = 9212 # 9210 - 9214
    # ppo_path = f"./models/exp/hrl/joint/dim{state_dim_mode}/{model_id}.pth"
    r_test = base_subgoal_radius
    max_ll_steps = 5 if TASK_MODE == "avoid" else base_subgoal_radius
    new_obs8 = False
    # _model_id = 0
    # ppo_path = f'./models/exp/hrl/joint/dim{state_dim_mode}/{_model_id}.pth'
    # _model_id = 5
    # ppo_path = f'./models/exp/hrl/free/dim{state_dim_mode}_switch/{_model_id}.pth'
    # r_test = 5

    if control_mode == "HEADING":
        r_test = 2
        max_ll_steps = 1

    lc_state_dim = 6
    # if TASK_MODE == "avoid":
    #     ppo_path_1 = f'./models/exp/lc_dim6.pth'
    # else:
    #     ppo_path_1 = f"./models/exp/lc/dim{lc_state_dim}/{_model_id}.pth"
    # ppo_path_1 = f'./models/exp/lc_dim6.pth'
    # video_dir = "./EXP_HRL/video_frames"

    ppo_path_1 = get_joint_model_path(
        base_subgoal_radius,
        lc_id,
        "low",
        effective_agent_major_axis,
    )


    ################ Environment ################
    if not use_variable_cylinder_env:
        env = LegacyExperimentNavigationEnv(
            args_1,
            max_step=max_steps,
            start_center=_start,
            target_center=_target,
            start_position=None,
            target_position=None,
            _include_flow=True,
            _use_new_obs8=new_obs8,
            _plot_flow=True,
            _proccess_flow=False,
            _random_range=random_range,
            _init_flow_num=flow_seed,
            _pos_normalize=_is_normalize,
            _is_test=test_mode,
            _state_dim=state_dim_mode,
            _is_random=true_random,
            _set_random=random_seed,
            _switch_range=switch_range,
            u_range=force_range,
            v_range=force_range,
            _forward_only=_is_head,
            _obstacle_avoid=_is_avoid,
            _theta_mode=theta_mode,
            _is_switch=switch_mode,
            u_clip=force_clip,
            v_clip=force_clip,
            _test_info=False,
            video_dir=video_dir,
            _near_mode=_is_near,
            _fov=_fov,
            _plot_task="navigation",
        )
    else:
        env = HierarchicalNavigationEnv(
            args_1,
            max_step=max_steps,
            start_center=_start,
            target_center=_target,
            start_position=None,
            target_position=None,
            _include_flow=True,
            _plot_flow=True,
            _proccess_flow=False,
            _random_range=random_range,
            _init_flow_num=flow_seed,
            _pos_normalize=_is_normalize,
            _is_test=test_mode,
            _state_dim=state_dim_mode,
            _is_random=true_random,
            _set_random=random_seed,
            _switch_range=switch_range,
            u_range=force_range,
            v_range=force_range,
            _forward_only=_is_head,
            _obstacle_avoid=_is_avoid,
            _theta_mode=theta_mode,
            _is_switch=switch_mode,
            u_clip=force_clip,
            v_clip=force_clip,
            _test_info=False,
            video_dir=video_dir,
            _near_mode=_is_near,
            _fov=_fov,
            _server_sketch_dir="PinballCFD_server_new",
            _use_cylinder_specific_init_dirs=True,
            _cylinder_diameter=effective_cylinder_diameter,
            _flow_reference_diameter=flow_reference_diameter,
            _agent_major_axis=effective_agent_major_axis,
        )
    cleanup_env = register_env_cleanup(env)

    ################ PPO Agents ################
    ppo_agent = None
    if not direct_target:
        ppo_agent = Classic_PPO(env.observation_space.shape[0], env.action_space.shape[0], lr_actor, lr_critic, gamma, K_epochs, eps_clip, has_continuous_action_space,
            action_std_init=action_std_4_test, continuous_action_output_scale=(env.action_space.high - env.action_space.low) / 2.0, continuous_action_output_bias=(env.action_space.high + env.action_space.low) / 2.0)
        ppo_agent.load_full(ppo_path)
        ppo_agent.set_eval_mode(True)

    ppo_agent_lc = None
    pid_controller = None
    if low_level_mode == "rl":
        ppo_agent_lc = Classic_PPO(lc_state_dim, env.lc_action_space.shape[0], lr_actor, lr_critic, gamma, K_epochs, eps_clip, has_continuous_action_space,
            action_std_init=action_std_4_test, continuous_action_output_scale=(env.lc_action_space.high - env.lc_action_space.low) / 2.0, continuous_action_output_bias=(env.lc_action_space.high + env.lc_action_space.low) / 2.0)
        ppo_agent_lc.load_full(ppo_path_1)
        ppo_agent_lc.set_eval_mode(True)
    elif low_level_mode == "pid_direction":
        pid_controller = build_low_level_state6_pid_controller(
            env,
            desired_speed=pid_target_speed,
            pid_overrides=pid_overrides,
        )
    else:
        raise ValueError(f"Unsupported low_level_mode: {low_level_mode}")

    ################ Test Initialization ################
    # x_start = 173
    # y_start = 81
    # x_target = 19.3
    # y_target = 33.3
    # x_start = 232.68
    # y_start = 56.88
    # x_target = 74.37
    # y_target = 53.06
    # x_target = 180.0
    # y_target = 64.0
    _extra_obs = False
    # _extra_obs = True

    # _start_position_init = np.array([x_start, y_start])
    # _target_position_init = np.array([x_target, y_target])
    _start_position_init = None
    _target_position_init = None
    if not use_variable_cylinder_env:
        state, info = env.reset(
            _start_position_init=_start_position_init,
            _target_position_init=_target_position_init,
            _add_virtual_cylinders=_extra_obs,
            _custom_cylinders=[(160, 64), (160, 108), (160, 16)],
        )
    else:
        state, info = env.reset(
            _start_position_init=_start_position_init,
            _target_position_init=_target_position_init,
            _Re=test_re,
            _cylinder_diameter=effective_cylinder_diameter,
            _flow_reference_diameter=flow_reference_diameter,
            _agent_major_axis=effective_agent_major_axis,
        )
    # state, info = env.reset()
    state_14 = env.state_14
    agent_position = env.agent_pos
    target_position = env.target_position
    if pid_controller is not None:
        pid_controller.reset()

    print("position_reset:", agent_position)

    record_high_states = []
    record_positions = []

    t = 0
    hl_time_step = 0
    done = False

    ################ Main Episode Loop ################
    while not done and t < max_ep_len:
        high_state = state

        # Record states for analysis
        record_high_states.append(high_state.copy())
        record_positions.append(agent_position.copy())

        # ================= High-Level Decision =================
        if direct_target:
            lc_target_x, lc_target_y = target_position
            env.set_lc_target([lc_target_x, lc_target_y])
            print(colored("=== DIRECT TARGET mode: using final target as low-level target ===", "blue"))
            print(f"=== Direct target: ({lc_target_x:.2f}, {lc_target_y:.2f}) ===")
        else:
            use_fallback = env.d_2_target < switch_range

            if control_mode == "HEADING":
                vec_to_target = target_position - agent_position
                angle_to_use = np.arctan2(vec_to_target[1], vec_to_target[0])
                r = min(r_test, np.linalg.norm(vec_to_target))
                print(colored("=== HEADING mode: reactive replanning ===", "blue"))

            else:
                if use_fallback:
                    vec_to_target = target_position - agent_position
                    angle_to_use = np.arctan2(vec_to_target[1], vec_to_target[0])
                    r = np.linalg.norm(vec_to_target)
                    print(colored(
                        f"=== Fallback to target mode | d2target = {env.d_2_target:.2f} ===",
                        "yellow"
                    ))
                else:
                    high_action = ppo_agent.select_action(high_state)
                    high_action = np.clip(high_action, env.low, env.high)
                    hl_time_step += 1
                    print(colored(
                        f"=== High Level Step {hl_time_step}, Action: {high_action} ===",
                        "blue"
                    ))

                    if not theta_mode:
                        vec = high_action / (np.linalg.norm(high_action) + 1e-6)
                        angle_to_use = np.arctan2(vec[1], vec[0])
                    else:
                        angle_to_use = high_action

                    r = r_test

            # ================= Subgoal Computation =================
            lc_target_x, lc_target_y = compute_subgoal(
                pos=agent_position,
                angle=angle_to_use,
                r=r
            )
            env.set_lc_target([lc_target_x, lc_target_y])

            print(
                f"=== Subgoal: ({lc_target_x:.2f}, {lc_target_y:.2f}) | "
                f"Angle used: {angle_to_use:.2f} ==="
            )

        # ================= Low-Level Control Loop =================
        ll_step = 0
        done_lc = False

        while ll_step < max_ll_steps:
            agent_angle_old = env.angle

            low_state = state_14.copy()
            low_state[3] = lc_target_x - agent_position[0]
            low_state[4] = lc_target_y - agent_position[1]
            low_state = low_state[:6]

            desired_speed = min(pid_target_speed, max(0.0, float(np.linalg.norm(low_state[3:5]))))
            low_action = select_low_level_action(
                env=env,
                low_level_mode=low_level_mode,
                low_state=low_state,
                ppo_agent_lc=ppo_agent_lc,
                pid_controller=pid_controller,
                desired_speed=desired_speed,
            )
            cliped_low_action = low_action

            print(f"=== Low Level Step {t}, Action: {low_action}")
            print(f"===               -> Clip_Action: {cliped_low_action} ===")

            state, reward, terminated, truncated, info = env.step(low_action)
            done = terminated or truncated

            agent_position = env.agent_pos
            state_14 = env.state_14

            dist_to_subgoal = np.linalg.norm(
                agent_position - np.array([lc_target_x, lc_target_y])
            )

            if dist_to_subgoal < 1.0 or done or ll_step + 1 >= max_ll_steps:
                done_lc = True

            t += 1
            ll_step += 1

            if done_lc:
                if ppo_agent_lc is not None:
                    ppo_agent_lc.buffer.clear()
                break

        if ppo_agent is not None:
            ppo_agent.buffer.clear()

    ################ Cleanup ################
    env.close()
    try:
        atexit.unregister(cleanup_env)
    except Exception:
        pass
    print("Total_Steps:", t)

    ################ Save Records ################
    save_dir = "./Experiment/Single_test/"
    os.makedirs(save_dir, exist_ok=True)

    record_high_states = np.array(record_high_states)
    record_positions = np.array(record_positions)

    np.save(
        os.path.join(save_dir, f"record_high_states_dim_{state_dim_mode}.npy"),
        record_high_states
    )
    np.save(
        os.path.join(save_dir, f"record_positions_dim_{state_dim_mode}.npy"),
        record_positions
    )

    print(f"Saved: {save_dir}record_high_states_dim_{state_dim_mode}.npy")
    print(f"Saved: {save_dir}record_positions_dim_{state_dim_mode}.npy")
###########################

########################### Mode 2: Navigation Success Rate ###########################
def success_rate_test(control_mode="HRL", _id_in=1, TASK_MODE="avoid", _u_inf=1.0, low_level_mode="rl", pid_target_speed=6.0, pid_kp_vel=None, pid_ki_vel=None, pid_kd_vel=None, pid_kp_yaw=None, pid_ki_yaw=None, pid_kd_yaw=None, save_traj=False, high_model_path=None, cylinder_diameter=None, flow_reference_diameter=None, agent_major_axis=None, joint_high_variant="high", test_re=500):
    """
    Mode 2: batch success-rate evaluation for hierarchical navigation policies.

    control_mode: "HRL" | "HEADING" | "JOINT"
    TASK_MODE: "avoid" | "free"
    """
    assert control_mode in ["HRL", "HEADING", "JOINT"]
    assert TASK_MODE in ["avoid", "free"]

    if cylinder_diameter is not None:
        cylinder_diameter = float(cylinder_diameter)
        if cylinder_diameter <= 0.0:
            raise ValueError(f"cylinder_diameter must be positive, got {cylinder_diameter}")
    if flow_reference_diameter is not None:
        flow_reference_diameter = float(flow_reference_diameter)
        if flow_reference_diameter <= 0.0:
            raise ValueError(f"flow_reference_diameter must be positive, got {flow_reference_diameter}")
    if agent_major_axis is not None:
        agent_major_axis = float(agent_major_axis)
        if agent_major_axis <= 0.0:
            raise ValueError(f"agent_major_axis must be positive, got {agent_major_axis}")
    test_re = int(test_re)
    if test_re <= 0:
        raise ValueError(f"test_re must be positive, got {test_re}")
    if cylinder_diameter is not None and flow_reference_diameter is None:
        flow_reference_diameter = 16.0
    if agent_major_axis is not None and flow_reference_diameter is None:
        flow_reference_diameter = 16.0

    effective_cylinder_diameter = 16.0 if cylinder_diameter is None else cylinder_diameter
    effective_flow_reference_diameter = (
        effective_cylinder_diameter if flow_reference_diameter is None else flow_reference_diameter
    )
    effective_agent_major_axis = 8.0 if agent_major_axis is None else agent_major_axis
    use_geometry_scaled_flow = (
        cylinder_diameter is not None
        or flow_reference_diameter is not None
        or agent_major_axis is not None
    )

    print("============================================================================================")
    print(
        f"==== Control Mode: {control_mode} | Task Mode: {TASK_MODE} | "
        f"Low Level: {low_level_mode} | Cylinder D: {effective_cylinder_diameter:g} | "
        f"Flow Ref D: {effective_flow_reference_diameter:g} | "
        f"Re: {test_re} | "
        f"Agent A: {effective_agent_major_axis:g} | "
        f"Joint High Variant: {joint_high_variant} ===="
    )
    pid_overrides = normalize_pid_overrides(
        kp_vel=pid_kp_vel,
        ki_vel=pid_ki_vel,
        kd_vel=pid_kd_vel,
        kp_yaw=pid_kp_yaw,
        ki_yaw=pid_ki_yaw,
        kd_yaw=pid_kd_yaw,
    )

    ################ Lilypad Settings ################
    parser_1 = argparse.ArgumentParser()
    args_1, unknown = parser_1.parse_known_args()
    args_1.action_interval = 10

    ################ RL Hyperparameters ################
    has_continuous_action_space = True
    K_epochs = 40
    eps_clip = 0.2
    gamma = 0.99
    lr_actor = 0.0001
    lr_critic = 0.0002
    action_std_4_test = 0.04

    ################ Env Settings ################
    true_random = False
    random_seed = 0 if true_random else _id_in
    np.random.seed(random_seed)

    _is_head = False
    video_dir = "./Video_HRL/video_frames"
    max_ll_steps = 5
    if control_mode == "HEADING":
        max_ll_steps = 1

    
    _save_traj = bool(save_traj)

    _save_state = False

    _extra_obs = False
    # _extra_obs = True

    test_mode = True if _save_traj else False
    # test_mode = False
    # flow_seed = 15 if _save_traj else 0
    flow_seed = 1 if _save_traj else 0

    switch_range = 4 if _save_traj else 8 
    theta_mode = False
    switch_mode = False
    _is_normalize = True
    _is_near = False
    # self_center
    _center_mode = False

    _fov = np.pi
    _fov_angle = 180 # best id 1
    test_u_inf = float(_u_inf)

    model_id = 1

    lc_id = 2

    base_subgoal_radius = 8
    # max_ll_steps = int(round(2.5 * base_subgoal_radius))
    max_ll_steps = int(round(3.5 * base_subgoal_radius))

    
    pid_navigation_subgoal_radius = 4
    pid_navigation_max_ll_steps = 10
    pid_navigation_eval = False

    if control_mode == "JOINT" and TASK_MODE == "free":
        if should_use_joint_d8_geometry_bundle(
            cylinder_diameter=effective_cylinder_diameter,
            flow_reference_diameter=effective_flow_reference_diameter,
            agent_major_axis=effective_agent_major_axis,
            reynolds_number=test_re,
        ):
            print(
                "Using geometry-specific JOINT free model bundle: "
                f"{get_joint_experiment_dir(agent_major_axis=effective_agent_major_axis, cylinder_diameter=effective_cylinder_diameter, flow_reference_diameter=effective_flow_reference_diameter, reynolds_number=test_re)} "
                f"| r={base_subgoal_radius} | lc_id={lc_id}"
            )
    

    # _fov = np.pi/2
    # _fov_angle = 90 # best id 3
    # model_id = 3

    # _fov = 3*np.pi/2
    # _fov_angle = 270 # best id 3
    # model_id = 3

    ################ Task-specific Settings ################
    use_new_obs8 = False
    # use_new_obs8 = True # Set False to use the legacy obs8 layout.
    if TASK_MODE == "avoid":
        _is_avoid = True
        _start = np.array([220.0, 64.0])
        _target = np.array([64.0, 64.0])
        random_range = 32
        # no_extra_obs
        # max_steps = 600
        # extra_obs_normal
        # max_steps = 750
        # extra_obs_normal + d = 24
        max_steps = 1500
        state_dim_mode = 10
        # state_dim_mode = 8

        # r_test = 2
        r_test = 2
        max_ll_steps = 5
        
        
        ################ Obs8 Selection ################
        # This switch is only used in obstacle-avoidance experiments.
        # Legacy obs8:
        # [vel_x, vel_y, vel_angle, target_rel_x, target_rel_y, angle, obstacle_rel_x, obstacle_rel_y]
        # New obs8:
        # [target_rel_x, target_rel_y, vel_x, vel_y, obstacle_rel_x, obstacle_rel_y, direction, angle_norm]
        if state_dim_mode == 8 and use_new_obs8 :
            print(f"==== Obs8 Mode: {'new' if use_new_obs8 else 'legacy'} ====")

        if use_new_obs8:
            ppo_path_hl = f"./models/extra_exp_3_2/{model_id}.pth"
        else:
            if _center_mode:
                ppo_path_hl = f"./models/exp/hrl/avoid/dim{state_dim_mode}/a15+fov{_fov_angle}_self_{model_id}.pth"
            else:
                ppo_path_hl = f"./models/exp/hrl/avoid/dim{state_dim_mode}/a15+fov{_fov_angle}_{model_id}.pth"
        # r_test = 3.5
        # ppo_path_hl = f"./models/exp/hrl/avoid/dim{state_dim_mode}_r_3/{model_id}.pth"
        # r_test = 5
        # ppo_path_hl = f"./models/exp/hrl/avoid/dim{state_dim_mode}_r_5/{model_id}.pth"
        
    elif TASK_MODE == "free":
        _extra_obs = False
        _is_avoid = False
        # ====== upstream ====== 
        _start = np.array([240.0, 64.0])
        _target = np.array([160.0, 64.0])
        max_steps = 300
        random_range = 32

        # ====== downstream ======
        # _start = np.array([160.0, 64.0])
        # _target = np.array([240.0, 64.0])
        # max_steps = 200
        # random_range = 32

        # ====== cross stream ======
        # _start = np.array([220.0, 32.0])
        # _target = np.array([220.0, 96.0])
        # _start = np.array([220.0, 96.0])
        # _target = np.array([220.0, 32.0])
        # max_steps = 200
        # random_range = 24

        if _save_traj:
            max_steps = 400

        state_dim_mode = 6
        if control_mode == "JOINT":
            # model_id = 9212 # 9210 - 9214
            # ppo_path_hl = f"./models/exp/hrl/joint/dim{state_dim_mode}/{model_id}.pth"
            # r = 2;id 9210 - 9214 else id 0 - 4
            ppo_path_hl = get_joint_model_path(
                base_subgoal_radius,
                lc_id,
                joint_high_variant,
                effective_agent_major_axis,
                effective_cylinder_diameter,
                effective_flow_reference_diameter,
                test_re,
            )
            r_test = base_subgoal_radius
        else:
            model_id = 5
            ppo_path_hl = f"./models/exp/hrl/free/dim{state_dim_mode}_switch/{model_id}.pth"
            r_test = 5
        # ppo_path_hl = f"./models/exp/hrl/free/dim{state_dim_mode}/{model_id}.pth"
        # r_test = 2

    if low_level_mode == "pid_direction" and TASK_MODE == "free":
        pid_navigation_eval = True
        base_subgoal_radius = pid_navigation_subgoal_radius
        max_ll_steps = pid_navigation_max_ll_steps
        if control_mode == "JOINT":
            r_test = base_subgoal_radius
        print(
            f"PID navigation evaluation config: subgoal_radius={base_subgoal_radius:g}, "
            f"max_ll_steps={max_ll_steps}"
        )

    max_ep_len = max_steps + 20
    _start_position = None
    _target_position = None

    lc_state_dim = 6
    force_range = 15.0
    force_clip = 15.0

    # Model Path
    if control_mode == "JOINT":
        # ppo_path_lc = f"./models/exp/lc/dim{lc_state_dim}/{model_id}.pth"
        model_id = lc_id
        ppo_path_lc = get_joint_model_path(
            base_subgoal_radius,
            lc_id,
            "low",
            effective_agent_major_axis,
            effective_cylinder_diameter,
            effective_flow_reference_diameter,
            test_re,
        )
    else:
        # exp_use
        ppo_path_lc = f"./models/exp/lc_dim{lc_state_dim}.pth"
        # ppo_path_lc = get_joint_model_path(base_subgoal_radius, lc_id, "low", effective_agent_major_axis)

    resolved_high_model_path = resolve_pid_navigation_model_path(
        control_mode=control_mode,
        task_mode=TASK_MODE,
        low_level_mode=low_level_mode,
        pid_kd_yaw=pid_kd_yaw,
        explicit_path=high_model_path,
    )
    pid_navigation_model_token = None
    if resolved_high_model_path is not None:
        ppo_path_hl = resolved_high_model_path
        model_id = os.path.splitext(os.path.basename(ppo_path_hl))[0]
        pid_navigation_model_token = model_id[4:] if model_id.startswith("pid_") else model_id
        print(f"Using high-level model: {ppo_path_hl}")
    elif pid_navigation_eval and pid_kd_yaw is not None:
        pid_navigation_model_token = f"{float(pid_kd_yaw):g}"

    ppo_path_hl = resolve_model_path(ppo_path_hl)
    if low_level_mode == "rl":
        ppo_path_lc = resolve_model_path(ppo_path_lc)

    if not os.path.exists(ppo_path_hl):
        raise FileNotFoundError(
            f"High-level model does not exist: {ppo_path_hl} "
            f"(joint_high_variant={joint_high_variant})"
        )
    if low_level_mode == "rl" and not os.path.exists(ppo_path_lc):
        raise FileNotFoundError(f"Low-level model does not exist: {ppo_path_lc}")

    server_sketch_dir = "PinballCFD_server"
    use_cylinder_specific_init_dirs = False
    if use_geometry_scaled_flow:
        server_sketch_dir = "PinballCFD_server_new"
        use_cylinder_specific_init_dirs = True

    ################ Environment ####################
    env = BenchmarkNavigationEnv(
        args_1, max_step=max_steps,
        start_center=_start, target_center=_target,
        start_position=_start_position, target_position=_target_position,
        _include_flow=False, _plot_flow=False, _proccess_flow=False,
        _random_range=random_range, _init_flow_num=flow_seed,
        _pos_normalize=_is_normalize, _is_test=test_mode,
        _state_dim=state_dim_mode, _use_new_obs8=use_new_obs8,
        _is_random=true_random,
        _set_random=random_seed, _switch_range=switch_range,
        u_range=force_range, v_range=force_range,
        _forward_only=_is_head, _obstacle_avoid=_is_avoid,
        _theta_mode=theta_mode, _is_switch=switch_mode,
        u_clip=force_clip, v_clip=force_clip,
        _test_info=False, video_dir=video_dir,
        _near_mode=_is_near, _fov=_fov, _self_center=_center_mode,
        _u_inf=test_u_inf,
        _server_sketch_dir=server_sketch_dir,
        _use_cylinder_specific_init_dirs=use_cylinder_specific_init_dirs,
        _cylinder_diameter=effective_cylinder_diameter,
        _flow_reference_diameter=effective_flow_reference_diameter,
        _agent_major_axis=effective_agent_major_axis,
    )
    cleanup_env = register_env_cleanup(env)

    ################ Action Spaces ################
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    lc_action_dim = env.lc_action_space.shape[0]

    action_output_scale = (env.action_space.high - env.action_space.low) / 2.0
    action_output_bias = (env.action_space.high + env.action_space.low) / 2.0

    lc_action_output_scale = (env.lc_action_space.high - env.lc_action_space.low) / 2.0
    lc_action_output_bias = (env.lc_action_space.high + env.lc_action_space.low) / 2.0

    ################ PPO ################
    ppo_agent_hl = Classic_PPO(
        state_dim, action_dim, lr_actor, lr_critic,
        gamma, K_epochs, eps_clip, has_continuous_action_space,
        action_std_init=action_std_4_test,
        continuous_action_output_scale=action_output_scale,
        continuous_action_output_bias=action_output_bias
    )
    ppo_agent_hl.load_full(ppo_path_hl)
    ppo_agent_hl.set_eval_mode(True)

    ppo_agent_lc = None
    pid_controller = None
    if low_level_mode == "rl":
        ppo_agent_lc = Classic_PPO(
            lc_state_dim, lc_action_dim, lr_actor, lr_critic,
            gamma, K_epochs, eps_clip, has_continuous_action_space,
            action_std_init=action_std_4_test,
            continuous_action_output_scale=lc_action_output_scale,
            continuous_action_output_bias=lc_action_output_bias
        )
        ppo_agent_lc.load_full(ppo_path_lc)
        ppo_agent_lc.set_eval_mode(True)
    elif low_level_mode == "pid_direction":
        pid_controller = build_low_level_state6_pid_controller(
            env,
            desired_speed=pid_target_speed,
            pid_overrides=pid_overrides,
        )
    else:
        raise ValueError(f"Unsupported low_level_mode: {low_level_mode}")

    pid_config = {}
    pid_csv_header = []
    pid_csv_row = []
    if low_level_mode == "pid_direction":
        _, pid_config = build_pid_config_details(pid_controller)
        pid_csv_header, pid_csv_row = build_pid_csv_metadata(pid_config)
        print(f"PID config tag: {pid_config['config_tag']}")

    geometry_filename_suffix = ""
    geometry_csv_header = []
    geometry_csv_row = []
    if use_geometry_scaled_flow:
        geometry_filename_suffix = (
            f"_d{format_cylinder_diameter_tag(effective_cylinder_diameter)}"
            f"_fd{format_cylinder_diameter_tag(effective_flow_reference_diameter)}"
            f"_a{format_agent_major_axis_tag(effective_agent_major_axis)}"
        )
        geometry_csv_header = [
            "Cylinder_Diameter",
            "Flow_Reference_Diameter",
            "Agent_Major_Axis",
        ]
        geometry_csv_row = [
            effective_cylinder_diameter,
            effective_flow_reference_diameter,
            effective_agent_major_axis,
        ]

    output_stem = build_success_rate_output_stem(
        control_mode=control_mode,
        task_mode=TASK_MODE,
        random_seed=random_seed,
        model_id=model_id,
        test_re=test_re,
        test_u_inf=test_u_inf,
        low_level_mode=low_level_mode,
        pid_target_speed=pid_target_speed,
        pid_overrides=pid_overrides,
        pid_navigation_eval=pid_navigation_eval,
        subgoal_radius=base_subgoal_radius,
        max_ll_steps=max_ll_steps,
        lc_id=lc_id,
        center_mode=_center_mode,
        geometry_filename_suffix=geometry_filename_suffix,
        joint_high_variant=joint_high_variant if control_mode == "JOINT" else "high",
    )

    ################ Save Path ################
    os.makedirs("./Experiment", exist_ok=True)
    csv_header = [
        "Episode",
        "Start_X",
        "Start_Y",
        "Target_X",
        "Target_Y",
        "Flow_ID",
        "Re",
        "End_State",
        "End_angle",
        "End_time",
        "Low_Level_Mode",
        "PID_Target_Speed",
    ]
    csv_header.extend(geometry_csv_header)
    csv_header.extend(pid_csv_header)

    # original:
    # if _center_mode:
    #     csv_path = f"./Experiment/{control_mode}_{TASK_MODE}_a15_test_seed_{random_seed}_dim_{state_dim_mode}_model_{model_id}_r_{r_test}_fov_{_fov_angle}_re_{test_re}_center.csv"
    # else:
    #     csv_path = f"./Experiment/{control_mode}_{TASK_MODE}_a15_test_seed_{random_seed}_dim_{state_dim_mode}_model_{model_id}_r_{r_test}_fov_{_fov_angle}_re_{test_re}.csv"
    csv_path = f"./Experiment/{output_stem}.csv"
    if not os.path.exists(csv_path):
        with open(csv_path, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(csv_header)

    if _save_traj:
        traj_pickle_path = f"./Experiment/{output_stem}_traj.pkl"
        subtarget_pickle_path = f"./Experiment/{output_stem}_subtargets.pkl"

    if _save_state:
        state_h5_path = f"./Experiment/{output_stem}_state.h5"
        state_h5_file = h5py.File(state_h5_path, "a")

    ################ Sub-goal ################
    def serialize_action_like(value):
        if value is None:
            return None
        if hasattr(value, "tolist"):
            return value.tolist()
        return value

    def get_subgoal_HRL(state, agent_position):
        use_fallback = env.d_2_target < 8
        if use_fallback:
            high_action = ppo_agent_hl.select_action(state)
            vec = env.target_position - agent_position
            angle = np.arctan2(vec[1], vec[0])
        else:
            high_action = ppo_agent_hl.select_action(state)
            vec = high_action / (np.linalg.norm(high_action) + 1e-6)
            angle = np.arctan2(vec[1], vec[0])
        r = np.linalg.norm(env.target_position - agent_position) if use_fallback else r_test
        x = agent_position[0] + r * np.cos(angle)
        y = agent_position[1] + r * np.sin(angle)
        return x, y, high_action

    def get_subgoal_HEADING(state, agent_position):
        """
        Compute subgoal for heading-based navigation.
        
        - If the state contains obstacle direction information:
            Use barricade direction and turning sign for obstacle-aware subgoal.
        - Otherwise:
            Pure heading subgoal without obstacle avoidance.
        """

        # ---------- Basic heading toward target ----------
        vec = env.target_position - agent_position
        angle = np.arctan2(vec[1], vec[0])
        r = min(2.0, np.linalg.norm(vec))

        # ---------- Parse obstacle-aware fields if available ----------
        use_obstacle_info = False
        barricade = None
        direction = 0.0

        if len(state) >= 9:
            barricade = state[6:8]
            direction = state[8]
            use_obstacle_info = True
        elif len(state) == 8 and use_new_obs8:
            barricade = state[4:6]
            direction = state[6]
            use_obstacle_info = True

        if use_obstacle_info:
            if abs(direction) > 1e-6 and np.linalg.norm(barricade) > 1e-6:
                dx, dy = barricade

                # Tangent direction determined by turning sign
                tangent = np.array([dy, -dx]) * np.sign(direction)
                tangent /= np.linalg.norm(tangent) + 1e-8
                tangent_angle = np.arctan2(tangent[1], tangent[0])

                x = agent_position[0] + r * tangent[0]
                y = agent_position[1] + r * tangent[1]

                return x, y, tangent_angle

        # ---------- Fallback: pure heading ----------
        x = agent_position[0] + r * np.cos(angle)
        y = agent_position[1] + r * np.sin(angle)

        return x, y, angle


    ################ Test Loop ################
    # extra_obs_normal + d = 24
    # test_time = 20 if _save_traj else 500
    test_time = 20 if _save_traj else 2000
    subgoal_threshold = 1

    success_times = collide_times = timeout_times = outbound_times = 0
    count_time = []

    for n in range(test_time):
        # original:
        # state, info = env.reset(
        #     _add_virtual_cylinders=_extra_obs,
        #     _custom_cylinders=[(160, 64),(160,108),(160,16)],
        #     _Re = test_re
        # )
        state, info = env.reset(
            _add_virtual_cylinders=_extra_obs,
            _custom_cylinders=[(160, 64),(160,108),(160,16)],
            _Re = test_re,
            _u_inf = test_u_inf,
            _cylinder_diameter=effective_cylinder_diameter if use_geometry_scaled_flow else None,
            _flow_reference_diameter=effective_flow_reference_diameter if use_geometry_scaled_flow else None,
            _agent_major_axis=effective_agent_major_axis if use_geometry_scaled_flow else None,
        )

        state_14 = env.state_14
        agent_position = env.agent_pos
        start_position = np.copy(agent_position)
        if pid_controller is not None:
            pid_controller.reset()
        t = 0
        done = False
        episode_traj = []
        episode_subtargets = []
        episode_state = []
        results = []

        while not done and t < max_ep_len:
            if control_mode == "HEADING":
                lc_x, lc_y, high_action = get_subgoal_HEADING(state, agent_position)
            else:
                lc_x, lc_y, high_action = get_subgoal_HRL(state, agent_position)

            subgoal_index = len(episode_subtargets)
            if _save_traj:
                episode_subtargets.append({
                    "subgoal_index": subgoal_index,
                    "step": t,
                    "agent_x": float(agent_position[0]),
                    "agent_y": float(agent_position[1]),
                    "target_x": float(env.target_position[0]),
                    "target_y": float(env.target_position[1]),
                    "lc_target_x": float(lc_x),
                    "lc_target_y": float(lc_y),
                    "high_action": serialize_action_like(high_action),
                    "remaining_target_distance": float(np.linalg.norm(env.target_position - agent_position)),
                })

            env.set_lc_target([lc_x, lc_y])

            ll_step = 0
            while ll_step < max_ll_steps:
                low_state = state_14.copy()
                low_state[3] = lc_x - agent_position[0]
                low_state[4] = lc_y - agent_position[1]
                low_state = low_state[:6]

                desired_speed = min(pid_target_speed, max(0.0, float(np.linalg.norm(low_state[3:5]))))
                low_action = select_low_level_action(
                    env=env,
                    low_level_mode=low_level_mode,
                    low_state=low_state,
                    ppo_agent_lc=ppo_agent_lc,
                    pid_controller=pid_controller,
                    desired_speed=desired_speed,
                )

                state, reward, terminated, truncated, info = env.step(low_action)
                done = terminated or truncated
                agent_position = env.agent_pos
                state_14 = env.state_14

                if _save_state:
                    episode_state.append({
                        "t": t,
                        "state": state.copy(),
                        "low_state": low_state.copy(),
                        "high_action": serialize_action_like(high_action),
                        "low_action": serialize_action_like(low_action)
                    })

                if _save_traj:
                    episode_traj.append({
                        "step": t,
                        "subgoal_index": subgoal_index,
                        "is_new_subgoal": ll_step == 0,
                        "agent_x": agent_position[0], "agent_y": agent_position[1],
                        "target_x": env.target_position[0], "target_y": env.target_position[1],
                        "lc_target_x": lc_x, "lc_target_y": lc_y,
                        "high_action": serialize_action_like(high_action),
                        "low_action": serialize_action_like(low_action),
                        "reward": reward, "done": done
                    })

                dist = np.linalg.norm(agent_position - np.array([lc_x, lc_y]))
                t += 1
                ll_step += 1
                if dist < subgoal_threshold or done:
                    break

        end_state = env.end_state
        end_angle = env.angle
        start_x, start_y = start_position
        target_x, target_y = env.target_position
        results.append([
            n,
            start_x,
            start_y,
            target_x,
            target_y,
            env.flow_init,
            env.re,
            end_state,
            end_angle,
            t,
            low_level_mode,
            pid_target_speed if low_level_mode == "pid_direction" else "",
            *geometry_csv_row,
            *pid_csv_row,
        ])

        with open(csv_path,"a",newline='') as f:
            writer = csv.writer(f)
            writer.writerows(results)
        results.clear()

        if _save_traj:
            with open(traj_pickle_path,"ab") as f:
                pickle.dump(episode_traj,f)
                f.flush()
                os.fsync(f.fileno())
            with open(subtarget_pickle_path, "ab") as f:
                pickle.dump({
                    "episode": n,
                    "flow_id": int(env.flow_init),
                    "start_x": float(start_x),
                    "start_y": float(start_y),
                    "target_x": float(target_x),
                    "target_y": float(target_y),
                    "subtargets": episode_subtargets,
                }, f)
                f.flush()
                os.fsync(f.fileno())

        if _save_state and len(episode_state) > 0:
            grp_name = f"episode_{n:05d}"
            if grp_name in state_h5_file:
                del state_h5_file[grp_name]
            grp = state_h5_file.create_group(grp_name)
            grp.create_dataset("t", data=np.array([s["t"] for s in episode_state]), compression="gzip")
            grp.create_dataset("state", data=np.array([s["state"] for s in episode_state]), compression="gzip")
            grp.create_dataset("low_state", data=np.array([s["low_state"] for s in episode_state]), compression="gzip")
            high_action_dim = 2 if all(s["high_action"] is None for s in episode_state) else len([s for s in episode_state if s["high_action"] is not None][0])
            high_action_data = np.array([s["high_action"] if s["high_action"] is not None else [np.nan]*high_action_dim for s in episode_state])
            grp.create_dataset("high_action", data=high_action_data, compression="gzip")
            low_action_data = np.array([np.atleast_1d(s["low_action"]) for s in episode_state])
            grp.create_dataset("low_action", data=low_action_data, compression="gzip")

        if end_state=="success":
            success_times += 1
            count_time.append(env.step_counter*env.dt)
        elif end_state=="collide":
            collide_times += 1
        elif end_state=="outbound":
            outbound_times += 1
        elif end_state=="timelimit":
            timeout_times += 1

    env.close()
    try:
        atexit.unregister(cleanup_env)
    except Exception:
        pass
    if _save_state:
        state_h5_file.close()
        print(f"Saved states to {state_h5_path}")

    print(f"==== {control_mode} Results ====")
    print(colored(f"**** Test: {test_time} ****", 'white'))
    print(colored(f"**** Collision: {collide_times} ****", 'yellow'))
    print(colored(f"**** Success: {success_times} ****", 'green'))
    print(colored(f"**** OutBound: {outbound_times} ****", 'red'))
    print(colored(f"**** TimeOut: {timeout_times} ****", 'blue'))
    print(f"Average Time: {np.mean(count_time) if count_time else float('nan')}")
    if pid_config:
        print(f"PID config tag: {pid_config['config_tag']}")
    print(f"Saved test results to {csv_path}")
    if _save_traj:
        print(f"Saved trajectories to {traj_pickle_path}")
        print(f"Saved sub-target sequences to {subtarget_pickle_path}")
###########################

########################### Mode 3: RL Success Rate ###########################
def success_rate_test_RL(_id_in=1):
    """Mode 3: batch success-rate evaluation for the flat RL baseline."""
    print("============================================================================================")

    ################ Lilypad Settings ################
    parser_1 = argparse.ArgumentParser()
    args_1, unknown = parser_1.parse_known_args()
    args_1.action_interval = 10
    #####################################################  

    ################ RL Hyperparameters ################
    has_continuous_action_space = True
    K_epochs = 40
    eps_clip = 0.2
    gamma = 0.99  
    lr_actor = 0.0001
    lr_critic = 0.0002
    action_std_4_test = 0.04  
    #####################################################

    ################ Env Settings ################
    true_random = False
    if true_random:
        random_seed = 0
    else:
        random_seed = _id_in
    video_dir = "./Video_RL/video_frames"
    #####################################################  

    ##################################################### Tasks #####################################################  
    ########### With Obstacle ###########
    # _save_traj = False
    # _extra_obs = True
    # random_range = 32
    
    # _save_state = True
    # _save_traj = False
    # _extra_obs = False
    # random_range = 56
        
    # _id = 3
    # if _save_traj:
    #     # test_mode = True
    #     test_mode = False
    #     switch_range = 8
    #     flow_seed = 1
    # else:
    #     test_mode = False
    #     switch_range = 8
    #     flow_seed = 0 
    # switch_mode = False
    # _is_normalize = True
    # _fov = np.pi
    # _start = np.array([220.0, 64.0])
    # _target = np.array([64.0, 64.0])
    # _start_position = None
    # _target_position = None
    # max_steps = 600
    # # max_steps = 750
    # max_ep_len = max_steps + 20
    # state_dim_mode = 10
    # # state_dim_mode = 8
    # input_max = 15.0
    # clip_max = 15.0  
    # ppo_path = f'./models/exp/rl/dim{state_dim_mode}/{_id}.pth'

    ########### No obstacle ###########
    _save_traj = True
    # _save_traj = False
    _save_state = False
    _extra_obs = False
    if _save_traj:
        flow_seed = 15
        # test_mode = True
        test_mode = False
        switch_range = 4
    else:
        flow_seed = 0
        test_mode = False
        switch_range = 8
    switch_mode = False
    _is_normalize = True
    _fov = np.pi
    _start_position = None
    _target_position = None
    # _start = np.array([220.0, 32.0])
    # _target = np.array([220.0, 96.0])
    # _start = np.array([220.0, 96.0])
    # _target = np.array([220.0, 32.0])
    # random_range = 24
    
    # _start = np.array([240.0, 64.0])
    # _target = np.array([160.0, 64.0])
    _start = np.array([160.0, 64.0])
    _target = np.array([240.0, 64.0])
    random_range = 32
    max_steps = 200
    max_ep_len = max_steps + 20
    input_max = 15.0
    clip_max = 15.0
    # _id = 9086
    # state_dim_mode = 11 # 9070 - 9074
    state_dim_mode = 6 # 9080 - 9084 best:9083
    # state_dim_mode = 3 # 9080 - 9082 9085 9086
    # ppo_path = f'./models/exp/rl/dim{state_dim_mode}/{_id}.pth'
    _id = 9213
    ppo_path = f'./models/exp/rl/dim{state_dim_mode}_switch/{_id}.pth'
 
    ######################################################
    env = EndToEndNavigationEnv(args_1, max_step=max_steps, start_center=_start, target_center=_target, start_position=_start_position, target_position=_target_position,
    _random_range=random_range, _init_flow_num=flow_seed, _pos_normalize=_is_normalize, _is_test = test_mode, _state_dim=state_dim_mode, 
    _is_random = true_random, _set_random=random_seed, _switch_range = switch_range, u_range=input_max, v_range=input_max, _is_switch=switch_mode, u_clip=clip_max , v_clip=clip_max, _fov=_fov)
    ######################################################

    ########################### State & Action ###########################
    state_dim = env.observation_space.shape[0]
    action_output_scale = np.array([])
    action_output_bias = np.array([])
    if has_continuous_action_space:
        # action space dimension
        action_dim = env.action_space.shape[0]
        # action scale
        action_output_scale = (env.action_space.high - env.action_space.low) / 2.0
        action_output_bias = (env.action_space.high + env.action_space.low) / 2.0
    else:
        # discrete
        action_dim = env.action_space.n
    ######################################################

    ########################### PPO ###########################
    # initialize RL agent
    ppo_agent = Classic_PPO(state_dim, action_dim, lr_actor, lr_critic, gamma, K_epochs, eps_clip,
                            has_continuous_action_space,
                            action_std_init=action_std_4_test, continuous_action_output_scale=action_output_scale,
                            continuous_action_output_bias=action_output_bias)
    ppo_agent.load_full(ppo_path)
    ppo_agent.set_eval_mode(True)
    ######################################################

    ########################### Test ###########################
    if _save_traj:
        test_time = 20
    else:
        test_time = 2000
    success_times = 0
    collide_times = 0
    timeout_times = 0
    outbound_times = 0
    save_interval = 100
    count_time = []

    # === Initialize the CSV file while keeping the original per-episode summary ===
    csv_path = f"./Experiment/RL_a15_test_seed_{random_seed}_dim_{state_dim_mode}_model_{_id}.csv"
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    results = []

    if _save_traj:
        traj_pickle_path = f"./Experiment/RL_trajectories_seed_{random_seed}_dim_{state_dim_mode}_model_{_id}.pkl"
        os.makedirs(os.path.dirname(traj_pickle_path), exist_ok=True)

    # Write the CSV header on first creation
    if not os.path.exists(csv_path):
        with open(csv_path, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["Episode", "Start_X", "Start_Y", "Target_X", "Target_Y", "Flow_ID", "End_State", "End_angle", "End_time"])

    # === Initialize the HDF5 file used by _save_state ===
    if _save_state:
        state_h5_path = f"./Experiment/RL_states_seed_{random_seed}_dim_{state_dim_mode}_model_{_id}.h5"
        os.makedirs(os.path.dirname(state_h5_path), exist_ok=True)
        state_h5_file = h5py.File(state_h5_path, "a")

    # Test
    for n in range(test_time):
        # 1 env reset
        # state, info = env.reset()
        state, info = env.reset(_add_virtual_cylinders=_extra_obs, _custom_cylinders=[(160, 64), (160, 108), (160, 16)])
        start_position = env.agent_pos.copy()
        print(f"Episode{n} Start")
        print("position_reset:", env.agent_pos)
        flow_id = env.flow_init

        if _save_traj:
            # Save the full trajectory of the current episode
            episode_trajectory = []  

        if _save_state:
            # Save per-step state/action/time data
            episode_state = []

        for i in range(1, max_ep_len + 1):
            # 2 env step
            action = ppo_agent.select_action(state)
            state, reward, terminated, truncated, info = env.step(action)
            agent_position = env.agent_pos
            done = terminated or truncated
            end_state = env.end_state

            # ==== Save trajectory data ====
            if _save_traj:
                episode_trajectory.append({
                    "step": i,
                    "agent_x": agent_position[0].copy(),
                    "agent_y": agent_position[1].copy(),
                    "done": done
                })

            # ==== Save state/action/time to HDF5 ====
            if _save_state:
                episode_state.append({
                    "t": i,
                    "state": state.copy(),
                    "action": action.tolist() if hasattr(action, 'tolist') else action
                })

            if done:      
                if end_state == "success":
                    print(colored(f"Episode{n} success", 'green'))
                    success_times += 1
                    count_time.append(env.step_counter * env.dt)
                    break
                elif end_state == "collide":
                    print(colored(f"Episode{n} collide", 'yellow'))
                    collide_times += 1
                    break
                elif end_state == "outbound":
                    print(colored(f"Episode{n} outbound", 'red'))
                    outbound_times += 1
                    break
                elif end_state == "timelimit":
                    print(colored(f"Episode{n} timeout", 'blue'))
                    timeout_times += 1
                    break

        # ==== End of the episode ====
        end_angle = env.angle
        start_x, start_y = start_position
        target_x, target_y = env.target_position
        results.append([n, start_x, start_y, target_x, target_y, flow_id, end_state, end_angle, i])

        # ==== Save the trajectory to Pickle ====
        if _save_traj:
            with open(traj_pickle_path, "ab") as f:
                pickle.dump(episode_trajectory, f)

        # ==== Save HDF5 state/action/time data ====
        if _save_state and len(episode_state) > 0:
            grp_name = f"episode_{n:05d}"
            if grp_name in state_h5_file:
                del state_h5_file[grp_name]
            grp = state_h5_file.create_group(grp_name)
            grp.create_dataset("t", data=np.array([s["t"] for s in episode_state]), compression="gzip")
            grp.create_dataset("state", data=np.array([s["state"] for s in episode_state]), compression="gzip")
            action_data = np.array([s["action"] for s in episode_state])
            grp.create_dataset("action", data=action_data, compression="gzip")

        # ==== Flush results to CSV every save_interval episodes ====
        if (n + 1) % save_interval == 0 or n == test_time - 1:
            with open(csv_path, mode='a', newline='') as f:
                writer = csv.writer(f)
                writer.writerows(results)
            results.clear()

    # ==== Close the environment and the HDF5 file ====
    env.close()
    if _save_state:
        state_h5_file.close()
        print(colored(f"Saved states to {state_h5_path}", 'cyan'))

    average_time = np.mean(count_time)
    print(colored(f"**** Test: {test_time} ****", 'white'))
    print(colored(f"**** Collision: {collide_times} ****", 'yellow'))
    print(colored(f"**** Success: {success_times} ****", 'green'))
    print(colored(f"**** OutBound: {outbound_times} ****", 'red'))
    print(colored(f"**** TimeOut: {timeout_times} ****", 'blue'))
    print(f"State_dim: {state_dim_mode} || Average Navigation Time: {average_time}")
###########################

########################### Mode 1: Legacy RL Free Rollout ###########################
def test_1(_id_in=1):
    """Mode 1: legacy single rollout for an end-to-end RL free-space setup."""
    print("============================================================================================")
    max_steps = 300
    max_ep_len = max_steps + 20
    parser_1 = argparse.ArgumentParser()
    args_1, unknown = parser_1.parse_known_args()
    args_1.action_interval = 10

    state_dim_mode = 6
    ppo_path = f'./models/exp/rl/dim6/9083.pth'

    # state_dim_mode = 11
    # ppo_path = f'./models/exp/rl/dim11/9071.pth'


    # state_dim_mode = 3
    # ppo_path = f'./models/exp/rl/dim3/9080.pth'


    # set flow seed if required (0 : random flow; else : fixed flow)
    # flow_seed = 0
    flow_seed = 10

    # set random mode(True : real random mode; else : random.seed(random_seed))
    true_random = False
    if true_random:
        random_seed = 0
    else:
        random_seed = _id_in
    
    test_mode = False
    switch_range = 4
    
    # switch_mode = True
    switch_mode = False

    _is_normalize = True
    # _is_normalize = False

    input_max = 15.0
    clip_max = 15.0  

    ######################################################
    _start = np.array([float(240), float(64)])
    _target = np.array([float(160), float(64)])
    random_range = 32
    env = EndToEndNavigationEnv(args_1, max_step=max_steps, start_center=_start, target_center=_target, _random_range=random_range, _init_flow_num=flow_seed, _pos_normalize=_is_normalize,
    _include_flow=False, _plot_flow=False, _proccess_flow=False,  
    _is_test = test_mode, _state_dim=state_dim_mode, 
    _is_random = true_random, _set_random=random_seed, _switch_range = switch_range, u_range=input_max, v_range=input_max, _is_switch=switch_mode, u_clip=clip_max, v_clip=clip_max)
    ######################################################

    ########################### State & Action ###########################
    # state space dimension
    # continuous action space; else discrete
    has_continuous_action_space = True
    state_dim = env.observation_space.shape[0]
    action_output_scale = np.array([])
    action_output_bias = np.array([])
    if has_continuous_action_space:
        # action space dimension
        action_dim = env.action_space.shape[0]
        # action scale
        action_output_scale = (env.action_space.high - env.action_space.low) / 2.0
        action_output_bias = (env.action_space.high + env.action_space.low) / 2.0
    else:
        # discrete
        action_dim = env.action_space.n
    ######################################################

    ########################### PPO ###########################
    # Initialize Parameter
    # update policy for K epochs in one PPO update
    K_epochs = 40
    # clip rate for PPO
    eps_clip = 0.2
    # discount factor γ  
    gamma = 0.99
    # learning rate for actor network  
    lr_actor = 0.0001  
    # learning rate for critic network
    lr_critic = 0.0002  
    # set std for action distribution when testing.
    action_std_4_test = 0.04

    # initialize RL agent
    ppo_agent = Classic_PPO(state_dim, action_dim, lr_actor, lr_critic, gamma, K_epochs, eps_clip,
                            has_continuous_action_space,
                            action_std_init=action_std_4_test, continuous_action_output_scale=action_output_scale,
                            continuous_action_output_bias=action_output_bias)
    ppo_agent.load_full(ppo_path)
    ppo_agent.set_eval_mode(True)
    # ppo_agent_1 = Classic_PPO(14, action_dim, lr_actor, lr_critic, gamma, K_epochs, eps_clip,
    #                     has_continuous_action_space,
    #                     action_std_init=action_std_4_test, continuous_action_output_scale=action_output_scale,
    #                     continuous_action_output_bias=action_output_bias)
    # ppo_agent_1.load_full(ppo_path_1)
    # ppo_agent_1.set_eval_mode(True)
    ######################################################

    ########################### Test ###########################
    # Set the output directory
    save_dir = f"./10_rl_traj/dim_{state_dim_mode}_test_results"
    os.makedirs(save_dir, exist_ok=True)

    num_tests = 20  # Number of test episodes
    max_ep_len = 300  # Maximum number of steps per episode

    all_test_data = []

    for test_id in range(1, num_tests + 1):
        # ---------------- Reset environment ----------------
        state, info = env.reset()
        print(f"Test {test_id} reset: Start Pos: {env.agent_pos}, Target Pos: {env.target_position}")

        ep_return = 0
        total_steps = 0
        result = None  # Used to record success or failure

        # Record rollout data
        trajectory = [env.agent_pos.copy()]
        angles = [env.angle]
        action_ppo = []
        pressure_ppo = []
        speed_ppo = []

        for step in range(1, max_ep_len + 1):
            # ---------------- Select action ----------------
            action = ppo_agent.select_action(state)
            action_ppo.append(action)

            # ---------------- Step environment ----------------
            state, reward, terminated, truncated, info = env.step(action)

            # ---------------- Record ----------------
            ep_return += reward
            total_steps = step
            trajectory.append(env.agent_pos.copy())
            angles.append(env.angle)
            pressure_ppo.append([info[f"pressure_{i}"] for i in range(1, 9)])
            speed = math.sqrt(info["vel_x"]**2 + info["vel_y"]**2)
            speed_ppo.append([info["vel_x"], info["vel_y"], info["vel_angle"], speed])

            if terminated or truncated:
                result = "Success" if terminated else "Failure"
                break

            # ---------------- Clear buffer ----------------
            ppo_agent.buffer.clear()

        if result is None:
            result = "Failure"  # Treat the episode as failure if it never ends early

        env.close()
        print(f"Test {test_id} finished: Total Reward={ep_return}, Total Steps={total_steps}, Result={result}")

        # ---------------- Save per-test data ----------------
        test_data = {
            "test_id": test_id,
            "start_pos": env.start_position,
            "target_pos": env.target_position,
            "trajectory": np.array(trajectory),
            "angles": np.array(angles),
            "actions": np.array(action_ppo),
            "pressures": np.array(pressure_ppo),
            "speeds": np.array(speed_ppo),
            "total_reward": ep_return,
            "total_steps": total_steps,
            "result": result
        }
        all_test_data.append(test_data)

    # ---------- Save all test data to CSVs ----------
    for test_data in all_test_data:
        tid = test_data["test_id"]

        # 1. Trajectory + angles + result
        traj_file = os.path.join(save_dir, f"trajectory_test{tid}.csv")
        with open(traj_file, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["x", "y", "angle", "result"])
            for (pos, angle) in zip(test_data["trajectory"], test_data["angles"]):
                writer.writerow([pos[0], pos[1], angle, test_data["result"]])

        # 2. Actions
        action_file = os.path.join(save_dir, f"action_test{tid}.csv")
        with open(action_file, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["a_x", "a_y", "a_w"])
            for a in test_data["actions"]:
                writer.writerow(a)

        # 3. Pressures
        pressure_file = os.path.join(save_dir, f"pressure_test{tid}.csv")
        with open(pressure_file, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([f"p_{i}" for i in range(1, 9)])
            for p in test_data["pressures"]:
                writer.writerow(p)

        # 4. Speeds
        speed_file = os.path.join(save_dir, f"speed_test{tid}.csv")
        with open(speed_file, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["v_x", "v_y", "v_angle", "v"])
            for s in test_data["speeds"]:
                writer.writerow(s)

        # 5. Summary info
        summary_file = os.path.join(save_dir, f"summary_test{tid}.txt")
        with open(summary_file, "w") as f:
            f.write(f"Test ID: {tid}\n")
            f.write(f"Start Position: {test_data['start_pos']}\n")
            f.write(f"Target Position: {test_data['target_pos']}\n")
            f.write(f"Total Steps: {test_data['total_steps']}\n")
            f.write(f"Total Reward: {test_data['total_reward']}\n")
            f.write(f"Result: {test_data['result']}\n")

    print(f"All {num_tests} tests saved to {save_dir}")


    ########################### Mode: Path Tracking (Single Trajectory) ###########################
    print("============================================================================================")

    ################ Lilypad Settings ################
    parser_1 = argparse.ArgumentParser()
    args_1, unknown = parser_1.parse_known_args()
    args_1.action_interval = 10
    #################################################

    ################ RL Hyperparameters ################
    has_continuous_action_space = True
    K_epochs = 40
    eps_clip = 0.2
    gamma = 0.99
    lr_actor = 0.0001
    lr_critic = 0.0002
    action_std_4_test = 0.04
    #################################################

    ################ Env Settings ################
    true_random = False
    random_seed = _id_in if not true_random else 0
    _is_head = False
    video_dir = "./Video_Tracking_Single"
    max_ll_steps = 5
    #################################################

    ########################### Task Settings ###########################
    test_mode = False
    switch_range = 1
    theta_mode = False
    switch_mode = False
    _is_normalize = True
    _is_avoid = True
    _is_near = False
    _fov = np.pi

    _start = np.array([220.0, 64.0])
    _target = np.array([64.0, 64.0])
    random_range = 56

    max_steps = 250
    max_ep_len = max_steps + 20

    state_dim_mode = 10
    lc_state_dim = 6

    force_range = 15.0
    force_clip = 15.0

    _is_hrl = True
    if _is_hrl:
        ppo_path_lc = "./models/exp/lc_dim6.pth"
    else:
        ppo_path_lc = "./models/exp/rl/dim6/9083.pth"
    #################################################

    ########################### Environment ###########################
    flow_seed = 0
    env = HierarchicalNavigationEnv(args_1, max_step=max_steps, start_center=_start, target_center=_target, start_position=None, target_position=None,
        _include_flow=True, _plot_flow=True, _proccess_flow=False, _random_range=random_range, _init_flow_num=flow_seed, _pos_normalize=_is_normalize, _is_test=test_mode,
        _state_dim=state_dim_mode, _is_random=true_random, _set_random=random_seed, _switch_range=switch_range,
        u_range=force_range, v_range=force_range, _forward_only=_is_head, _obstacle_avoid=_is_avoid, _theta_mode=theta_mode, _is_switch=switch_mode, u_clip=force_clip, v_clip=force_clip, _test_info=False,
        video_dir=video_dir, _near_mode=_is_near, _fov=_fov)

    ########################### Low-level PPO ###########################
    lc_action_dim = env.lc_action_space.shape[0]
    lc_action_output_scale = (env.lc_action_space.high - env.lc_action_space.low) / 2.0
    lc_action_output_bias = (env.lc_action_space.high + env.lc_action_space.low) / 2.0

    ppo_agent_lc = Classic_PPO(
        lc_state_dim,
        lc_action_dim,
        lr_actor,
        lr_critic,
        gamma,
        K_epochs,
        eps_clip,
        has_continuous_action_space,
        action_std_init=action_std_4_test,
        continuous_action_output_scale=lc_action_output_scale,
        continuous_action_output_bias=lc_action_output_bias
    )
    ppo_agent_lc.load_full(ppo_path_lc)
    ppo_agent_lc.set_eval_mode(True)
    #################################################

    ########################### Single Trajectory ###########################
    n_points = 50
    R = 24
    center_x, center_y = 180, 64

    t = np.linspace(0, np.pi, n_points)
    x = center_x + R * np.cos(t)
    y = center_y + R * np.sin(t)
    traj_points = np.vstack((x, y)).T

    print(colored("Single trajectory generated.", "cyan"))
    #################################################

    ########################### Tracking Execution ###########################
    flow_id = 1

    state, info = env.reset(
        _flow_init=flow_id,
        _start_position_init=traj_points[0],
        _target_position_init=traj_points[1],
        _verbose=False
    )

    state_14 = env.state_14.copy()
    agent_position = env.agent_pos.copy()

    i = 1
    t_step = 0
    done = False

    near_threshold = env.max_detect_dis + env.window_r / 2

    print(colored("Start trajectory tracking...", "green"))

    while not done and t_step < max_ep_len:

        lc_target_x, lc_target_y = env.target_position
        env.set_lc_target([lc_target_x, lc_target_y])

        # ---------- Low-level state ----------
        low_state = state_14.copy()
        low_state[3] = lc_target_x - agent_position[0]
        low_state[4] = lc_target_y - agent_position[1]


        # if _is_hrl:
        #     low_state[3] = lc_target_x - agent_position[0]
        #     low_state[4] = lc_target_y - agent_position[1]
        # else:
        #     low_state[3] = (lc_target_x - agent_position[0]) / near_threshold
        #     low_state[4] = (lc_target_y - agent_position[1]) / near_threshold

        if lc_state_dim == 3:
            low_state = low_state[3:6]
        elif lc_state_dim == 6:
            low_state = low_state[:6]
        elif lc_state_dim == 11:
            low_state = np.hstack([low_state[3:6], state_14[6:14]])

        # ---------- Action ----------
        low_action = ppo_agent_lc.select_action(low_state)
        low_action = env.clip_action(low_action)

        # ---------- Step ----------
        state, reward, terminated, truncated, info = env.step(low_action)
        agent_position = env.agent_pos.copy()
        state_14 = env.state_14.copy()

        t_step += 1

        # ---------- Waypoint switch ----------
        if terminated:
            i += 1
            if i < len(traj_points):
                env.set_target(traj_points[i])
            else:
                done = True
                print(colored(f"Trajectory completed at step {t_step}", "green"))

        if truncated:
            print(colored(f"Truncated at step {t_step}", "red"))
            break

    print(colored("Tracking finished.", "blue"))
    env.close()
###########################

########################### Mode 4: Staged Hybrid Task ###########################
def test_m(control_mode="HRL", _id_in=1, TASK_MODE="avoid", low_level_mode="rl", pid_target_speed=6.0, pid_kp_vel=None, pid_ki_vel=None, pid_kd_vel=None, pid_kp_yaw=None, pid_ki_yaw=None, pid_kd_yaw=None):
    """Compatibility wrapper. Prefer running test_staged_hybrid_task.py directly."""
    from test_staged_hybrid_task import run_staged_hybrid_task

    return run_staged_hybrid_task(
        control_mode=control_mode,
        _id_in=_id_in,
        TASK_MODE=TASK_MODE,
        low_level_mode=low_level_mode,
        pid_target_speed=pid_target_speed,
        pid_kp_vel=pid_kp_vel,
        pid_ki_vel=pid_ki_vel,
        pid_kd_vel=pid_kd_vel,
        pid_kp_yaw=pid_kp_yaw,
        pid_ki_yaw=pid_ki_yaw,
        pid_kd_yaw=pid_kd_yaw,
    )

########################### Mode 5: Hover-Only Low-Level Test ###########################
def test_hover_only(_id_in=1):
    """Compatibility wrapper. Prefer running test_hover_only.py directly."""
    from test_hover_only import run_hover_only_test

    return run_hover_only_test(_id_in=_id_in)

########################### Mode 6: Single Trajectory Tracking ###########################
def test_traj_only(_id_in=1, low_level_mode="rl", pid_target_speed=6.0, pid_kp_vel=None, pid_ki_vel=None, pid_kd_vel=None, pid_kp_yaw=None, pid_ki_yaw=None, pid_kd_yaw=None):
    """Compatibility wrapper. Prefer running test_trajectory_tracking.py directly."""
    from test_trajectory_tracking import run_single_trajectory_tracking

    return run_single_trajectory_tracking(
        _id_in=_id_in,
        low_level_mode=low_level_mode,
        pid_target_speed=pid_target_speed,
        pid_kp_vel=pid_kp_vel,
        pid_ki_vel=pid_ki_vel,
        pid_kd_vel=pid_kd_vel,
        pid_kp_yaw=pid_kp_yaw,
        pid_ki_yaw=pid_ki_yaw,
        pid_kd_yaw=pid_kd_yaw,
    )

########################### Mode 8: Trajectory Success Rate ###########################
def trajectory_success_rate_test(_id_in=1, low_level_mode="rl", pid_target_speed=6.0, pid_kp_vel=None, pid_ki_vel=None, pid_kd_vel=None, pid_kp_yaw=None, pid_ki_yaw=None, pid_kd_yaw=None):
    """Mode 8: batch success-rate evaluation over predefined tracking trajectories."""
    print("============================================================================================")
    print(f"========== TRAJECTORY SUCCESS RATE TEST, seed={_id_in}, low_level_mode={low_level_mode} ==========")
    pid_overrides = normalize_pid_overrides(
        kp_vel=pid_kp_vel,
        ki_vel=pid_ki_vel,
        kd_vel=pid_kd_vel,
        kp_yaw=pid_kp_yaw,
        ki_yaw=pid_ki_yaw,
        kd_yaw=pid_kd_yaw,
    )

    parser_1 = argparse.ArgumentParser()
    args_1, _ = parser_1.parse_known_args()
    args_1.action_interval = 10

    has_continuous_action_space = True
    K_epochs = 40
    eps_clip = 0.2
    gamma = 0.99
    lr_actor = 0.0001
    lr_critic = 0.0002
    action_std_4_test = 0.04

    true_random = False
    random_seed = 0 if true_random else _id_in
    np.random.seed(random_seed)

    _is_head = False
    test_mode = False
    theta_mode = False
    _is_normalize = True
    _is_near = False
    _fov = np.pi
    switch_mode = False
    _start = np.array([220.0, 64.0])
    _target = np.array([64.0, 64.0])
    random_range = 32
    state_dim_mode = 6
    switch_range = 1
    force_clip = force_range = 15.0
    _is_avoid = False
    max_steps = 1500
    max_ep_len = max_steps + 20
    video_dir = "./EXP_3_2/trajectory_success_rate/video_frames"
    flow_ids = list(range(1, 26))
    tracking_trajectories = build_default_tracking_trajectories()
    reference_traj = tracking_trajectories[0][1]

    env = LegacyExperimentNavigationEnv(
        args_1,
        max_step=max_steps,
        start_center=_start,
        target_center=_target,
        start_position=None,
        target_position=None,
        _include_flow=True,
        _plot_flow=False,
        _proccess_flow=False,
        _random_range=random_range,
        _init_flow_num=0,
        _pos_normalize=_is_normalize,
        _is_test=test_mode,
        _state_dim=state_dim_mode,
        _is_random=true_random,
        _set_random=random_seed,
        _switch_range=switch_range,
        u_range=force_range,
        v_range=force_range,
        _forward_only=_is_head,
        _obstacle_avoid=_is_avoid,
        _theta_mode=theta_mode,
        _is_switch=switch_mode,
        u_clip=force_clip,
        v_clip=force_clip,
        _test_info=False,
        video_dir=video_dir,
        _near_mode=_is_near,
        _fov=_fov,
        custom_trajectory=reference_traj,
        plot_mode="full",
        _plot_task="tracking",
    )

    lc_state_dim = 6
    ppo_agent_lc = None
    pid_controller = None
    if low_level_mode == "rl":
        ppo_agent_lc = Classic_PPO(
            lc_state_dim,
            env.lc_action_space.shape[0],
            lr_actor,
            lr_critic,
            gamma,
            K_epochs,
            eps_clip,
            has_continuous_action_space,
            action_std_init=action_std_4_test,
            continuous_action_output_scale=(env.lc_action_space.high - env.lc_action_space.low) / 2.0,
            continuous_action_output_bias=(env.lc_action_space.high + env.lc_action_space.low) / 2.0,
        )
        ppo_agent_lc.load_full("./models/exp/lc_dim6.pth")
        ppo_agent_lc.set_eval_mode(True)
    elif low_level_mode == "pid_direction":
        pid_controller = build_low_level_state6_pid_controller(env, desired_speed=pid_target_speed, pid_overrides=pid_overrides)
    else:
        raise ValueError(f"Unsupported low_level_mode: {low_level_mode}")

    pid_filename_suffix = ""
    pid_config = {}
    pid_csv_header = []
    pid_csv_row = []
    if low_level_mode == "pid_direction":
        pid_filename_suffix, pid_config = build_pid_config_details(pid_controller)
        pid_csv_header, pid_csv_row = build_pid_csv_metadata(pid_config)
        print(f"PID config tag: {pid_config['config_tag']}")
    else:
        pid_filename_suffix = "_ll_rl"

    save_dir = "./EXP_3_2/trajectory_success_rate"
    os.makedirs(save_dir, exist_ok=True)
    summary_csv_path = os.path.join(
        save_dir,
        f"trajectory_success_rate_seed_{random_seed}_flow_1_25{pid_filename_suffix}.csv",
    )

    summary_header = [
        "Trajectory_Name",
        "Num_Points",
        "Flow_ID_Start",
        "Flow_ID_End",
        "Low_Level_Mode",
        "Success_Count",
        "Total_Flows",
        "Success_Rate",
        "Avg_Steps_On_Success",
        "Success_Flow_IDs",
        "Failed_Flow_IDs",
    ]
    summary_header.extend(pid_csv_header)

    if not os.path.exists(summary_csv_path):
        with open(summary_csv_path, mode="w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(summary_header)

    summary_rows = []

    for traj_name, traj_points in tracking_trajectories:
        print(colored(f"\n===== Trajectory: {traj_name} =====", "cyan"))
        success_count = 0
        success_steps = []
        success_flow_ids = []
        failed_flow_ids = []

        for flow_id in flow_ids:
            state, info = env.reset(
                _flow_init=flow_id,
                _start_position_init=traj_points[0],
                _target_position_init=traj_points[1],
                _verbose=False,
            )
            env.set_traj(traj_points)
            agent_position = env.agent_pos.copy()
            state_14 = env.state_14.copy()
            if pid_controller is not None:
                pid_controller.reset()

            phase_step = 1
            t = 0
            completed_all_targets = False
            truncated = False

            while not completed_all_targets and t < max_ep_len:
                target_position = env.target_position
                lc_target_x, lc_target_y = target_position
                env.set_lc_target([lc_target_x, lc_target_y])

                low_state = state_14.copy()
                low_state[3] = lc_target_x - agent_position[0]
                low_state[4] = lc_target_y - agent_position[1]
                low_state = low_state[:6]

                desired_speed = min(pid_target_speed, max(0.0, float(np.linalg.norm(low_state[3:5]))))
                low_action = select_low_level_action(
                    env=env,
                    low_level_mode=low_level_mode,
                    low_state=low_state,
                    ppo_agent_lc=ppo_agent_lc,
                    pid_controller=pid_controller,
                    desired_speed=desired_speed,
                )

                state, reward, terminated, truncated, info = env.step(low_action)
                agent_position = env.agent_pos.copy()
                state_14 = env.state_14.copy()
                t += 1

                if terminated:
                    phase_step += 1
                    if phase_step < len(traj_points):
                        env.set_target(traj_points[phase_step])
                    else:
                        completed_all_targets = True
                        break

                if truncated:
                    break

            if completed_all_targets:
                success_count += 1
                success_steps.append(t)
                success_flow_ids.append(flow_id)
                print(colored(f"Flow {flow_id}: success at step {t}", "green"))
            else:
                failed_flow_ids.append(flow_id)
                fail_reason = "truncated" if truncated else "timeout"
                print(colored(f"Flow {flow_id}: fail ({fail_reason}) at step {t}", "red"))

        success_rate = success_count / len(flow_ids)
        avg_steps_on_success = float(np.mean(success_steps)) if success_steps else float("nan")
        summary_rows.append([
            traj_name,
            len(traj_points),
            flow_ids[0],
            flow_ids[-1],
            low_level_mode,
            success_count,
            len(flow_ids),
            round(success_rate, 4),
            round(avg_steps_on_success, 2) if success_steps else "",
            ";".join(map(str, success_flow_ids)),
            ";".join(map(str, failed_flow_ids)),
            *pid_csv_row,
        ])
        print(
            colored(
                f"Trajectory {traj_name}: {success_count}/{len(flow_ids)} successes "
                f"(rate={success_rate:.2%})",
                "yellow",
            )
        )

    with open(summary_csv_path, mode="a", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(summary_rows)

    env.close()
    print(f"Saved trajectory success-rate summary to {summary_csv_path}")


########################### Mode 7: RL Obstacle Rollout ###########################
def test_RL(_id_in=1):
    """Mode 7: single rollout for the end-to-end RL obstacle-navigation baseline."""
    print("============================================================================================")
    ################ Lilypad Settings ################
    parser_1 = argparse.ArgumentParser()
    args_1, unknown = parser_1.parse_known_args()
    args_1.action_interval = 10
    #####################################################  

    ################ RL Hyperparameters ################
    has_continuous_action_space = True
    K_epochs = 40
    eps_clip = 0.2
    gamma = 0.99  
    lr_actor = 0.0001
    lr_critic = 0.0002
    action_std_4_test = 0.04  
    #####################################################

    ################ Env Settings ################
    true_random = False
    if true_random:
        random_seed = 0
    else:
        random_seed = _id_in
    video_dir = "./0201_Video_RL/video_frames"
    #####################################################  

    ##################################################### Tasks #####################################################  
    ########### With Obstacle ###########    
    random_range = 56
        
    _id = 3
    test_mode = False
    switch_range = 8
    flow_seed = _id_in
    switch_mode = False
    _is_normalize = True
    _fov = np.pi
    _start = np.array([220.0, 64.0])
    _target = np.array([64.0, 64.0])
    _start_position = None
    _target_position = None
    max_steps = 600
    max_ep_len = max_steps + 20
    state_dim_mode = 10
    input_max = 15.0
    clip_max = 15.0  
    ppo_path = f'./models/exp/rl/dim{state_dim_mode}/{_id}.pth'

    ######################################################
    env = EndToEndNavigationEnv(args_1, max_step=max_steps, start_center=_start, target_center=_target, start_position=_start_position, target_position=_target_position,
    _include_flow=True, _plot_flow=True, _proccess_flow=False, video_dir=video_dir,
    _random_range=random_range, _init_flow_num=flow_seed, _pos_normalize=_is_normalize, _is_test = test_mode, _state_dim=state_dim_mode, 
    _is_random = true_random, _set_random=random_seed, _switch_range = switch_range, u_range=input_max, v_range=input_max, _is_switch=switch_mode, u_clip=clip_max , v_clip=clip_max, _fov=_fov)
    ######################################################

    ########################### State & Action ###########################
    state_dim = env.observation_space.shape[0]
    action_output_scale = np.array([])
    action_output_bias = np.array([])
    if has_continuous_action_space:
        # action space dimension
        action_dim = env.action_space.shape[0]
        # action scale
        action_output_scale = (env.action_space.high - env.action_space.low) / 2.0
        action_output_bias = (env.action_space.high + env.action_space.low) / 2.0
    else:
        # discrete
        action_dim = env.action_space.n
    ######################################################

    ########################### PPO ###########################
    # initialize RL agent
    ppo_agent = Classic_PPO(state_dim, action_dim, lr_actor, lr_critic, gamma, K_epochs, eps_clip,
                            has_continuous_action_space,
                            action_std_init=action_std_4_test, continuous_action_output_scale=action_output_scale,
                            continuous_action_output_bias=action_output_bias)
    ppo_agent.load_full(ppo_path)
    ppo_agent.set_eval_mode(True)
    ######################################################

    ########################### Test ###########################
    # 1 env reset
    x_start = 232.68
    y_start = 56.88
    x_target = 74.37
    y_target = 53.06
    # _extra_obs = False
    _extra_obs = True

    _start_position_init = np.array([x_start, y_start])
    _target_position_init = np.array([x_target, y_target])
    state, info = env.reset(_start_position_init=_start_position_init, _target_position_init=_target_position_init, _add_virtual_cylinders=_extra_obs, _custom_cylinders=[(160, 64), (160, 108), (160, 16)])
    print("position_reset:", env.agent_pos)

    for i in range(1, max_ep_len + 1):
        # 2 env step
        action = ppo_agent.select_action(state)
        state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        if done:
            break
    env.close()
###########################
TEST_MODE_SPECS = {
    0: {
        "name": "single_navigation_rollout",
        "entry": "test()",
        "summary": "One rollout for HRL/HEADING/JOINT navigation in avoid/free tasks.",
    },
    1: {
        "name": "legacy_free_rl_rollout",
        "entry": "test_1()",
        "summary": "Legacy end-to-end RL free-space single-rollout debug path.",
    },
    2: {
        "name": "navigation_success_rate",
        "entry": "success_rate_test()",
        "summary": "Main batch evaluation for HRL/HEADING/JOINT navigation success rate.",
    },
    3: {
        "name": "rl_success_rate",
        "entry": "success_rate_test_RL()",
        "summary": "Batch success-rate evaluation for the flat RL baseline.",
    },
    4: {
        "name": "staged_hybrid_demo",
        "entry": "test_m()",
        "summary": "Hover -> trajectory -> planner/HRL staged demonstration.",
    },
    5: {
        "name": "hover_only",
        "entry": "test_hover_only()",
        "summary": "Low-level hover tracking around one fixed point.",
    },
    6: {
        "name": "single_trajectory_tracking",
        "entry": "test_traj_only()",
        "summary": "Track one predefined trajectory with RL or PID low-level control.",
    },
    7: {
        "name": "rl_obstacle_rollout",
        "entry": "test_RL()",
        "summary": "Single obstacle-navigation rollout for the flat RL baseline.",
    },
    8: {
        "name": "trajectory_success_rate",
        "entry": "trajectory_success_rate_test()",
        "summary": "Batch trajectory-tracking success-rate evaluation across flows.",
    },
}


def build_test_mode_epilog():
    lines = ["Available test.py modes:"]
    for mode in sorted(TEST_MODE_SPECS):
        spec = TEST_MODE_SPECS[mode]
        lines.append(
            f"  {mode}: {spec['name']} -> {spec['entry']} | {spec['summary']}"
        )
    return "\n".join(lines)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Legacy evaluation entry point for navigation and tracking experiments.",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog=build_test_mode_epilog(),
    )
    parser.add_argument(
        "mode",
        type=int,
        choices=sorted(TEST_MODE_SPECS),
        help="Integer mode selector. See the mode table below.",
    )
    parser.add_argument("--id", type=int, default=0, help="Random seed (0=random, otherwise fixed)")
    parser.add_argument("--control", type=str, choices=["HRL", "HEADING", "JOINT"], default="HRL",
                        help="Modes 0, 2, and 4: choose the high-level control logic.")
    parser.add_argument("--task", type=str, choices=["avoid", "free"], default="avoid",
                        help="Modes 0, 2, and 4: choose the obstacle or free-navigation task.")
    parser.add_argument("--u-inf", type=float, default=1.0,
                        help="Mode 2 only: inflow speed used during success-rate evaluation.")
    parser.add_argument("--re", type=int, default=500,
                        help="Modes 0 and 2: Reynolds number passed to the environment. Special init folders are used for D=8, FD=8, Re=250 and D=32, FD=32, Re=1000.")
    parser.add_argument("--low-level", type=str, choices=["rl", "pid_direction"], default="rl",
                        help="Modes 0, 2, 4, 6, and 8: choose RL or PID low-level control.")
    parser.add_argument("--pid-speed", type=float, default=6.0,
                        help="Modes 0, 2, 4, 6, and 8: desired cruise speed for PID low-level control.")
    parser.add_argument("--pid-kp-vel", type=float, default=None,
                        help="Modes 0, 2, 4, 6, and 8: velocity-loop proportional gain override for PID.")
    parser.add_argument("--pid-ki-vel", type=float, default=None,
                        help="Modes 0, 2, 4, 6, and 8: velocity-loop integral gain override for PID.")
    parser.add_argument("--pid-kd-vel", type=float, default=None,
                        help="Modes 0, 2, 4, 6, and 8: velocity-loop derivative gain override for PID.")
    parser.add_argument("--pid-kp-yaw", type=float, default=None,
                        help="Modes 0, 2, 4, 6, and 8: yaw-loop proportional gain override for PID.")
    parser.add_argument("--pid-ki-yaw", type=float, default=None,
                        help="Modes 0, 2, 4, 6, and 8: yaw-loop integral gain override for PID.")
    parser.add_argument("--pid-kd-yaw", type=float, default=None,
                        help="Modes 0, 2, 4, 6, and 8: yaw-loop derivative gain override for PID.")
    parser.add_argument("--high-model-path", type=str, default=None,
                        help="Mode 2 only: explicit high-level navigation model path. "
                             "If omitted, JOINT+free+pid_direction auto-maps to models/extra_exp_pid/pid_<pid-kd-yaw>.pth.")
    parser.add_argument("--joint-high-variant", type=str, choices=["high", "high_same"], default="high",
                        help="Mode 2 only: when using JOINT models from extra_exp_1_1_a*, choose whether the high-level policy comes from high or high_same.")
    parser.add_argument("--save-traj", action="store_true",
                        help="Mode 2 only: save per-step trajectories and per-subgoal target sequences to pickle files.")
    parser.add_argument("--direct-target", action="store_true",
                        help="Mode 0 only: directly use the final target as the low-level target instead of a subgoal.")
    parser.add_argument("--cylinder-diameter", type=float, default=None,
                        help="Modes 0 and 2: choose the geometric cylinder diameter. When set, testing switches to PinballCFD_server_new.")
    parser.add_argument("--flow-reference-diameter", type=float, default=None,
                        help="Modes 0 and 2: reference diameter used only in viscosity scaling. Defaults to 16 when --cylinder-diameter or --agent-major-axis is provided.")
    parser.add_argument("--agent-major-axis", type=float, default=None,
                        help="Modes 0 and 2: agent major-axis length. When set, testing switches to PinballCFD_server_new and defaults to D=16, flow-reference-diameter=16 unless overridden.")
    args = parser.parse_args()

    if args.mode == 0:
        test(
            control_mode=args.control,
            _id_in=args.id,
            TASK_MODE=args.task,
            low_level_mode=args.low_level,
            pid_target_speed=args.pid_speed,
            pid_kp_vel=args.pid_kp_vel,
            pid_ki_vel=args.pid_ki_vel,
            pid_kd_vel=args.pid_kd_vel,
            pid_kp_yaw=args.pid_kp_yaw,
            pid_ki_yaw=args.pid_ki_yaw,
            pid_kd_yaw=args.pid_kd_yaw,
            direct_target=args.direct_target,
            cylinder_diameter=args.cylinder_diameter,
            flow_reference_diameter=args.flow_reference_diameter,
            agent_major_axis=args.agent_major_axis,
            test_re=args.re,
        )
    elif args.mode == 1:
        test_1(args.id)
    elif args.mode == 2:
        # original:
        # success_rate_test(control_mode=args.control, _id_in=args.id, TASK_MODE=args.task)
        success_rate_test(
            control_mode=args.control,
            _id_in=args.id,
            TASK_MODE=args.task,
            _u_inf=args.u_inf,
            low_level_mode=args.low_level,
            pid_target_speed=args.pid_speed,
            pid_kp_vel=args.pid_kp_vel,
            pid_ki_vel=args.pid_ki_vel,
            pid_kd_vel=args.pid_kd_vel,
            pid_kp_yaw=args.pid_kp_yaw,
            pid_ki_yaw=args.pid_ki_yaw,
            pid_kd_yaw=args.pid_kd_yaw,
            save_traj=args.save_traj,
            high_model_path=args.high_model_path,
            cylinder_diameter=args.cylinder_diameter,
            flow_reference_diameter=args.flow_reference_diameter,
            agent_major_axis=args.agent_major_axis,
            joint_high_variant=args.joint_high_variant,
            test_re=args.re,
        )
        # python main.py 2 --id 5 --control HEADING --task free
    elif args.mode == 3:
        success_rate_test_RL(args.id)
    elif args.mode == 4:
        test_m(
            control_mode=args.control,
            _id_in=args.id,
            TASK_MODE=args.task,
            low_level_mode=args.low_level,
            pid_target_speed=args.pid_speed,
            pid_kp_vel=args.pid_kp_vel,
            pid_ki_vel=args.pid_ki_vel,
            pid_kd_vel=args.pid_kd_vel,
            pid_kp_yaw=args.pid_kp_yaw,
            pid_ki_yaw=args.pid_ki_yaw,
            pid_kd_yaw=args.pid_kd_yaw,
        )
    elif args.mode == 5:
        test_hover_only(args.id)
    elif args.mode == 6:
        test_traj_only(
            _id_in=args.id,
            low_level_mode=args.low_level,
            pid_target_speed=args.pid_speed,
            pid_kp_vel=args.pid_kp_vel,
            pid_ki_vel=args.pid_ki_vel,
            pid_kd_vel=args.pid_kd_vel,
            pid_kp_yaw=args.pid_kp_yaw,
            pid_ki_yaw=args.pid_ki_yaw,
            pid_kd_yaw=args.pid_kd_yaw,
        )
    elif args.mode == 7:
        test_RL(args.id)
    elif args.mode == 8:
        trajectory_success_rate_test(
            _id_in=args.id,
            low_level_mode=args.low_level,
            pid_target_speed=args.pid_speed,
            pid_kp_vel=args.pid_kp_vel,
            pid_ki_vel=args.pid_ki_vel,
            pid_kd_vel=args.pid_kd_vel,
            pid_kp_yaw=args.pid_kp_yaw,
            pid_ki_yaw=args.pid_ki_yaw,
            pid_kd_yaw=args.pid_kd_yaw,
        )
