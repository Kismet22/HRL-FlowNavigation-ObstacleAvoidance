import argparse
import csv
import os
import random

import numpy as np


HARDCODED_PID_MODEL_CONFIGS = {
    "5.5": {
        "desired_speed": 6.0,
        "kp_vel": 1.8,
        "ki_vel": 0.03,
        "kd_vel": 0.45,
        "kp_yaw": 14.0,
        "ki_yaw": 0.01,
        "kd_yaw": 5.5,
        "max_heading_rate": 0.25,
        "heading_follow_gain": 0.18,
        "heading_error_integral_limit": 1.5,
        "spin_rate_deadband": 0.02,
        "min_speed_for_direction": 0.001,
        "max_acc": 15.0,
        "max_yaw_acc": 5.0,
        "limit_mode": "component",
        "align_heading": False,
        "stabilize_heading": True,
        "yaw_tracking_mode": "heading_reference",
    },
    "8.5": {
        "desired_speed": 6.0,
        "kp_vel": 1.8,
        "ki_vel": 0.03,
        "kd_vel": 0.45,
        "kp_yaw": 14.0,
        "ki_yaw": 0.01,
        "kd_yaw": 8.5,
        "max_heading_rate": 0.25,
        "heading_follow_gain": 0.18,
        "heading_error_integral_limit": 1.5,
        "spin_rate_deadband": 0.02,
        "min_speed_for_direction": 0.001,
        "max_acc": 15.0,
        "max_yaw_acc": 5.0,
        "limit_mode": "component",
        "align_heading": False,
        "stabilize_heading": True,
        "yaw_tracking_mode": "heading_reference",
    },
}


HRL_COMPARE_CONFIG = {
    "high_model_path": os.path.join(".", "models", "extra_exp_1_1_a8", "r=4", "high", "4.pth"),
    "low_model_path": os.path.join(".", "models", "extra_exp_1_1_a8", "r=4", "low", "4.pth"),
    "subgoal_radius": 4.0,
    "max_ll_steps": 10,
}


def parse_float(value, default=None):
    if value is None or value == "":
        return default
    return float(value)


def parse_int(value, default=None):
    if value is None or value == "":
        return default
    return int(float(value))


def parse_boolish(value, default=False):
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        return value
    value = str(value).strip().lower()
    if value in {"1", "true", "yes", "y"}:
        return True
    if value in {"0", "false", "no", "n"}:
        return False
    return default


def set_global_seeds(seed):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_env(args, replay_seed=0):
    from env_new.env_benchmark_navigation import BenchmarkNavigationEnv
    from test import register_env_cleanup

    parser_1 = argparse.ArgumentParser()
    args_1, _ = parser_1.parse_known_args([])
    args_1.action_interval = 10

    env = BenchmarkNavigationEnv(
        args_1,
        max_step=args.max_steps,
        start_center=np.array([240.0, 64.0]),
        target_center=np.array([160.0, 64.0]),
        start_position=None,
        target_position=None,
        _include_flow=False,
        _plot_flow=False,
        _proccess_flow=False,
        _random_range=32,
        _init_flow_num=0,
        _pos_normalize=True,
        _is_test=False,
        _state_dim=6,
        _use_new_obs8=False,
        _is_random=False,
        _set_random=replay_seed,
        _switch_range=8,
        u_range=15.0,
        v_range=15.0,
        _forward_only=False,
        _obstacle_avoid=False,
        _theta_mode=False,
        _is_switch=False,
        u_clip=15.0,
        v_clip=15.0,
        _test_info=False,
        video_dir="./Video_HRL/video_frames",
        _near_mode=False,
        _fov=np.pi,
        _self_center=False,
        _u_inf=args.u_inf,
        _server_sketch_dir="PinballCFD_server_new",
        _use_cylinder_specific_init_dirs=True,
        _cylinder_diameter=args.cylinder_diameter,
        _flow_reference_diameter=args.flow_reference_diameter,
        _agent_major_axis=args.agent_major_axis,
        verbose=False,
    )
    cleanup_env = register_env_cleanup(env)
    return env, cleanup_env


def build_high_level_agent(env, model_path):
    from my_ppo_net_1 import Classic_PPO

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    action_output_scale = (env.action_space.high - env.action_space.low) / 2.0
    action_output_bias = (env.action_space.high + env.action_space.low) / 2.0

    agent = Classic_PPO(
        state_dim,
        action_dim,
        0.0001,
        0.0002,
        0.99,
        40,
        0.2,
        True,
        action_std_init=0.04,
        continuous_action_output_scale=action_output_scale,
        continuous_action_output_bias=action_output_bias,
    )
    agent.load_full(model_path)
    agent.set_eval_mode(True)
    return agent


def build_low_level_agent(env, model_path):
    from my_ppo_net_1 import Classic_PPO

    lc_state_dim = 6
    lc_action_dim = env.lc_action_space.shape[0]
    lc_action_output_scale = (env.lc_action_space.high - env.lc_action_space.low) / 2.0
    lc_action_output_bias = (env.lc_action_space.high + env.lc_action_space.low) / 2.0

    agent = Classic_PPO(
        lc_state_dim,
        lc_action_dim,
        0.0001,
        0.0002,
        0.99,
        40,
        0.2,
        True,
        action_std_init=0.04,
        continuous_action_output_scale=lc_action_output_scale,
        continuous_action_output_bias=lc_action_output_bias,
    )
    agent.load_full(model_path)
    agent.set_eval_mode(True)
    return agent


def build_pid_controller_from_row(env, row, model_token=None):
    from test import build_low_level_state6_pid_controller

    hardcoded_config = HARDCODED_PID_MODEL_CONFIGS.get(str(model_token)) if model_token is not None else None
    if hardcoded_config is not None:
        controller = build_low_level_state6_pid_controller(
            env,
            desired_speed=float(hardcoded_config["desired_speed"]),
            pid_overrides={
                "kp_vel": float(hardcoded_config["kp_vel"]),
                "ki_vel": float(hardcoded_config["ki_vel"]),
                "kd_vel": float(hardcoded_config["kd_vel"]),
                "kp_yaw": float(hardcoded_config["kp_yaw"]),
                "ki_yaw": float(hardcoded_config["ki_yaw"]),
                "kd_yaw": float(hardcoded_config["kd_yaw"]),
            },
        )
        for attr_name in (
            "max_heading_rate",
            "heading_follow_gain",
            "heading_error_integral_limit",
            "spin_rate_deadband",
            "min_speed_for_direction",
            "max_acc",
            "max_yaw_acc",
            "limit_mode",
            "align_heading",
            "stabilize_heading",
            "yaw_tracking_mode",
        ):
            setattr(controller, attr_name, hardcoded_config[attr_name])
        controller.reset()
        return controller, float(hardcoded_config["desired_speed"])

    desired_speed = parse_float(row.get("PID_Target_Speed"), default=6.0)
    pid_overrides = {
        "kp_vel": parse_float(row.get("PID_KP_Vel")),
        "ki_vel": parse_float(row.get("PID_KI_Vel")),
        "kd_vel": parse_float(row.get("PID_KD_Vel")),
        "kp_yaw": parse_float(row.get("PID_KP_Yaw")),
        "ki_yaw": parse_float(row.get("PID_KI_Yaw")),
        "kd_yaw": parse_float(row.get("PID_KD_Yaw")),
    }
    controller = build_low_level_state6_pid_controller(
        env,
        desired_speed=desired_speed,
        pid_overrides=pid_overrides,
    )

    extra_attr_map = {
        "PID_Max_Heading_Rate": ("max_heading_rate", float),
        "PID_Heading_Follow_Gain": ("heading_follow_gain", float),
        "PID_Heading_Error_Integral_Limit": ("heading_error_integral_limit", float),
        "PID_Spin_Rate_Deadband": ("spin_rate_deadband", float),
        "PID_Min_Speed_For_Direction": ("min_speed_for_direction", float),
        "PID_Sample_Time": ("sample_time", float),
        "PID_Max_Acc": ("max_acc", float),
        "PID_Max_Yaw_Acc": ("max_yaw_acc", float),
        "PID_Limit_Mode": ("limit_mode", str),
        "PID_Align_Heading": ("align_heading", parse_boolish),
        "PID_Stabilize_Heading": ("stabilize_heading", parse_boolish),
        "PID_Yaw_Tracking_Mode": ("yaw_tracking_mode", str),
    }
    for csv_key, (attr_name, caster) in extra_attr_map.items():
        if csv_key not in row or row[csv_key] == "":
            continue
        setattr(controller, attr_name, caster(row[csv_key]))
    controller.reset()
    return controller, desired_speed


def serialize_action_like(value):
    if value is None:
        return None
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def compute_hrl_subgoal(env, ppo_agent_hl, state, agent_position, subgoal_radius):
    use_fallback = env.d_2_target < 8
    high_action = ppo_agent_hl.select_action(state)
    if use_fallback:
        vec = env.target_position - agent_position
        angle = np.arctan2(vec[1], vec[0])
        radius = np.linalg.norm(env.target_position - agent_position)
    else:
        vec = high_action / (np.linalg.norm(high_action) + 1e-6)
        angle = np.arctan2(vec[1], vec[0])
        radius = subgoal_radius

    lc_x = agent_position[0] + radius * np.cos(angle)
    lc_y = agent_position[1] + radius * np.sin(angle)
    return lc_x, lc_y, high_action, use_fallback


def replay_case(env, ppo_agent_hl, row, args, model_token=None, replay_mode="pid", ppo_agent_lc=None):
    from test import select_low_level_action

    flow_id = parse_int(row["Flow_ID"])
    start_x = parse_float(row["Start_X"])
    start_y = parse_float(row["Start_Y"])
    target_x = parse_float(row["Target_X"])
    target_y = parse_float(row["Target_Y"])
    re_value = parse_int(row.get("Re"), default=500)

    state, _ = env.reset(
        _flow_init=flow_id,
        _start_position_init=[start_x, start_y],
        _target_position_init=[target_x, target_y],
        _verbose=False,
        _add_virtual_cylinders=False,
        _Re=re_value,
        _u_inf=args.u_inf,
        _cylinder_diameter=args.cylinder_diameter,
        _flow_reference_diameter=args.flow_reference_diameter,
        _agent_major_axis=args.agent_major_axis,
    )

    state_14 = env.state_14
    agent_position = np.array(env.agent_pos, dtype=float)
    pid_controller = None
    pid_target_speed = None
    if replay_mode == "pid":
        pid_controller, pid_target_speed = build_pid_controller_from_row(
            env,
            row,
            model_token=model_token,
        )
    elif replay_mode == "hrl":
        if ppo_agent_lc is None:
            raise ValueError("ppo_agent_lc is required when replay_mode='hrl'.")
    else:
        raise ValueError(f"Unsupported replay_mode: {replay_mode}")

    t = 0
    done = False
    max_ep_len = int(args.max_steps + 20)
    subgoal_threshold = 1.0
    trajectory = []
    subtargets = []

    while not done and t < max_ep_len:
        lc_x, lc_y, high_action, used_fallback = compute_hrl_subgoal(
            env=env,
            ppo_agent_hl=ppo_agent_hl,
            state=state,
            agent_position=agent_position,
            subgoal_radius=args.subgoal_radius,
        )

        subgoal_index = len(subtargets)
        subtargets.append(
            {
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
                "used_fallback": bool(used_fallback),
            }
        )

        env.set_lc_target([lc_x, lc_y])
        ll_step = 0
        while ll_step < args.max_ll_steps:
            low_state = state_14.copy()
            low_state[3] = lc_x - agent_position[0]
            low_state[4] = lc_y - agent_position[1]
            low_state = low_state[:6]

            if replay_mode == "pid":
                desired_speed = min(pid_target_speed, max(0.0, float(np.linalg.norm(low_state[3:5]))))
                low_action = select_low_level_action(
                    env=env,
                    low_level_mode="pid_direction",
                    low_state=low_state,
                    pid_controller=pid_controller,
                    desired_speed=desired_speed,
                )
            else:
                low_action = select_low_level_action(
                    env=env,
                    low_level_mode="rl",
                    low_state=low_state,
                    ppo_agent_lc=ppo_agent_lc,
                )

            state, reward, terminated, truncated, _ = env.step(low_action)
            done = terminated or truncated
            agent_position = np.array(env.agent_pos, dtype=float)
            state_14 = env.state_14

            trajectory.append(
                {
                    "step": t,
                    "subgoal_index": subgoal_index,
                    "is_new_subgoal": ll_step == 0,
                    "agent_x": float(agent_position[0]),
                    "agent_y": float(agent_position[1]),
                    "target_x": float(env.target_position[0]),
                    "target_y": float(env.target_position[1]),
                    "lc_target_x": float(lc_x),
                    "lc_target_y": float(lc_y),
                    "high_action": serialize_action_like(high_action),
                    "low_action": serialize_action_like(low_action),
                    "reward": float(reward),
                    "done": bool(done),
                }
            )

            dist_to_subgoal = np.linalg.norm(agent_position - np.array([lc_x, lc_y], dtype=float))
            t += 1
            ll_step += 1
            if dist_to_subgoal < subgoal_threshold or done:
                break

    return {
        "source_episode": parse_int(row["Episode"]),
        "flow_id": flow_id,
        "start_x": float(start_x),
        "start_y": float(start_y),
        "target_x": float(target_x),
        "target_y": float(target_y),
        "expected_end_state": row.get("End_State", ""),
        "expected_end_time": parse_int(row.get("End_time"), default=-1),
        "actual_end_state": env.end_state,
        "actual_end_time": int(t),
        "end_angle": float(env.angle),
        "trajectory": trajectory,
        "subtargets": subtargets,
        "pid_config_tag": row.get("PID_Config_Tag", ""),
        "pid_target_speed": float(pid_target_speed) if pid_target_speed is not None else "",
        "replay_mode": replay_mode,
    }


def sanitize_token(value):
    return str(value).replace("/", "_").replace(" ", "_")


def write_case_csvs(case_dir, case_data):
    stem = (
        f"episode_{case_data['source_episode']:04d}"
        f"_flow_{case_data['flow_id']:02d}"
        f"_{sanitize_token(case_data['actual_end_state'])}"
    )
    traj_csv_path = os.path.join(case_dir, f"{stem}_traj.csv")
    subtargets_csv_path = os.path.join(case_dir, f"{stem}_subtargets.csv")

    with open(traj_csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "step",
                "subgoal_index",
                "is_new_subgoal",
                "agent_x",
                "agent_y",
                "target_x",
                "target_y",
                "lc_target_x",
                "lc_target_y",
                "high_action",
                "low_action",
                "reward",
                "done",
            ],
        )
        writer.writeheader()
        for row in case_data["trajectory"]:
            writer.writerow(row)

    with open(subtargets_csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "subgoal_index",
                "step",
                "agent_x",
                "agent_y",
                "target_x",
                "target_y",
                "lc_target_x",
                "lc_target_y",
                "high_action",
                "remaining_target_distance",
                "used_fallback",
            ],
        )
        writer.writeheader()
        for row in case_data["subtargets"]:
            writer.writerow(row)

    return traj_csv_path, subtargets_csv_path
