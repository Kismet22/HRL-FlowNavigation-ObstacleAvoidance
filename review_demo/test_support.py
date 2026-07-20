"""Shared helpers for standalone evaluation scripts split from test.py."""

import os
import numpy as np
from PIDcontroller import LowLevelState6PIDController
from repo_paths import resolve_models_root


PID_OVERRIDE_FIELDS = [
    "kp_vel",
    "ki_vel",
    "kd_vel",
    "kp_yaw",
    "ki_yaw",
    "kd_yaw",
]


def compute_subgoal_forward(pos, angle, r):
    x, y = pos[0], pos[1]
    angle_1 = angle.item() + np.pi / 2
    dx = r * np.cos(angle_1)
    dy = r * np.sin(angle_1)
    return x + dx, y + dy


def compute_subgoal(pos, angle, r):
    x, y = pos[0], pos[1]
    angle_1 = angle.item()
    dx = r * np.cos(angle_1)
    dy = r * np.sin(angle_1)
    return x + dx, y + dy


def normalize_pid_overrides(pid_overrides=None, **kwargs):
    normalized = {}
    if pid_overrides is not None:
        normalized.update(
            {key: value for key, value in pid_overrides.items() if value is not None}
        )
    normalized.update({key: value for key, value in kwargs.items() if value is not None})
    return normalized


def build_low_level_state6_pid_controller(env, desired_speed=6.0, pid_overrides=None):
    sample_time = float(getattr(env, "dt", 0.075)) * float(getattr(env, "action_interval", 1))
    max_acc = float(env.lc_high[0]) if hasattr(env, "lc_high") else 15.0
    max_yaw_acc = (
        float(env.lc_high[2]) if hasattr(env, "lc_high") and len(env.lc_high) >= 3 else 5.0
    )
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
