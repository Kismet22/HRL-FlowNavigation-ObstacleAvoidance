"""Standalone single-trajectory tracking evaluation for RL or PID low-level control."""

import argparse


def run_single_trajectory_tracking(
    _id_in=1,
    low_level_mode="rl",
    pid_target_speed=6.0,
    pid_kp_vel=None,
    pid_ki_vel=None,
    pid_kd_vel=None,
    pid_kp_yaw=None,
    pid_ki_yaw=None,
    pid_kd_yaw=None,
):
    import numpy as np
    from my_ppo_net_1 import Classic_PPO
    from env_new.env_legacy_experiment_navigation import LegacyExperimentNavigationEnv
    from test_support import (
        build_low_level_state6_pid_controller,
        normalize_pid_overrides,
        select_low_level_action,
    )

    try:
        from termcolor import colored
    except ImportError:
        def colored(text, *_args, **_kwargs):
            return text

    print("============================================================================================")
    print(f"========== TRAJECTORY ONLY TEST, seed={_id_in}, low_level_mode={low_level_mode} ==========")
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

    true_random = True
    random_seed = 0 if true_random else _id_in
    _is_head = False

    flow_seed = _id_in
    test_mode = True
    theta_mode = False
    _is_normalize = True
    _is_near = False
    _fov = np.pi
    switch_mode = False
    _start = np.array([220.0, 64.0])
    _target = np.array([64.0, 64.0])
    random_range = 32
    state_dim_mode = 6
    switch_range = 8
    force_clip = force_range = 15.0
    _is_avoid = False

    max_steps = 1500
    video_dir = "./0201_EXP_Trajectory/video_frames"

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

    def generate_ellipse_starting_at_right(start_point=(240, 64), a=50, b=20, n_points=250):
        t = np.linspace(0, 2 * np.pi, n_points)
        x = a * np.cos(t)
        y = b * np.sin(t)
        traj = np.vstack((x, y)).T
        offset = np.array(start_point) - traj[0]
        traj += offset
        return traj

    def generate_two_half_circles_fixed():
        n_points = 125
        center1 = np.array([210, 64])
        radius1 = 30
        theta1 = np.linspace(0, -np.pi, n_points)
        x1 = center1[0] + radius1 * np.cos(theta1)
        y1 = center1[1] + radius1 * np.sin(theta1)

        center2 = np.array([150, 64])
        radius2 = 30
        theta2 = np.linspace(0, np.pi, n_points)
        x2 = center2[0] + radius2 * np.cos(theta2)
        y2 = center2[1] + radius2 * np.sin(theta2)

        return np.vstack((np.column_stack((x1, y1)), np.column_stack((x2, y2))))

    fixed_start_points = (180, 64)
    traj_points = generate_figure8_from_fixed_point(
        fixed_point=fixed_start_points,
        a=50,
        b=20,
        n_points=250,
    )
    _ = (
        generate_circle_starting_at_point,
        generate_ellipse_starting_at_right,
        generate_two_half_circles_fixed,
    )

    env = LegacyExperimentNavigationEnv(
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
        custom_trajectory=traj_points,
        plot_mode="full",
        _plot_task="tracking",
    )

    ppo_agent_lc = None
    pid_controller = None
    if low_level_mode == "rl":
        ppo_agent_lc = Classic_PPO(
            6,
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
        pid_controller = build_low_level_state6_pid_controller(
            env,
            desired_speed=pid_target_speed,
            pid_overrides=pid_overrides,
        )
    else:
        raise ValueError(f"Unsupported low_level_mode: {low_level_mode}")

    state, info = env.reset(
        _start_position_init=traj_points[0],
        _target_position_init=traj_points[1],
    )
    _ = (state, info)
    if pid_controller is not None:
        pid_controller.reset()

    t = 0
    done = False
    phase_step = 1
    traj_reach_th = 1.0
    env.set_traj(traj_points)
    agent_position = env.agent_pos.copy()

    while not done and t < max_steps:
        target_position = env.target_position
        lc_target_x, lc_target_y = target_position
        env.set_lc_target([lc_target_x, lc_target_y])

        state_14 = env.state_14.copy()
        state_14[3] = lc_target_x - agent_position[0]
        state_14[4] = lc_target_y - agent_position[1]
        low_state = state_14[:6]

        desired_speed = min(
            pid_target_speed,
            max(0.0, float(np.linalg.norm(low_state[3:5]))),
        )
        low_action = select_low_level_action(
            env=env,
            low_level_mode=low_level_mode,
            low_state=low_state,
            ppo_agent_lc=ppo_agent_lc,
            pid_controller=pid_controller,
            desired_speed=desired_speed,
        )
        state, reward, terminated, truncated, info = env.step(low_action)
        _ = (state, reward, truncated, info)
        agent_position = env.agent_pos.copy()
        t += 1

        if terminated:
            phase_step += 1
            if phase_step < len(traj_points):
                env.set_target(traj_points[phase_step])
            else:
                done = True
                print(colored(f"All targets reached at step {t}", "green"))

    env.close()
    print("Trajectory steps:", t)


def main():
    parser = argparse.ArgumentParser(
        description="Standalone single-trajectory tracking evaluation with RL or PID low-level control."
    )
    parser.add_argument("--id", type=int, default=1, help="Random seed or flow identifier.")
    parser.add_argument("--low-level", type=str, choices=["rl", "pid_direction"], default="rl")
    parser.add_argument("--pid-speed", type=float, default=6.0)
    parser.add_argument("--pid-kp-vel", type=float, default=None)
    parser.add_argument("--pid-ki-vel", type=float, default=None)
    parser.add_argument("--pid-kd-vel", type=float, default=None)
    parser.add_argument("--pid-kp-yaw", type=float, default=None)
    parser.add_argument("--pid-ki-yaw", type=float, default=None)
    parser.add_argument("--pid-kd-yaw", type=float, default=None)
    args = parser.parse_args()

    run_single_trajectory_tracking(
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


if __name__ == "__main__":
    main()
