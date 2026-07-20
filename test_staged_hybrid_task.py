"""Standalone script for the staged hybrid hover -> tracking -> planner demo."""

import argparse


def run_staged_hybrid_task(
    control_mode="HRL",
    _id_in=1,
    TASK_MODE="avoid",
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
    from env_new.env_benchmark_navigation import BenchmarkNavigationEnv
    from test_support import (
        build_low_level_state6_pid_controller,
        compute_subgoal,
        normalize_pid_overrides,
        select_low_level_action,
    )

    try:
        from termcolor import colored
    except ImportError:
        def colored(text, *_args, **_kwargs):
            return text

    print("============================================================================================")
    print(
        f"[TEST MODE] control_mode={control_mode}, TASK_MODE={TASK_MODE}, "
        f"low_level_mode={low_level_mode}, seed={_id_in}"
    )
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
    max_ll_steps = 5

    flow_seed = _id_in
    test_mode = True
    theta_mode = False
    _is_normalize = True
    _is_near = False
    _fov = np.pi
    switch_mode = False

    switch_range = 8
    if TASK_MODE == "avoid":
        _is_avoid = True
        random_range = 32
        max_steps = 1600
        _start = np.array([220.0, 64.0])
        _target = np.array([64.0, 64.0])
    elif TASK_MODE == "free":
        _is_avoid = False
        random_range = 32
        max_steps = 200
        _start = np.array([240.0, 64.0])
        _target = np.array([160.0, 64.0])
    else:
        raise ValueError(f"Unknown TASK_MODE: {TASK_MODE}")

    max_ep_len = max_steps + 20
    force_range = 15.0
    force_clip = 15.0

    state_dim_mode = 10
    _model_id = 1
    ppo_path = f"./models/exp/hrl/avoid/dim{state_dim_mode}/a15+fov180_{_model_id}.pth"
    r_test = 2

    if control_mode == "HEADING":
        r_test = 2
        max_ll_steps = 1

    lc_state_dim = 6
    low_model_path = "./models/exp/lc_dim6.pth"
    video_dir = "./EXP_Setup/video_frames"

    env = BenchmarkNavigationEnv(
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
        plot_mode="simple",
    )

    ppo_agent = Classic_PPO(
        env.observation_space.shape[0],
        env.action_space.shape[0],
        lr_actor,
        lr_critic,
        gamma,
        K_epochs,
        eps_clip,
        has_continuous_action_space,
        action_std_init=action_std_4_test,
        continuous_action_output_scale=(env.action_space.high - env.action_space.low) / 2.0,
        continuous_action_output_bias=(env.action_space.high + env.action_space.low) / 2.0,
    )
    ppo_agent.load_full(ppo_path)
    ppo_agent.set_eval_mode(True)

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
        ppo_agent_lc.load_full(low_model_path)
        ppo_agent_lc.set_eval_mode(True)
    elif low_level_mode == "pid_direction":
        pid_controller = build_low_level_state6_pid_controller(
            env,
            desired_speed=pid_target_speed,
            pid_overrides=pid_overrides,
        )
    else:
        raise ValueError(f"Unsupported low_level_mode: {low_level_mode}")

    def generate_double_arc_traj_fixed_radius(P_start, P_goal, max_step_dist=2.0):
        P_start = np.array(P_start, dtype=float)
        P_goal = np.array(P_goal, dtype=float)

        D = np.linalg.norm(P_goal - P_start)
        R = D / 4
        horizontal = abs(P_start[1] - P_goal[1]) < 1e-6
        traj = []

        if horizontal:
            center1 = P_start - np.array([R, 0])
            center2 = P_goal + np.array([R, 0])

            n1 = max(int(np.pi * R / max_step_dist), 2)
            for i in range(n1):
                theta = np.pi * i / (n1 - 1)
                x = center1[0] + R * np.cos(theta)
                y = center1[1] - R * np.sin(theta)
                traj.append([x, y])

            n2 = max(int(np.pi * R / max_step_dist), 2)
            for i in range(n2):
                theta = np.pi * i / (n2 - 1)
                x = center2[0] + R * np.cos(theta)
                y = center2[1] + R * np.sin(theta)
                traj.append([x, y])

        return np.array(traj)

    _hover_position = np.array([233.0, 81.0])
    _phase2_start = np.array([173.0, 81.0])
    _phase2_target = np.array([19.3, 33.3])

    hov_points = [_hover_position, _phase2_start]
    traj_points = generate_double_arc_traj_fixed_radius(
        _hover_position,
        _phase2_start,
        max_step_dist=2.0,
    )

    state, info = env.reset(
        _start_position_init=_hover_position,
        _target_position_init=_phase2_target,
    )

    state_14 = env.state_14
    agent_position = env.agent_pos
    target_position = env.target_position
    if pid_controller is not None:
        pid_controller.reset()

    env.set_hover(hov_points)
    env.set_traj(traj_points)

    task_phase = 0
    phase_step = 0
    hover_steps = 50

    t = 0
    done = False
    _count = 0

    while not done and t < max_ep_len:
        if task_phase == 0:
            agent_position = env.agent_pos
            lc_target_x, lc_target_y = _hover_position
            low_state = state_14.copy()
            low_state[3] = lc_target_x - agent_position[0]
            low_state[4] = lc_target_y - agent_position[1]
            env.set_lc_target([lc_target_x, lc_target_y])
            low_state = low_state[:6]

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
            agent_position = env.agent_pos
            state_14 = env.state_14
            t += 1
            phase_step += 1

            if phase_step >= hover_steps:
                print(colored("=== Enter Trajectory Tracking Phase ===", "cyan"))
                task_phase = 1
                phase_step = 0
                _count = 0
            continue

        if task_phase == 1:
            traj_reach_th = 1.0
            lc_target_x, lc_target_y = traj_points[phase_step]
            env.set_lc_target([lc_target_x, lc_target_y])

            low_state = state_14.copy()
            low_state[3] = lc_target_x - agent_position[0]
            low_state[4] = lc_target_y - agent_position[1]
            low_state = low_state[:6]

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
            agent_position = env.agent_pos
            state_14 = env.state_14
            t += 1

            if np.linalg.norm(agent_position - traj_points[phase_step]) < traj_reach_th:
                phase_step += 1

            if phase_step >= len(traj_points):
                _count += 1
                phase_step = len(traj_points) - 1
            if _count > 20:
                task_phase = 2
                phase_step = 0
                print(colored("=== Enter Planner-based Avoidance Phase ===", "green"))
            continue

        high_state = state
        use_fallback = env.d_2_target < switch_range

        if use_fallback:
            vec = target_position - agent_position
            angle_to_use = np.arctan2(vec[1], vec[0])
            r = np.linalg.norm(vec)
        else:
            high_action = ppo_agent.select_action(high_state)
            high_action = np.clip(high_action, env.low, env.high)
            vec = high_action / (np.linalg.norm(high_action) + 1e-6)
            angle_to_use = np.arctan2(vec[1], vec[0])
            r = r_test

        lc_target_x, lc_target_y = compute_subgoal(agent_position, angle_to_use, r)
        env.set_lc_target([lc_target_x, lc_target_y])

        ll_step = 0
        while ll_step < max_ll_steps:
            low_state = state_14.copy()
            low_state[3] = lc_target_x - agent_position[0]
            low_state[4] = lc_target_y - agent_position[1]
            low_state = low_state[:6]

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
            agent_position = env.agent_pos
            state_14 = env.state_14
            done = terminated or truncated
            t += 1
            ll_step += 1
            if done:
                break

        ppo_agent.buffer.clear()
        if ppo_agent_lc is not None:
            ppo_agent_lc.buffer.clear()

    env.close()
    print("Total steps:", t)


def main():
    parser = argparse.ArgumentParser(
        description="Standalone staged hybrid task: hover -> trajectory -> planner/HRL navigation."
    )
    parser.add_argument("--id", type=int, default=1, help="Random seed or flow identifier.")
    parser.add_argument("--control", type=str, choices=["HRL", "HEADING", "JOINT"], default="HRL")
    parser.add_argument("--task", type=str, choices=["avoid", "free"], default="avoid")
    parser.add_argument("--low-level", type=str, choices=["rl", "pid_direction"], default="rl")
    parser.add_argument("--pid-speed", type=float, default=6.0)
    parser.add_argument("--pid-kp-vel", type=float, default=None)
    parser.add_argument("--pid-ki-vel", type=float, default=None)
    parser.add_argument("--pid-kd-vel", type=float, default=None)
    parser.add_argument("--pid-kp-yaw", type=float, default=None)
    parser.add_argument("--pid-ki-yaw", type=float, default=None)
    parser.add_argument("--pid-kd-yaw", type=float, default=None)
    args = parser.parse_args()

    run_staged_hybrid_task(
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


if __name__ == "__main__":
    main()
