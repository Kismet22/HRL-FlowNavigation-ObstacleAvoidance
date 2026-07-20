"""Trajectory-tracking demo for the lightweight review package."""

import argparse


def run_tracking_demo(flow_id=1):
    import numpy as np

    from my_ppo_net_1 import Classic_PPO
    from env_new.env_legacy_experiment_navigation import LegacyExperimentNavigationEnv
    from test_support import select_low_level_action

    if int(flow_id) != 1:
        raise ValueError(
            "The lightweight review demo only bundles flow_id=1. "
            f"Got flow_id={flow_id}."
        )

    print("============================================================================================")
    print(f"[REVIEW DEMO] tracking | flow_id={flow_id}")

    parser_1 = argparse.ArgumentParser()
    args_1, _ = parser_1.parse_known_args([])
    args_1.action_interval = 10

    def generate_figure8(fixed_point=(180, 64), a=50, b=20, n_points=220):
        t = np.linspace(0, 2 * np.pi, n_points)
        x = a * np.sin(t)
        y = b * np.sin(2 * t)
        traj = np.vstack((x, y)).T
        traj += np.array(fixed_point)
        return traj

    traj_points = generate_figure8()
    env = LegacyExperimentNavigationEnv(
        args_1,
        max_step=900,
        start_center=np.array([220.0, 64.0]),
        target_center=np.array([64.0, 64.0]),
        start_position=None,
        target_position=None,
        _include_flow=True,
        _plot_flow=True,
        _proccess_flow=False,
        _plot_task="tracking",
        _random_range=32,
        _init_flow_num=int(flow_id),
        _pos_normalize=True,
        _is_test=True,
        _state_dim=6,
        _is_random=False,
        _set_random=1,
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
        video_dir="./outputs/tracking/video_frames",
        _near_mode=False,
        _fov=np.pi,
        custom_trajectory=traj_points,
        plot_mode="full",
    )

    ppo_agent_lc = Classic_PPO(
        6,
        env.lc_action_space.shape[0],
        lr_actor=1e-4,
        lr_critic=2e-4,
        gamma=0.99,
        K_epochs=40,
        eps_clip=0.2,
        has_continuous_action_space=True,
        action_std_init=0.04,
        continuous_action_output_scale=(env.lc_action_space.high - env.lc_action_space.low) / 2.0,
        continuous_action_output_bias=(env.lc_action_space.high + env.lc_action_space.low) / 2.0,
    )
    ppo_agent_lc.load_full("./models/exp/lc_dim6.pth")
    ppo_agent_lc.set_eval_mode(True)

    state, info = env.reset(
        _flow_init=int(flow_id),
        _start_position_init=traj_points[0],
        _target_position_init=traj_points[1],
    )
    _ = (state, info)
    env.set_traj(traj_points)

    t = 0
    phase_step = 1
    done = False
    while not done and t < 900:
        target_position = env.target_position.copy()
        agent_position = env.agent_pos.copy()
        env.set_lc_target(target_position)

        state_14 = env.state_14.copy()
        state_14[3] = target_position[0] - agent_position[0]
        state_14[4] = target_position[1] - agent_position[1]
        low_state = state_14[:6]

        desired_speed = min(6.0, max(0.0, float(np.linalg.norm(low_state[3:5]))))
        low_action = select_low_level_action(
            env=env,
            low_level_mode="rl",
            low_state=low_state,
            ppo_agent_lc=ppo_agent_lc,
            desired_speed=desired_speed,
        )

        state, reward, terminated, truncated, info = env.step(low_action)
        _ = (state, reward, truncated, info)
        t += 1

        if terminated:
            phase_step += 1
            if phase_step < len(traj_points):
                env.set_target(traj_points[phase_step])
            else:
                done = True

    print(f"[tracking] finished | total_steps={t} | end_state={env.end_state}")
    env.close()


def main():
    parser = argparse.ArgumentParser(description="Tracking review demo.")
    parser.add_argument(
        "--flow-id",
        type=int,
        default=1,
        help="Bundled flow id. The minimal demo package currently includes only flow_id=1.",
    )
    args = parser.parse_args()
    run_tracking_demo(flow_id=args.flow_id)


if __name__ == "__main__":
    main()
