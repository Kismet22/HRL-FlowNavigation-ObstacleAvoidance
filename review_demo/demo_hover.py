"""Hover-only demo for the lightweight review package."""

import argparse


def run_hover_demo(flow_id=1):
    import numpy as np

    from my_ppo_net_1 import Classic_PPO
    from env_new.env_legacy_experiment_navigation import LegacyExperimentNavigationEnv
    from test_support import get_joint_model_path

    if int(flow_id) != 1:
        raise ValueError(
            "The lightweight review demo only bundles flow_id=1. "
            f"Got flow_id={flow_id}."
        )

    print("============================================================================================")
    print(f"[REVIEW DEMO] hover | flow_id={flow_id}")

    parser_1 = argparse.ArgumentParser()
    args_1, _ = parser_1.parse_known_args([])
    args_1.action_interval = 10

    hover_position = np.array([180.0, 32.0])
    env = LegacyExperimentNavigationEnv(
        args_1,
        max_step=180,
        start_center=np.array([220.0, 64.0]),
        target_center=np.array([64.0, 64.0]),
        start_position=None,
        target_position=None,
        _include_flow=True,
        _plot_flow=True,
        _proccess_flow=False,
        _plot_task="hovering",
        _random_range=32,
        _init_flow_num=int(flow_id),
        _pos_normalize=True,
        _is_test=True,
        _state_dim=6,
        _is_random=False,
        _set_random=1,
        _switch_range=1,
        u_range=15.0,
        v_range=15.0,
        _forward_only=False,
        _obstacle_avoid=False,
        _theta_mode=False,
        _is_switch=False,
        u_clip=15.0,
        v_clip=15.0,
        _test_info=False,
        video_dir="./outputs/hover/video_frames",
        _near_mode=False,
        _fov=np.pi,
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
    ppo_agent_lc.load_full(get_joint_model_path(8, 1, "low", 8.0))
    ppo_agent_lc.set_eval_mode(True)

    state, info = env.reset(
        _flow_init=int(flow_id),
        _start_position_init=hover_position,
        _target_position_init=hover_position,
        _hover_position=hover_position,
    )
    _ = (state, info)
    env.set_lc_target(hover_position)

    t = 0
    done = False
    while not done and t < 180:
        agent_pos = env.agent_pos.copy()
        state_14 = env.state_14.copy()
        state_14[3] = hover_position[0] - agent_pos[0]
        state_14[4] = hover_position[1] - agent_pos[1]
        low_state = state_14[:6]

        low_action = ppo_agent_lc.select_action(low_state)
        state, reward, terminated, truncated, info = env.step(low_action)
        _ = (state, reward, info)
        done = terminated or truncated
        t += 1

    print(f"[hover] finished | total_steps={t} | end_state={env.end_state}")
    env.close()


def main():
    parser = argparse.ArgumentParser(description="Hover-only review demo.")
    parser.add_argument(
        "--flow-id",
        type=int,
        default=1,
        help="Bundled flow id. The minimal demo package currently includes only flow_id=1.",
    )
    args = parser.parse_args()
    run_hover_demo(flow_id=args.flow_id)


if __name__ == "__main__":
    main()
