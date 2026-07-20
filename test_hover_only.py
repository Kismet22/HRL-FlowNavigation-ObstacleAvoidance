"""Standalone hover-only evaluation for the low-level controller."""

import argparse


def run_hover_only_test(_id_in=1):
    import numpy as np
    from my_ppo_net_1 import Classic_PPO
    from env_new.env_legacy_experiment_navigation import LegacyExperimentNavigationEnv
    from test_support import get_joint_model_path

    print("============================================================================================")
    print(f"========== HOVER ONLY TEST, seed={_id_in} ==========")

    parser_1 = argparse.ArgumentParser()
    args_1, _ = parser_1.parse_known_args()
    args_1.action_interval = 10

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
    switch_range = 1
    force_clip = force_range = 15.0
    _is_avoid = False

    max_steps = 250
    hover_position = np.array([180.0, 32.0])
    video_dir = "./0201_EXP_Hovering/video_frames"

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
        _plot_task="hovering",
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
    base_subgoal_radius = 8
    lc_id = 1
    low_model_path = get_joint_model_path(base_subgoal_radius, lc_id, "low", 8.0)
    ppo_agent_lc.load_full(low_model_path)
    ppo_agent_lc.set_eval_mode(True)

    state, info = env.reset(
        _start_position_init=hover_position,
        _target_position_init=hover_position,
        _hover_position=hover_position,
    )
    _ = (state, info)
    env.set_lc_target(hover_position)

    t = 0
    done = False
    while not done and t < max_steps:
        agent_pos = env.agent_pos
        state_14 = env.state_14.copy()
        state_14[3] = hover_position[0] - agent_pos[0]
        state_14[4] = hover_position[1] - agent_pos[1]
        low_state = state_14[:6]

        low_action = ppo_agent_lc.select_action(low_state)
        state, reward, terminated, truncated, info = env.step(low_action)
        _ = (state, reward, info)
        done = terminated or truncated
        t += 1

    env.close()
    print("Hover steps:", t)


def main():
    parser = argparse.ArgumentParser(description="Standalone hover-only low-level evaluation.")
    parser.add_argument("--id", type=int, default=1, help="Random seed or flow identifier.")
    args = parser.parse_args()
    run_hover_only_test(_id_in=args.id)


if __name__ == "__main__":
    main()
