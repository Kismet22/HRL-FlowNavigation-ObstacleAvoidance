"""Single-rollout navigation demo for the lightweight review package."""

import argparse
import os


def _build_navigation_config(task_name, variant_name):
    import numpy as np

    if task_name == "avoid" and variant_name == "base":
        return {
            "state_dim": 10,
            "start_center": np.array([220.0, 64.0]),
            "target_center": np.array([64.0, 64.0]),
            "max_steps": 600,
            "subgoal_radius": 2.0,
            "max_ll_steps": 5,
            "switch_range": 8.0,
            "high_model_path": "./models/exp/hrl/avoid/dim10/a15+fov180_1.pth",
            "low_model_path": "./models/extra_exp_1_1_a8/r=2/low/1.pth",
            "video_dir": "./outputs/navigation_avoid/video_frames",
            "add_virtual_cylinders": False,
            "custom_cylinders": None,
        }

    if task_name == "avoid" and variant_name == "virtual":
        return {
            "state_dim": 10,
            "start_center": np.array([220.0, 64.0]),
            "target_center": np.array([64.0, 64.0]),
            "max_steps": 600,
            "subgoal_radius": 2.0,
            "max_ll_steps": 5,
            "switch_range": 8.0,
            "high_model_path": "./models/exp/hrl/avoid/dim10/a15+fov180_1.pth",
            "low_model_path": "./models/extra_exp_1_1_a8/r=2/low/1.pth",
            "video_dir": "./outputs/navigation_avoid_virtual/video_frames",
            "add_virtual_cylinders": True,
            "custom_cylinders": [(160, 64), (160, 108), (160, 16)],
        }

    if task_name == "free" and variant_name == "base":
        return {
            "state_dim": 6,
            "start_center": np.array([240.0, 64.0]),
            "target_center": np.array([160.0, 64.0]),
            "max_steps": 300,
            "subgoal_radius": 2.0,
            "max_ll_steps": 5,
            "switch_range": 8.0,
            "high_model_path": "./models/exp/hrl/free/dim6_switch/5.pth",
            "low_model_path": "./models/extra_exp_1_1_a8/r=2/low/1.pth",
            "video_dir": "./outputs/navigation_free/video_frames",
            "add_virtual_cylinders": False,
            "custom_cylinders": None,
        }

    raise ValueError(f"Unsupported navigation config: task={task_name}, variant={variant_name}")


def run_navigation_demo(task="avoid", flow_id=1, variant="base"):
    import numpy as np

    from my_ppo_net_1 import Classic_PPO
    from env_new.env_legacy_experiment_navigation import LegacyExperimentNavigationEnv
    from test_support import compute_subgoal, select_low_level_action

    if int(flow_id) != 1:
        raise ValueError(
            "The lightweight review demo only bundles flow_id=1. "
            f"Got flow_id={flow_id}."
        )

    if task == "free" and variant != "base":
        raise ValueError("Free-navigation demo only supports variant='base'.")

    config = _build_navigation_config(task, variant)
    os.makedirs(config["video_dir"], exist_ok=True)

    print("============================================================================================")
    print(
        f"[REVIEW DEMO] navigation task={task} | variant={variant} | "
        f"flow_id={flow_id} | state_dim={config['state_dim']}"
    )

    parser_1 = argparse.ArgumentParser()
    args_1, _ = parser_1.parse_known_args([])
    args_1.action_interval = 10

    env = LegacyExperimentNavigationEnv(
        args_1,
        max_step=config["max_steps"],
        start_center=config["start_center"],
        target_center=config["target_center"],
        start_position=None,
        target_position=None,
        _include_flow=True,
        _plot_flow=True,
        _proccess_flow=False,
        _plot_task="navigation",
        _random_range=32,
        _init_flow_num=int(flow_id),
        _pos_normalize=True,
        _is_test=True,
        _state_dim=config["state_dim"],
        _is_random=False,
        _set_random=1,
        _switch_range=int(config["switch_range"]),
        u_range=15.0,
        v_range=15.0,
        _forward_only=False,
        _obstacle_avoid=(task == "avoid"),
        _theta_mode=False,
        _is_switch=False,
        u_clip=15.0,
        v_clip=15.0,
        _test_info=False,
        video_dir=config["video_dir"],
        _near_mode=False,
        _fov=np.pi,
        plot_mode="full",
    )

    ppo_agent_hl = Classic_PPO(
        env.observation_space.shape[0],
        env.action_space.shape[0],
        lr_actor=1e-4,
        lr_critic=2e-4,
        gamma=0.99,
        K_epochs=40,
        eps_clip=0.2,
        has_continuous_action_space=True,
        action_std_init=0.04,
        continuous_action_output_scale=(env.action_space.high - env.action_space.low) / 2.0,
        continuous_action_output_bias=(env.action_space.high + env.action_space.low) / 2.0,
    )
    ppo_agent_hl.load_full(config["high_model_path"])
    ppo_agent_hl.set_eval_mode(True)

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
    ppo_agent_lc.load_full(config["low_model_path"])
    ppo_agent_lc.set_eval_mode(True)

    state, info = env.reset(
        _flow_init=int(flow_id),
        _start_position_init=config["start_center"],
        _target_position_init=config["target_center"],
        _add_virtual_cylinders=config["add_virtual_cylinders"],
        _custom_cylinders=config["custom_cylinders"],
    )
    _ = info
    state_14 = env.state_14.copy()
    agent_position = env.agent_pos.copy()
    target_position = env.target_position.copy()

    max_ep_len = config["max_steps"] + 20
    t = 0
    hl_step = 0
    done = False

    while not done and t < max_ep_len:
        if env.d_2_target < config["switch_range"]:
            vec_to_target = target_position - agent_position
            angle_to_use = np.arctan2(vec_to_target[1], vec_to_target[0])
            radius_to_use = np.linalg.norm(vec_to_target)
            print(
                f"[navigation:{task}] fallback to target | step={t} | "
                f"d2target={env.d_2_target:.2f}"
            )
        else:
            high_action = ppo_agent_hl.select_action(state)
            high_action = np.clip(high_action, env.low, env.high)
            vec = high_action / (np.linalg.norm(high_action) + 1e-6)
            angle_to_use = np.arctan2(vec[1], vec[0])
            radius_to_use = float(config["subgoal_radius"])
            hl_step += 1
            print(
                f"[navigation:{task}] hl_step={hl_step} | "
                f"subgoal_radius={radius_to_use:g} | action={high_action}"
            )

        lc_target_x, lc_target_y = compute_subgoal(
            pos=agent_position,
            angle=np.array([angle_to_use]),
            r=radius_to_use,
        )
        env.set_lc_target([lc_target_x, lc_target_y])

        ll_step = 0
        while ll_step < int(config["max_ll_steps"]):
            low_state = state_14.copy()
            low_state[3] = lc_target_x - agent_position[0]
            low_state[4] = lc_target_y - agent_position[1]
            low_state = low_state[:6]

            low_action = select_low_level_action(
                env=env,
                low_level_mode="rl",
                low_state=low_state,
                ppo_agent_lc=ppo_agent_lc,
            )
            state, reward, terminated, truncated, info = env.step(low_action)
            _ = reward
            done = terminated or truncated

            agent_position = env.agent_pos.copy()
            target_position = env.target_position.copy()
            state_14 = env.state_14.copy()
            t += 1
            ll_step += 1

            dist_to_subgoal = float(
                np.linalg.norm(agent_position - np.array([lc_target_x, lc_target_y]))
            )
            if dist_to_subgoal < 1.0 or done:
                break

        ppo_agent_hl.buffer.clear()
        ppo_agent_lc.buffer.clear()

    print(
        f"[navigation:{task}:{variant}] finished | total_steps={t} | "
        f"end_state={env.end_state} | target={env.target_position}"
    )
    env.close()


def main():
    parser = argparse.ArgumentParser(
        description="Lightweight navigation demo for the review package."
    )
    parser.add_argument(
        "--task",
        type=str,
        choices=["avoid", "free"],
        default="avoid",
        help="Choose obstacle avoidance or free navigation.",
    )
    parser.add_argument(
        "--variant",
        type=str,
        choices=["base", "virtual"],
        default="base",
        help="Navigation showcase variant. 'virtual' adds virtual cylinders to the avoidance task.",
    )
    parser.add_argument(
        "--flow-id",
        type=int,
        default=1,
        help="Bundled flow id. The minimal demo package currently includes only flow_id=1.",
    )
    args = parser.parse_args()
    run_navigation_demo(task=args.task, flow_id=args.flow_id, variant=args.variant)


if __name__ == "__main__":
    main()
