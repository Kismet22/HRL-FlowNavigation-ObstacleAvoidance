"""Zero-shot cylinder-diameter generalization demos for the lightweight review package."""

import argparse
import os


def _build_diameter_case(case_name):
    import numpy as np

    base_config = {
        "state_dim": 6,
        "start_center": np.array([240.0, 64.0]),
        "target_center": np.array([160.0, 64.0]),
        "max_steps": 300,
        "subgoal_radius": 2.0,
        "max_ll_steps": 5,
        "switch_range": 8.0,
        "high_model_path": "./models/exp/hrl/free/dim6_switch/5.pth",
        "low_model_path": "./models/extra_exp_1_1_a8/r=2/low/1.pth",
        "agent_major_axis": 8.0,
        "u_inf": 1.0,
    }

    if case_name == "d8":
        return {
            **base_config,
            "case_name": "d8",
            "video_dir": "./outputs/navigation_free_d8/video_frames",
            "cylinder_diameter": 8.0,
            "flow_reference_diameter": 8.0,
            "reynolds_number": 250,
        }

    if case_name == "d32":
        return {
            **base_config,
            "case_name": "d32",
            "video_dir": "./outputs/navigation_free_d32/video_frames",
            "cylinder_diameter": 32.0,
            "flow_reference_diameter": 32.0,
            "reynolds_number": 1000,
        }

    raise ValueError(f"Unsupported bundled diameter case: {case_name}")


def run_diameter_demo(case_name="d8", flow_id=1):
    import numpy as np

    from my_ppo_net_1 import Classic_PPO
    from env_new.env_benchmark_navigation import BenchmarkNavigationEnv
    from test_support import compute_subgoal, select_low_level_action

    if int(flow_id) != 1:
        raise ValueError(
            "The lightweight review demo only bundles flow_id=1 for diameter generalization. "
            f"Got flow_id={flow_id}."
        )

    config = _build_diameter_case(case_name)
    os.makedirs(config["video_dir"], exist_ok=True)

    print("============================================================================================")
    print(
        f"[REVIEW DEMO] navigation task=free | case={case_name} | flow_id={flow_id} | "
        f"D={config['cylinder_diameter']:g} | Re={config['reynolds_number']}"
    )

    parser_1 = argparse.ArgumentParser()
    args_1, _ = parser_1.parse_known_args([])
    args_1.action_interval = 10

    env = BenchmarkNavigationEnv(
        args_1,
        max_step=config["max_steps"],
        start_center=config["start_center"],
        target_center=config["target_center"],
        start_position=None,
        target_position=None,
        _include_flow=True,
        _plot_flow=True,
        _proccess_flow=False,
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
        _obstacle_avoid=False,
        _theta_mode=False,
        _is_switch=False,
        u_clip=15.0,
        v_clip=15.0,
        _test_info=False,
        video_dir=config["video_dir"],
        _near_mode=False,
        _fov=np.pi,
        plot_mode="full",
        _u_inf=config["u_inf"],
        _server_sketch_dir="PinballCFD_server_new",
        _use_cylinder_specific_init_dirs=True,
        _cylinder_diameter=config["cylinder_diameter"],
        _flow_reference_diameter=config["flow_reference_diameter"],
        _agent_major_axis=config["agent_major_axis"],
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
        _Re=config["reynolds_number"],
        _u_inf=config["u_inf"],
        _cylinder_diameter=config["cylinder_diameter"],
        _flow_reference_diameter=config["flow_reference_diameter"],
        _agent_major_axis=config["agent_major_axis"],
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
                f"[diameter:{case_name}] fallback to target | step={t} | "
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
                f"[diameter:{case_name}] hl_step={hl_step} | "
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
        f"[diameter:{case_name}] finished | total_steps={t} | "
        f"end_state={env.end_state} | target={env.target_position}"
    )
    env.close()


def main():
    parser = argparse.ArgumentParser(
        description="Zero-shot cylinder-diameter generalization review demos."
    )
    parser.add_argument(
        "--case",
        type=str,
        choices=["d8", "d32"],
        default="d8",
        help="Bundled cylinder-diameter case to visualize.",
    )
    parser.add_argument(
        "--flow-id",
        type=int,
        default=1,
        help="Bundled flow id. The lightweight review demo currently includes only flow_id=1.",
    )
    args = parser.parse_args()
    run_diameter_demo(case_name=args.case, flow_id=args.flow_id)


if __name__ == "__main__":
    main()
