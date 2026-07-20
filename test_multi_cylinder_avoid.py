import argparse
import atexit
import csv
import os
import pickle
import random

import numpy as np
from termcolor import colored

from env_new.env_multi_cylinder_navigation import MultiCylinderNavigationEnv
from repo_paths import resolve_existing_path, resolve_model_path
from test import (
    Classic_PPO,
    get_joint_model_path,
    register_env_cleanup,
)


def serialize_action_like(value):
    if value is None:
        return None
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def get_subgoal_hrl(env, ppo_agent_hl, state, agent_position, subgoal_radius):
    use_fallback = env.d_2_target < 8
    high_action = ppo_agent_hl.select_action(state)
    if use_fallback:
        vec = env.target_position - agent_position
        angle = np.arctan2(vec[1], vec[0])
        radius = np.linalg.norm(vec)
    else:
        vec = high_action / (np.linalg.norm(high_action) + 1e-6)
        angle = np.arctan2(vec[1], vec[0])
        radius = subgoal_radius

    x = agent_position[0] + radius * np.cos(angle)
    y = agent_position[1] + radius * np.sin(angle)
    return x, y, high_action


def get_subgoal_heading(env, state, agent_position):
    vec = env.target_position - agent_position
    angle = np.arctan2(vec[1], vec[0])
    radius = min(2.0, np.linalg.norm(vec))

    barricade = state[6:8] if len(state) >= 9 else None
    direction = state[8] if len(state) >= 9 else 0.0
    if barricade is not None and abs(direction) > 1e-6 and np.linalg.norm(barricade) > 1e-6:
        dx, dy = barricade
        tangent = np.array([dy, -dx]) * np.sign(direction)
        tangent /= np.linalg.norm(tangent) + 1e-8
        x = agent_position[0] + radius * tangent[0]
        y = agent_position[1] + radius * tangent[1]
        return x, y, np.arctan2(tangent[1], tangent[0])

    x = agent_position[0] + radius * np.cos(angle)
    y = agent_position[1] + radius * np.sin(angle)
    return x, y, angle


def build_high_level_model_path(state_dim_mode, fov_angle, model_id, explicit_path=None):
    if explicit_path is not None:
        return resolve_existing_path(explicit_path)
    return resolve_model_path(
        f"./models/exp/hrl/avoid/dim{state_dim_mode}/a15+fov{fov_angle}_{model_id}.pth"
    )


def format_name_token(value):
    if isinstance(value, float):
        if abs(value - round(value)) < 1e-6:
            return str(int(round(value)))
        return f"{value:g}".replace(".", "p")
    return str(value)


def build_multi_cylinder_output_stem(
    control_mode,
    model_id,
    random_seed,
    test_re,
    test_u_inf,
    cylinder_diameter,
    flow_reference_diameter,
    agent_major_axis,
):
    stem = (
        f"mcavoid_{control_mode.lower()}_rl"
        f"_m{model_id}_s{random_seed}"
        f"_re{int(test_re)}_u{format_name_token(float(test_u_inf))}"
        f"_d{format_name_token(float(cylinder_diameter))}"
        f"_fd{format_name_token(float(flow_reference_diameter))}"
        f"_a{format_name_token(float(agent_major_axis))}"
    )
    return stem


def evaluate_layout(
    env,
    control_mode,
    ppo_agent_hl,
    ppo_agent_lc,
    test_re,
    test_u_inf,
    cylinder_diameter,
    flow_reference_diameter,
    agent_major_axis,
    episodes,
    save_traj,
    output_stem,
    random_seed_base,
    layout_index,
    requested_flow_id=None,
):
    os.makedirs("./Experiment", exist_ok=True)
    layout_tag = env._get_flow_layout_dirname()
    csv_path = f"./Experiment/{output_stem}_{layout_tag}.csv"
    csv_header = [
        "Episode",
        "Flow_Episode",
        "Flow_Layout_Dir",
        "Real_Cylinder_Count",
        "Available_Flow_IDs",
        "Start_X",
        "Start_Y",
        "Target_X",
        "Target_Y",
        "Flow_ID",
        "Re",
        "End_State",
        "End_Angle",
        "End_Time",
        "Low_Level_Mode",
    ]

    if not os.path.exists(csv_path):
        with open(csv_path, mode="w", newline="") as csv_file:
            csv.writer(csv_file).writerow(csv_header)

    traj_pickle_path = None
    subtarget_pickle_path = None
    if save_traj:
        traj_pickle_path = f"./Experiment/{output_stem}_{layout_tag}_traj.pkl"
        subtarget_pickle_path = f"./Experiment/{output_stem}_{layout_tag}_subtargets.pkl"

    max_ep_len = int(getattr(env, "t_step_max", 750)) + 20
    subgoal_radius = 2
    max_ll_steps = 5
    subgoal_threshold = 1

    success_times = 0
    collide_times = 0
    timeout_times = 0
    outbound_times = 0
    count_time = []

    flow_ids_to_run = [requested_flow_id] if requested_flow_id is not None else list(env.available_flow_ids)

    if len(flow_ids_to_run) == 0:
        raise ValueError(f"No available flow ids found for layout {layout_tag}")

    global_episode_idx = 0
    for flow_init in flow_ids_to_run:
        flow_init = int(flow_init)
        derived_seed = int(random_seed_base) * 1000003 + int(layout_index) * 1009 + flow_init
        np.random.seed(derived_seed)
        random.seed(derived_seed)

        flow_success_times = 0
        flow_collide_times = 0
        flow_timeout_times = 0
        flow_outbound_times = 0

        print(
            f"[{layout_tag}] flow_id={flow_init} | episodes={episodes} | random_seed={derived_seed}"
        )

        for flow_episode_idx in range(episodes):
            episode_idx = global_episode_idx
            global_episode_idx += 1

            state, info = env.reset(
                _flow_init=flow_init,
                _verbose=True,
                _Re=test_re,
                _u_inf=test_u_inf,
                _cylinder_diameter=cylinder_diameter,
                _flow_reference_diameter=flow_reference_diameter,
                _agent_major_axis=agent_major_axis,
            )

            agent_position = env.agent_pos.copy()
            start_position = agent_position.copy()
            state_14 = env.state_14.copy()
            done = False
            step_idx = 0
            episode_traj = []
            episode_subtargets = []

            while not done and step_idx < max_ep_len:
                if control_mode == "HEADING":
                    lc_x, lc_y, high_action = get_subgoal_heading(env, state, agent_position)
                else:
                    lc_x, lc_y, high_action = get_subgoal_hrl(
                        env=env,
                        ppo_agent_hl=ppo_agent_hl,
                        state=state,
                        agent_position=agent_position,
                        subgoal_radius=subgoal_radius,
                    )

                subgoal_index = len(episode_subtargets)
                if save_traj:
                    episode_subtargets.append(
                        {
                            "subgoal_index": subgoal_index,
                            "step": step_idx,
                            "agent_x": float(agent_position[0]),
                            "agent_y": float(agent_position[1]),
                            "target_x": float(env.target_position[0]),
                            "target_y": float(env.target_position[1]),
                            "lc_target_x": float(lc_x),
                            "lc_target_y": float(lc_y),
                            "high_action": serialize_action_like(high_action),
                        }
                    )

                env.set_lc_target([lc_x, lc_y])
                ll_step = 0
                while ll_step < max_ll_steps:
                    low_state = state_14.copy()
                    low_state[3] = lc_x - agent_position[0]
                    low_state[4] = lc_y - agent_position[1]
                    low_state = low_state[:6]

                    low_action = env.clip_action(ppo_agent_lc.select_action(low_state))

                    state, reward, terminated, truncated, info = env.step(low_action)
                    done = terminated or truncated
                    agent_position = env.agent_pos.copy()
                    state_14 = env.state_14.copy()

                    if save_traj:
                        episode_traj.append(
                            {
                                "step": step_idx,
                                "subgoal_index": subgoal_index,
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

                    distance_to_subgoal = np.linalg.norm(agent_position - np.array([lc_x, lc_y]))
                    step_idx += 1
                    ll_step += 1
                    if distance_to_subgoal < subgoal_threshold or done:
                        break

            if env.end_state == "success":
                success_times += 1
                flow_success_times += 1
                count_time.append(env.step_counter * env.dt)
            elif env.end_state == "collide":
                collide_times += 1
                flow_collide_times += 1
            elif env.end_state == "outbound":
                outbound_times += 1
                flow_outbound_times += 1
            elif env.end_state == "timelimit":
                timeout_times += 1
                flow_timeout_times += 1

            row = [
                episode_idx,
                flow_episode_idx,
                layout_tag,
                int(info.get("real_cylinder_count", env.real_cylinder_count)),
                ",".join(str(candidate_flow_id) for candidate_flow_id in env.available_flow_ids),
                float(start_position[0]),
                float(start_position[1]),
                float(env.target_position[0]),
                float(env.target_position[1]),
                int(env.flow_init),
                int(env.re),
                env.end_state,
                float(env.angle),
                int(step_idx),
                "rl",
            ]

            with open(csv_path, mode="a", newline="") as csv_file:
                csv.writer(csv_file).writerow(row)

            if save_traj:
                with open(traj_pickle_path, "ab") as traj_file:
                    pickle.dump(episode_traj, traj_file)
                    traj_file.flush()
                    os.fsync(traj_file.fileno())
                with open(subtarget_pickle_path, "ab") as subtarget_file:
                    pickle.dump(
                        {
                            "episode": episode_idx,
                            "flow_episode": flow_episode_idx,
                            "layout_dir": layout_tag,
                            "flow_id": int(env.flow_init),
                            "subtargets": episode_subtargets,
                        },
                        subtarget_file,
                    )
                    subtarget_file.flush()
                    os.fsync(subtarget_file.fileno())

        print(
            f"[{layout_tag}] flow_id={flow_init} summary: "
            f"success={flow_success_times}, collide={flow_collide_times}, "
            f"outbound={flow_outbound_times}, timeout={flow_timeout_times}"
        )

    print(f"==== {layout_tag} Results ====")
    print(colored(f"**** Test: {global_episode_idx} ****", "white"))
    print(colored(f"**** Collision: {collide_times} ****", "yellow"))
    print(colored(f"**** Success: {success_times} ****", "green"))
    print(colored(f"**** OutBound: {outbound_times} ****", "red"))
    print(colored(f"**** TimeOut: {timeout_times} ****", "blue"))
    print(f"Average Time: {np.mean(count_time) if count_time else float('nan')}")
    print(f"Saved test results to {csv_path}")
    if save_traj:
        print(f"Saved trajectories to {traj_pickle_path}")
        print(f"Saved sub-target sequences to {subtarget_pickle_path}")


def success_rate_test_multi_cylinder(
    control_mode="HRL",
    _id_in=1,
    layout_dirs=None,
    _u_inf=1.0,
    save_traj=False,
    high_model_path=None,
    high_model_id=1,
    test_re=500,
    cylinder_diameter=16.0,
    flow_reference_diameter=16.0,
    agent_major_axis=8.0,
    episodes=None,
    flow_id=None,
):
    assert control_mode in ["HRL", "HEADING", "JOINT"]

    if layout_dirs is None or len(layout_dirs) == 0:
        layout_dirs = ["cylinder_4", "cylinder_5"]

    cylinder_diameter = float(cylinder_diameter)
    flow_reference_diameter = float(flow_reference_diameter)
    agent_major_axis = float(agent_major_axis)
    test_re = int(test_re)
    if cylinder_diameter <= 0 or flow_reference_diameter <= 0 or agent_major_axis <= 0:
        raise ValueError("cylinder_diameter, flow_reference_diameter and agent_major_axis must be positive.")
    if test_re <= 0:
        raise ValueError("test_re must be positive.")
    high_model_id = int(high_model_id)
    if high_model_id not in (1, 2, 3, 4, 5):
        raise ValueError(f"high_model_id must be one of 1-5, got {high_model_id}")

    parser = argparse.ArgumentParser()
    args_1, _ = parser.parse_known_args()
    args_1.action_interval = 10

    has_continuous_action_space = True
    k_epochs = 40
    eps_clip = 0.2
    gamma = 0.99
    lr_actor = 0.0001
    lr_critic = 0.0002
    action_std_4_test = 0.04

    random_seed = _id_in
    np.random.seed(random_seed)

    state_dim_mode = 10
    lc_state_dim = 6
    force_range = 15.0
    force_clip = 15.0
    fov_angle = 180
    video_dir = "./Video_HRL/video_frames"
    start_center = np.array([220.0, 64.0])
    target_center = np.array([64.0, 64.0])
    random_range = 32
    switch_range = 8
    default_max_steps = 750
    use_test_mode = bool(save_traj)
    requested_flow_id = None if flow_id is None else int(flow_id)
    if save_traj:
        episodes_per_flow = 20 if episodes is None else int(episodes)
    else:
        episodes_per_flow = 200 if episodes is None else int(episodes)

    model_id = high_model_id
    lc_id = 2
    ppo_path_hl = build_high_level_model_path(
        state_dim_mode=state_dim_mode,
        fov_angle=fov_angle,
        model_id=model_id,
        explicit_path=high_model_path,
    )
    if control_mode == "JOINT":
        ppo_path_lc = get_joint_model_path(
            subgoal_radius=2,
            model_id=lc_id,
            level="low",
            agent_major_axis=agent_major_axis,
            cylinder_diameter=cylinder_diameter,
            flow_reference_diameter=flow_reference_diameter,
            reynolds_number=test_re,
        )
    else:
        ppo_path_lc = resolve_model_path("./models/exp/lc_dim6.pth")

    output_stem = build_multi_cylinder_output_stem(
        control_mode=control_mode,
        model_id=model_id,
        random_seed=random_seed,
        test_re=test_re,
        test_u_inf=float(_u_inf),
        cylinder_diameter=cylinder_diameter,
        flow_reference_diameter=flow_reference_diameter,
        agent_major_axis=agent_major_axis,
    )

    print("============================================================================================")
    print(
        f"==== Multi-Cylinder Avoidance | Control Mode: {control_mode} | "
        f"Low Level: rl | Layouts: {layout_dirs} | "
        f"Re: {test_re} | u_inf: {float(_u_inf):g} | "
        f"HighModelID={model_id} | "
        f"Geometry: D={cylinder_diameter:g}, D_ref={flow_reference_diameter:g}, A={agent_major_axis:g} | "
        f"Episodes/flow={episodes_per_flow} ===="
    )

    ppo_agent_hl = None
    ppo_agent_lc = None

    for layout_index, layout_dir in enumerate(layout_dirs):
        layout_max_steps = 1500 if str(layout_dir).strip() == "cylinder_5" else default_max_steps
        env = MultiCylinderNavigationEnv(
            args_1,
            max_step=layout_max_steps,
            start_center=start_center,
            target_center=target_center,
            start_position=None,
            target_position=None,
            _include_flow=False,
            _plot_flow=False,
            _proccess_flow=False,
            _random_range=random_range,
            _init_flow_num=0,
            _pos_normalize=True,
            _is_test=use_test_mode,
            _state_dim=state_dim_mode,
            _is_random=False,
            _set_random=random_seed,
            _switch_range=switch_range,
            u_range=force_range,
            v_range=force_range,
            _forward_only=False,
            _obstacle_avoid=True,
            _theta_mode=False,
            _is_switch=False,
            u_clip=force_clip,
            v_clip=force_clip,
            _test_info=False,
            video_dir=video_dir,
            _near_mode=False,
            _fov=np.pi,
            _self_center=False,
            _u_inf=float(_u_inf),
            _server_sketch_dir="PinballCFD_server_new",
            _use_cylinder_specific_init_dirs=False,
            _cylinder_diameter=cylinder_diameter,
            _flow_reference_diameter=flow_reference_diameter,
            _agent_major_axis=agent_major_axis,
            _flow_layout_dir=layout_dir,
        )
        cleanup_env = register_env_cleanup(env)

        print(
            f"[{layout_dir}] available flow ids: {env.available_flow_ids} "
            f"| requested flow id: {requested_flow_id if requested_flow_id is not None else 'random'} "
            f"| max_steps: {layout_max_steps}"
        )

        if ppo_agent_hl is None:
            state_dim = env.observation_space.shape[0]
            action_dim = env.action_space.shape[0]
            action_output_scale = (env.action_space.high - env.action_space.low) / 2.0
            action_output_bias = (env.action_space.high + env.action_space.low) / 2.0
            ppo_agent_hl = Classic_PPO(
                state_dim,
                action_dim,
                lr_actor,
                lr_critic,
                gamma,
                k_epochs,
                eps_clip,
                has_continuous_action_space,
                action_std_init=action_std_4_test,
                continuous_action_output_scale=action_output_scale,
                continuous_action_output_bias=action_output_bias,
            )
            ppo_agent_hl.load_full(ppo_path_hl)
            ppo_agent_hl.set_eval_mode(True)

            lc_action_dim = env.lc_action_space.shape[0]
            lc_action_output_scale = (env.lc_action_space.high - env.lc_action_space.low) / 2.0
            lc_action_output_bias = (env.lc_action_space.high + env.lc_action_space.low) / 2.0
            ppo_agent_lc = Classic_PPO(
                lc_state_dim,
                lc_action_dim,
                lr_actor,
                lr_critic,
                gamma,
                k_epochs,
                eps_clip,
                has_continuous_action_space,
                action_std_init=action_std_4_test,
                continuous_action_output_scale=lc_action_output_scale,
                continuous_action_output_bias=lc_action_output_bias,
            )
            ppo_agent_lc.load_full(ppo_path_lc)
            ppo_agent_lc.set_eval_mode(True)

        try:
            evaluate_layout(
                env=env,
                control_mode=control_mode,
                ppo_agent_hl=ppo_agent_hl,
                ppo_agent_lc=ppo_agent_lc,
                test_re=test_re,
                test_u_inf=float(_u_inf),
                cylinder_diameter=cylinder_diameter,
                flow_reference_diameter=flow_reference_diameter,
                agent_major_axis=agent_major_axis,
                episodes=episodes_per_flow,
                save_traj=save_traj,
                output_stem=output_stem,
                random_seed_base=random_seed,
                layout_index=layout_index,
                requested_flow_id=requested_flow_id,
            )
        finally:
            env.close()
            try:
                atexit.unregister(cleanup_env)
            except Exception:
                pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Avoidance evaluation for saved/cylinder_4 and saved/cylinder_5 multi-cylinder flow folders."
    )
    parser.add_argument("--control", type=str, choices=["HRL", "HEADING", "JOINT"], default="HRL")
    parser.add_argument("--id", type=int, default=1, help="Random seed used for episode sampling.")
    parser.add_argument("--layout-dirs", nargs="+", default=["cylinder_4", "cylinder_5"])
    parser.add_argument("--u-inf", type=float, default=1.0)
    parser.add_argument("--re", type=int, default=500)
    parser.add_argument("--save-traj", action="store_true")
    parser.add_argument("--high-model-path", type=str, default=None)
    parser.add_argument(
        "--model-id",
        type=int,
        choices=[1, 2, 3, 4, 5],
        default=1,
        help="High-level model id used to select ./models/exp/hrl/avoid/dim10/a15+fov180_<id>.pth",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=None,
        help="Episode count per flow id. Defaults to 200, or 20 with --save-traj.",
    )
    parser.add_argument(
        "--flow-id",
        type=int,
        default=None,
        help="Optional fixed flow id inside each chosen layout dir. If omitted, all available flow ids in each layout are evaluated.",
    )
    parser.add_argument("--cylinder-diameter", type=float, default=16.0)
    parser.add_argument("--flow-reference-diameter", type=float, default=16.0)
    parser.add_argument("--agent-major-axis", type=float, default=8.0)
    cli_args = parser.parse_args()

    success_rate_test_multi_cylinder(
        control_mode=cli_args.control,
        _id_in=cli_args.id,
        layout_dirs=cli_args.layout_dirs,
        _u_inf=cli_args.u_inf,
        save_traj=cli_args.save_traj,
        high_model_path=cli_args.high_model_path,
        high_model_id=cli_args.model_id,
        test_re=cli_args.re,
        cylinder_diameter=cli_args.cylinder_diameter,
        flow_reference_diameter=cli_args.flow_reference_diameter,
        agent_major_axis=cli_args.agent_major_axis,
        episodes=cli_args.episodes,
        flow_id=cli_args.flow_id,
    )
