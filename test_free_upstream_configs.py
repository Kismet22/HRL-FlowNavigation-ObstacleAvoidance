import argparse
import atexit
import csv
import os
import pickle
import random

import numpy as np

try:
    from termcolor import colored
except ImportError:
    def colored(text, *_args, **_kwargs):
        return text

from env_new.env_benchmark_navigation import BenchmarkNavigationEnv
from my_ppo_net_1 import Classic_PPO
from repo_paths import resolve_model_path


FLOW_CONFIGS = {
    "16_16_8_re500": {
        "cylinder_diameter": 16.0,
        "flow_reference_diameter": 16.0,
        "agent_major_axis": 8.0,
        "re": 500,
    },
    "32_32_8_re1000": {
        "cylinder_diameter": 32.0,
        "flow_reference_diameter": 32.0,
        "agent_major_axis": 8.0,
        "re": 1000,
    },
    "8_8_8_re250": {
        "cylinder_diameter": 8.0,
        "flow_reference_diameter": 8.0,
        "agent_major_axis": 8.0,
        "re": 250,
    },
}

FLOW_CONFIG_ALIASES = {
    "16": "16_16_8_re500",
    "init_16": "16_16_8_re500",
    "16_16_8_re500": "16_16_8_re500",
    "32": "32_32_8_re1000",
    "init_32_1000": "32_32_8_re1000",
    "32_32_8_re100": "32_32_8_re1000",
    "32_32_8_re1000": "32_32_8_re1000",
    "8": "8_8_8_re250",
    "init_8_250": "8_8_8_re250",
    "8_8_8_re250": "8_8_8_re250",
}


def register_env_cleanup(env):
    def _cleanup():
        try:
            env.close()
        except Exception:
            pass

    atexit.register(_cleanup)
    return _cleanup


def normalize_flow_config_names(flow_config_names):
    normalized = []
    for name in flow_config_names:
        key = FLOW_CONFIG_ALIASES.get(str(name).strip())
        if key is None:
            raise ValueError(
                f"Unsupported flow config '{name}'. "
                f"Supported values: {sorted(FLOW_CONFIG_ALIASES.keys())}"
            )
        if key not in normalized:
            normalized.append(key)
    return normalized


def format_name_token(value):
    if isinstance(value, float):
        if abs(value - round(value)) < 1e-6:
            return str(int(round(value)))
        return f"{value:g}".replace(".", "p")
    return str(value)


def build_output_stem(model_id, random_seed, flow_config_name, test_u_inf):
    return (
        f"free_upstream_hrl_llrl_m{model_id}"
        f"_s{random_seed}"
        f"_cfg{flow_config_name}"
        f"_u{format_name_token(float(test_u_inf))}"
    )


def build_output_dir(save_traj):
    run_type = "trajectory_capture" if save_traj else "evaluation"
    return os.path.join(".", "Experiment", "free_upstream", run_type)


def serialize_action_like(value):
    if value is None:
        return None
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def build_high_model_path(model_id):
    return resolve_model_path(
        os.path.join(".", "models", "exp", "hrl", "free", "dim6", f"{int(model_id)}.pth")
    )


def build_low_model_path():
    return resolve_model_path(os.path.join(".", "models", "exp", "lc_dim6.pth"))


def get_subgoal_hrl(env, ppo_agent_hl, state, agent_position, subgoal_radius, switch_range):
    use_fallback = env.d_2_target < switch_range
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


def evaluate_flow_config(
    env,
    flow_config_name,
    flow_config,
    ppo_agent_hl,
    ppo_agent_lc,
    model_id,
    episodes,
    random_seed_base,
    config_index,
    save_traj,
    output_stem,
    test_u_inf,
    requested_flow_id=None,
):
    output_dir = build_output_dir(save_traj)
    os.makedirs(output_dir, exist_ok=True)
    layout_tag = env._get_flow_layout_dirname()
    csv_path = os.path.join(output_dir, f"{output_stem}.csv")
    csv_header = [
        "Episode",
        "Flow_Config",
        "Flow_Layout_Dir",
        "Start_X",
        "Start_Y",
        "Target_X",
        "Target_Y",
        "Flow_ID",
        "Re",
        "End_State",
        "End_Angle",
        "End_Time",
        "High_Model_ID",
        "Low_Level_Model",
        "Cylinder_Diameter",
        "Flow_Reference_Diameter",
        "Agent_Major_Axis",
        "u_inf",
    ]
    if not os.path.exists(csv_path):
        with open(csv_path, mode="w", newline="") as csv_file:
            csv.writer(csv_file).writerow(csv_header)

    traj_pickle_path = None
    subtarget_pickle_path = None
    if save_traj:
        traj_pickle_path = os.path.join(output_dir, f"{output_stem}_traj.pkl")
        subtarget_pickle_path = os.path.join(output_dir, f"{output_stem}_subtargets.pkl")

    max_ep_len = 320
    subgoal_radius = 2
    max_ll_steps = 5
    subgoal_threshold = 1
    switch_range = 8

    success_times = 0
    collide_times = 0
    timeout_times = 0
    outbound_times = 0
    count_time = []

    derived_seed = int(random_seed_base) * 1000003 + int(config_index) * 1009
    if requested_flow_id is not None:
        derived_seed += int(requested_flow_id)
    np.random.seed(derived_seed)
    random.seed(derived_seed)

    print(
        f"[{flow_config_name}] layout={layout_tag} | episodes={episodes} | "
        f"random_seed={derived_seed} | "
        f"flow_id={requested_flow_id if requested_flow_id is not None else 'random_each_episode'}"
    )

    for episode_idx in range(episodes):
        state, info = env.reset(
            _flow_init=requested_flow_id,
            _verbose=True,
            _Re=flow_config["re"],
            _u_inf=test_u_inf,
            _cylinder_diameter=flow_config["cylinder_diameter"],
            _flow_reference_diameter=flow_config["flow_reference_diameter"],
            _agent_major_axis=flow_config["agent_major_axis"],
        )

        agent_position = env.agent_pos.copy()
        start_position = agent_position.copy()
        state_14 = env.state_14.copy()
        done = False
        step_idx = 0
        episode_traj = []
        episode_subtargets = []

        while not done and step_idx < max_ep_len:
            lc_x, lc_y, high_action = get_subgoal_hrl(
                env=env,
                ppo_agent_hl=ppo_agent_hl,
                state=state,
                agent_position=agent_position,
                subgoal_radius=subgoal_radius,
                switch_range=switch_range,
            )

            subgoal_index = len(episode_subtargets)
            if save_traj:
                episode_subtargets.append(
                    {
                        "episode": episode_idx,
                        "subgoal_index": subgoal_index,
                        "step": step_idx,
                        "flow_config": flow_config_name,
                        "layout_dir": layout_tag,
                        "flow_id": int(env.flow_init),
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
                            "episode": episode_idx,
                            "step": step_idx,
                            "subgoal_index": subgoal_index,
                            "flow_config": flow_config_name,
                            "layout_dir": layout_tag,
                            "flow_id": int(env.flow_init),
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
            count_time.append(env.step_counter * env.dt)
        elif env.end_state == "collide":
            collide_times += 1
        elif env.end_state == "outbound":
            outbound_times += 1
        elif env.end_state == "timelimit":
            timeout_times += 1

        row = [
            episode_idx,
            flow_config_name,
            layout_tag,
            float(start_position[0]),
            float(start_position[1]),
            float(env.target_position[0]),
            float(env.target_position[1]),
            int(env.flow_init),
            int(env.re),
            env.end_state,
            float(env.angle),
            int(step_idx),
            int(model_id),
            "lc_dim6",
            float(flow_config["cylinder_diameter"]),
            float(flow_config["flow_reference_diameter"]),
            float(flow_config["agent_major_axis"]),
            float(test_u_inf),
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
                        "flow_config": flow_config_name,
                        "layout_dir": layout_tag,
                        "flow_id": int(env.flow_init),
                        "start_x": float(start_position[0]),
                        "start_y": float(start_position[1]),
                        "target_x": float(env.target_position[0]),
                        "target_y": float(env.target_position[1]),
                        "subtargets": episode_subtargets,
                    },
                    subtarget_file,
                )
                subtarget_file.flush()
                os.fsync(subtarget_file.fileno())

    print(f"==== {flow_config_name} Results ====")
    print(colored(f"**** Test: {episodes} ****", "white"))
    print(colored(f"**** Collision: {collide_times} ****", "yellow"))
    print(colored(f"**** Success: {success_times} ****", "green"))
    print(colored(f"**** OutBound: {outbound_times} ****", "red"))
    print(colored(f"**** TimeOut: {timeout_times} ****", "blue"))
    print(f"Average Time: {np.mean(count_time) if count_time else float('nan')}")
    print(f"Saved test results to {csv_path}")
    if save_traj:
        print(f"Saved trajectories to {traj_pickle_path}")
        print(f"Saved sub-target sequences to {subtarget_pickle_path}")


def run_free_upstream_test(
    model_id=1,
    flow_configs=None,
    random_seed=1,
    episodes=None,
    flow_id=None,
    u_inf=1.0,
    save_traj=False,
):
    if flow_configs is None or len(flow_configs) == 0:
        flow_configs = ["16_16_8_re500"]

    flow_config_names = normalize_flow_config_names(flow_configs)
    model_id = int(model_id)
    if model_id not in (1, 2, 3, 4, 5):
        raise ValueError(f"model_id must be one of 1-5, got {model_id}")
    episodes = 20 if save_traj and episodes is None else (500 if episodes is None else int(episodes))
    if episodes <= 0:
        raise ValueError(f"episodes must be positive, got {episodes}")
    requested_flow_id = None if flow_id is None else int(flow_id)
    if requested_flow_id is not None and not 1 <= requested_flow_id <= 30:
        raise ValueError(f"flow_id must be between 1 and 30, got {requested_flow_id}")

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

    np.random.seed(int(random_seed))
    random.seed(int(random_seed))

    state_dim_mode = 6
    lc_state_dim = 6
    max_steps = 300
    force_range = 15.0
    force_clip = 15.0
    start_center = np.array([240.0, 64.0])
    target_center = np.array([160.0, 64.0])
    random_range = 32
    switch_range = 8

    effective_high_model_id = model_id
    high_model_path = build_high_model_path(model_id=model_id)
    low_model_path = build_low_model_path()

    print("============================================================================================")
    print(
        f"==== Free Upstream Test | HighModelID={effective_high_model_id} | "
        f"Low Level=lc_dim6 | Flow Configs={flow_config_names} | "
        f"Total Episodes/config={episodes} | u_inf={float(u_inf):g} ===="
    )

    ppo_agent_hl = None
    ppo_agent_lc = None

    for config_index, flow_config_name in enumerate(flow_config_names):
        flow_config = FLOW_CONFIGS[flow_config_name]

        env = BenchmarkNavigationEnv(
            args_1,
            max_step=max_steps,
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
            _is_test=bool(save_traj),
            _state_dim=state_dim_mode,
            _use_new_obs8=False,
            _is_random=False,
            _set_random=int(random_seed),
            _switch_range=switch_range,
            u_range=force_range,
            v_range=force_range,
            _forward_only=False,
            _obstacle_avoid=False,
            _theta_mode=False,
            _is_switch=False,
            u_clip=force_clip,
            v_clip=force_clip,
            _test_info=False,
            video_dir="./Video_HRL/video_frames",
            _near_mode=False,
            _fov=np.pi,
            _self_center=False,
            _u_inf=float(u_inf),
            _server_sketch_dir="PinballCFD_server_new",
            _use_cylinder_specific_init_dirs=True,
            _cylinder_diameter=flow_config["cylinder_diameter"],
            _flow_reference_diameter=flow_config["flow_reference_diameter"],
            _agent_major_axis=flow_config["agent_major_axis"],
        )
        cleanup_env = register_env_cleanup(env)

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
            ppo_agent_hl.load_full(high_model_path)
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
            ppo_agent_lc.load_full(low_model_path)
            ppo_agent_lc.set_eval_mode(True)

        try:
            output_stem = build_output_stem(
                model_id=effective_high_model_id,
                random_seed=int(random_seed),
                flow_config_name=flow_config_name,
                test_u_inf=float(u_inf),
            )
            evaluate_flow_config(
                env=env,
                flow_config_name=flow_config_name,
                flow_config=flow_config,
                ppo_agent_hl=ppo_agent_hl,
                ppo_agent_lc=ppo_agent_lc,
                model_id=effective_high_model_id,
                episodes=episodes,
                random_seed_base=int(random_seed),
                config_index=config_index,
                save_traj=bool(save_traj),
                output_stem=output_stem,
                test_u_inf=float(u_inf),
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
        description=(
            "Standalone free-navigation upstream evaluation with fixed lc_dim6 low-level controller "
            "and free/dim6 high-level models."
        )
    )
    parser.add_argument("--model-id", type=int, choices=[1, 2, 3, 4, 5], default=1)
    parser.add_argument(
        "--flow-configs",
        nargs="+",
        default=["16_16_8_re500"],
        help=(
            "One or more flow configs. Supported canonical values: "
            "16_16_8_re500, 32_32_8_re1000, 8_8_8_re250. "
            "Also accepts aliases: 16, 32, 8, init_16, init_32_1000, init_8_250, 32_32_8_re100."
        ),
    )
    parser.add_argument("--id", type=int, default=1, help="Random seed used for episode sampling.")
    parser.add_argument(
        "--episodes",
        type=int,
        default=None,
        help="Total episode count per selected flow config, not per flow id. Defaults to 500, or 20 with --save-traj.",
    )
    parser.add_argument(
        "--flow-id",
        type=int,
        default=None,
        help="Optional fixed flow id from 1 to 30. If omitted, each episode samples a random flow id.",
    )
    parser.add_argument("--u-inf", type=float, default=1.0)
    parser.add_argument("--save-traj", action="store_true")
    cli_args = parser.parse_args()

    run_free_upstream_test(
        model_id=cli_args.model_id,
        flow_configs=cli_args.flow_configs,
        random_seed=cli_args.id,
        episodes=cli_args.episodes,
        flow_id=cli_args.flow_id,
        u_inf=cli_args.u_inf,
        save_traj=cli_args.save_traj,
    )
