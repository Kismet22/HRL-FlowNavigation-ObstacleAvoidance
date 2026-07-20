"""train_joint: joint HRL training for high-level and low-level PPO controllers."""

import os
import argparse
import torch
import numpy as np
import atexit
import random
import re
from datetime import datetime
from termcolor import colored
import time

####### PPO_METHOD #######
import my_ppo_net_1
from my_ppo_net_1 import Classic_PPO

####### ENVIRONMENT #######
from env_new.env_hierarchical_navigation import HierarchicalNavigationEnv

####### DEVICE #######
device = my_ppo_net_1.device


def compute_subgoal_forward(pos, angle, r):
    # print(f"target angle:{angle.item()}")
    x, y = pos[0], pos[1]
    angle_1 = angle.item() + np.pi/2
    dx = r * np.cos(angle_1)
    dy = r * np.sin(angle_1)
    return x + dx, y + dy

def compute_subgoal(pos, angle, r):
    x, y = pos[0], pos[1]
    angle_1 = angle.item()
    dx = r * np.cos(angle_1)
    dy = r * np.sin(angle_1)
    return x + dx, y + dy


def build_high_level_std_schedule(
    initial_action_std,
    min_action_std,
    action_std_decay_rate,
    total_high_level_steps,
):
    total_std_drop = max(0.0, initial_action_std - min_action_std)
    if total_std_drop <= 0.0:
        return 0, total_high_level_steps

    num_decays = int(round(total_std_drop / action_std_decay_rate))
    if num_decays <= 0:
        raise ValueError("Invalid action-std schedule: num_decays must be positive.")

    expected_final_std = initial_action_std - num_decays * action_std_decay_rate
    if not np.isclose(expected_final_std, min_action_std, atol=1e-6):
        raise ValueError(
            "Action-std schedule is not exact. "
            f"initial={initial_action_std}, min={min_action_std}, "
            f"rate={action_std_decay_rate}, expected_final={expected_final_std}"
        )

    if total_high_level_steps % num_decays != 0:
        raise ValueError(
            "High-level training budget must be divisible by the number of std decays "
            f"to guarantee an exact final std. total_steps={total_high_level_steps}, "
            f"num_decays={num_decays}"
        )

    decay_freq = total_high_level_steps // num_decays
    return num_decays, decay_freq


def get_scheduled_action_std(
    initial_action_std,
    min_action_std,
    action_std_decay_rate,
    current_high_level_step,
    action_std_decay_freq,
    num_action_std_decays,
):
    if num_action_std_decays == 0:
        return round(float(min_action_std), 4)

    completed_decays = min(current_high_level_step // action_std_decay_freq, num_action_std_decays)
    scheduled_action_std = initial_action_std - completed_decays * action_std_decay_rate
    scheduled_action_std = max(min_action_std, scheduled_action_std)
    return round(float(scheduled_action_std), 4)


def format_cylinder_diameter_tag(cylinder_diameter):
    value = float(cylinder_diameter)
    if abs(value - round(value)) < 1e-6:
        return str(int(round(value)))
    return f"{value:g}"


def format_new_cylinder_folder_name(cylinder_diameter):
    return f"new_d={format_cylinder_diameter_tag(cylinder_diameter)}"


def format_new_flow_reference_folder_name(flow_reference_diameter):
    return f"new_fd={format_cylinder_diameter_tag(flow_reference_diameter)}"


def format_agent_major_axis_tag(agent_major_axis):
    return format_cylinder_diameter_tag(agent_major_axis)


def format_new_agent_folder_name(agent_major_axis):
    return f"new_a={format_agent_major_axis_tag(agent_major_axis)}"


def format_new_reynolds_folder_name(reynolds_number):
    return f"new_re={int(reynolds_number)}"


CHECKPOINT_STEM_PATTERNS = (
    ("timestep", re.compile(r"timestep_(\d+)_std_([0-9]+(?:\.[0-9]+)?)$")),
    ("best", re.compile(r"best_model_time_step(\d+)_std([0-9]+(?:\.[0-9]+)?)$")),
)


def parse_checkpoint_metadata(checkpoint_path):
    checkpoint_name = os.path.basename(checkpoint_path)
    if not checkpoint_name.endswith(".pth"):
        return None

    is_low_level = checkpoint_name.endswith("_lc.pth")
    stem = checkpoint_name[:-7] if is_low_level else checkpoint_name[:-4]

    for checkpoint_kind, pattern in CHECKPOINT_STEM_PATTERNS:
        match = pattern.fullmatch(stem)
        if match is None:
            continue
        return {
            "path": checkpoint_path,
            "kind": checkpoint_kind,
            "is_low_level": is_low_level,
            "time_step": int(match.group(1)),
            "action_std": float(match.group(2)),
        }
    return None


def capture_rng_state():
    rng_state = {
        "python_random_state": random.getstate(),
        "numpy_random_state": np.random.get_state(),
        "torch_random_state": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        try:
            rng_state["torch_cuda_random_state_all"] = torch.cuda.get_rng_state_all()
        except Exception:
            pass
    return rng_state


def restore_rng_state(rng_state):
    if not isinstance(rng_state, dict):
        return False

    restored_any = False

    python_random_state = rng_state.get("python_random_state")
    if python_random_state is not None:
        random.setstate(python_random_state)
        restored_any = True

    numpy_random_state = rng_state.get("numpy_random_state")
    if numpy_random_state is not None:
        np.random.set_state(numpy_random_state)
        restored_any = True

    torch_random_state = rng_state.get("torch_random_state")
    if torch_random_state is not None:
        torch.set_rng_state(torch_random_state)
        restored_any = True

    torch_cuda_random_state_all = rng_state.get("torch_cuda_random_state_all")
    if torch_cuda_random_state_all is not None and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all(torch_cuda_random_state_all)
            restored_any = True
        except Exception as exc:
            print(f"Warning: failed to restore CUDA RNG state: {exc}")

    return restored_any


def load_checkpoint_resume_metadata(checkpoint_path):
    checkpoint_metadata = parse_checkpoint_metadata(checkpoint_path)
    if checkpoint_metadata is None:
        checkpoint_metadata = {
            "path": checkpoint_path,
            "kind": "unknown",
            "is_low_level": checkpoint_path.endswith("_lc.pth"),
            "time_step": 0,
            "action_std": None,
        }

    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except Exception as exc:
        print(f"Warning: failed to inspect checkpoint metadata from {checkpoint_path}: {exc}")
        return checkpoint_metadata

    if not isinstance(checkpoint, dict):
        return checkpoint_metadata

    training_state = checkpoint.get("training_state")
    if not isinstance(training_state, dict):
        return checkpoint_metadata

    enriched_metadata = dict(checkpoint_metadata)
    enriched_metadata["checkpoint_training_state"] = dict(training_state)

    for key in ("i_episode", "time_step", "hl_time_step", "action_std", "max_model_avg_return", "rng_state"):
        if key in training_state:
            enriched_metadata[key] = training_state[key]

    return enriched_metadata


def read_training_log_rows(log_f_name):
    if not os.path.exists(log_f_name):
        return []

    parsed_rows = []
    try:
        with open(log_f_name, "r") as log_f:
            for raw_line in log_f:
                line = raw_line.strip()
                if not line or line.startswith("episode,"):
                    continue
                values = line.split(",")
                if len(values) < 5:
                    continue
                try:
                    parsed_rows.append(
                        {
                            "episode": int(values[0]),
                            "time_step": int(values[1]),
                            "high_steps": int(values[2]),
                            "avg_return": float(values[3]),
                            "action_std": float(values[4]),
                        }
                    )
                except ValueError:
                    continue
    except Exception as exc:
        print(f"Failed to read log file: {exc}")
        return []

    return parsed_rows


def build_resume_state_from_log(log_rows, checkpoint_metadata=None):
    log_max_model_avg_return = max((row["avg_return"] for row in log_rows), default=-np.inf)
    default_state = {
        "i_episode": 0,
        "time_step": 0,
        "hl_time_step": 0,
        "max_model_avg_return": log_max_model_avg_return,
        "action_std": None,
        "selected_log_time_step": None,
        "rng_state": None,
        "resume_source": "fresh",
    }

    checkpoint_training_state = None
    if checkpoint_metadata is not None:
        checkpoint_training_state = checkpoint_metadata.get("checkpoint_training_state")

    if isinstance(checkpoint_training_state, dict):
        default_state["i_episode"] = int(checkpoint_training_state.get("i_episode", default_state["i_episode"]))
        default_state["time_step"] = int(checkpoint_training_state.get("time_step", default_state["time_step"]))
        default_state["hl_time_step"] = int(checkpoint_training_state.get("hl_time_step", default_state["hl_time_step"]))
        default_state["max_model_avg_return"] = float(
            checkpoint_training_state.get("max_model_avg_return", default_state["max_model_avg_return"])
        )
        checkpoint_action_std = checkpoint_training_state.get("action_std", default_state["action_std"])
        if checkpoint_action_std is not None:
            default_state["action_std"] = float(checkpoint_action_std)
        default_state["selected_log_time_step"] = default_state["time_step"]
        default_state["rng_state"] = checkpoint_training_state.get("rng_state")
        default_state["resume_source"] = "checkpoint"
        return default_state

    if not log_rows:
        if checkpoint_metadata is not None:
            default_state["time_step"] = checkpoint_metadata["time_step"]
            default_state["action_std"] = checkpoint_metadata["action_std"]
            default_state["resume_source"] = "checkpoint_name"
        return default_state

    selected_row = log_rows[-1]
    if checkpoint_metadata is not None:
        eligible_rows = [row for row in log_rows if row["time_step"] <= checkpoint_metadata["time_step"]]
        if eligible_rows:
            selected_row = eligible_rows[-1]

    return {
        "i_episode": selected_row["episode"],
        "time_step": checkpoint_metadata["time_step"] if checkpoint_metadata is not None else selected_row["time_step"],
        "hl_time_step": selected_row["high_steps"],
        "max_model_avg_return": log_max_model_avg_return,
        "action_std": checkpoint_metadata["action_std"] if checkpoint_metadata is not None else selected_row["action_std"],
        "selected_log_time_step": selected_row["time_step"],
        "rng_state": None,
        "resume_source": "log",
    }


def infer_low_level_checkpoint_path(high_level_checkpoint_path):
    checkpoint_root, checkpoint_ext = os.path.splitext(high_level_checkpoint_path)
    return f"{checkpoint_root}_lc{checkpoint_ext}"


def find_latest_resume_checkpoint_pair(checkpoint_dir, require_low_level=True):
    if not os.path.isdir(checkpoint_dir):
        return None

    checkpoint_candidates = []
    for checkpoint_name in os.listdir(checkpoint_dir):
        if not checkpoint_name.endswith(".pth") or checkpoint_name.endswith("_lc.pth"):
            continue
        high_level_path = os.path.join(checkpoint_dir, checkpoint_name)
        checkpoint_metadata = parse_checkpoint_metadata(high_level_path)
        if checkpoint_metadata is None:
            continue

        low_level_path = infer_low_level_checkpoint_path(high_level_path)
        has_low_level_pair = os.path.exists(low_level_path)
        if require_low_level and not has_low_level_pair:
            continue

        checkpoint_metadata["low_level_path"] = low_level_path if has_low_level_pair else None
        checkpoint_metadata["mtime"] = os.path.getmtime(high_level_path)
        checkpoint_candidates.append(checkpoint_metadata)

    if not checkpoint_candidates:
        return None

    checkpoint_candidates.sort(
        key=lambda item: (
            item["time_step"],
            1 if item["kind"] == "timestep" else 0,
            item["mtime"],
        )
    )
    return checkpoint_candidates[-1]


def train(model_id, render_mode=None, checkpoint_path_high=None, checkpoint_path_low=None, cylinder_diameter=None, flow_reference_diameter=None, agent_major_axis=None, reynolds_number=500, resume_latest=False):
    print("============================================================================================")
    if cylinder_diameter is not None:
        cylinder_diameter = float(cylinder_diameter)
        if cylinder_diameter <= 0.0:
            raise ValueError(f"cylinder_diameter must be positive, got {cylinder_diameter}")
    if flow_reference_diameter is not None:
        flow_reference_diameter = float(flow_reference_diameter)
        if flow_reference_diameter <= 0.0:
            raise ValueError(f"flow_reference_diameter must be positive, got {flow_reference_diameter}")
    if agent_major_axis is not None:
        agent_major_axis = float(agent_major_axis)
        if agent_major_axis <= 0.0:
            raise ValueError(f"agent_major_axis must be positive, got {agent_major_axis}")
    reynolds_number = int(reynolds_number)
    if reynolds_number <= 0:
        raise ValueError(f"reynolds_number must be positive, got {reynolds_number}")
    if cylinder_diameter is not None and flow_reference_diameter is None:
        flow_reference_diameter = 16.0
    if agent_major_axis is not None and flow_reference_diameter is None:
        flow_reference_diameter = 16.0

    ####### Training environment variable settings #######

    #########
    # train_joint keeps both high-level and low-level states at 6 dims.
    state_dim_mode = 6
    lc_state_dim = 6
    #########

    # continuous action space; else discrete
    has_continuous_action_space = True

    # max time_steps in one episode
    max_steps = 300
    max_ep_len = max_steps + 20
    # dT = n * dt
    # 2 4 8 12 16
    base_subgoal_radius = 4
    max_ll_steps = 3.5 * base_subgoal_radius

    #########
    # All schedules are driven by high-level decisions.
    print_freq = 300
    log_freq = 300
    save_model_freq = 2000
    #########


    # starting std for action distribution (Multivariate Normal)
    initial_action_std = 0.5
    action_std = initial_action_std
    # set std for action distribution when testing(low_level controller)
    action_std_4_test = 0.04
    # linearly decay action_std (action_std = action_std - action_std_decay_rate)
    action_std_decay_rate = 0.02
    # minimum action_std (stop decay after action_std <= min_action_std)
    min_action_std = 0.1


    ################ RL Hyperparameters ################
    # update epochs
    K_epochs = 40
    # clip rate for PPO
    eps_clip = 0.2
    # discount factor γ
    gamma = 0.99  
    # learning rate for actor network
    lr_actor = 0.0001
    # learning rate for critic network  
    lr_critic = 0.0002
    #####################################################  


    ################ Other Settings ################
    # set flow seed if required (0 : random flow; else : fixed flow)
    flow_seed = 0

    # set heading mode(True : forward only; else : all direction)
    _is_head = False

    # === Whether to train the low-level controller ===
    # True: train from scratch; False: use pre-trained policy
    lc_train = True
    # lc_train = False
    hl_max_training_timesteps = int(2e5)
    num_action_std_decays, action_std_decay_freq = build_high_level_std_schedule(
        initial_action_std=initial_action_std,
        min_action_std=min_action_std,
        action_std_decay_rate=action_std_decay_rate,
        total_high_level_steps=hl_max_training_timesteps,
    )
    update_timestep = 1000
    ppo_path = './models/exp/lc_dim6.pth'

    # set random mode(True : real random mode; else : random.seed(random_seed))
    true_random = True
    if true_random:
        random_seed = 0
    else:
        random_seed = 1
    
    test_mode = True
    switch_range = 1
    theta_mode = False
    switch_mode = True
    # Default start/target centers are right -> left (upstream). Swapping the
    # pair creates left -> right (downstream) episodes.
    switch_probability = 0.5
    _obs_mode = False
    _is_normalize = True
    obs_task = False
    subgoal_radius = 2 if obs_task else base_subgoal_radius

    input_max = 15.0
    clip_max = 15.0

    # training ID, change this to prevent overwriting weights in same env_name folder
    pretrained_model_ID = model_id
    #####################################################


    parser_1 = argparse.ArgumentParser()
    args_1, unknown = parser_1.parse_known_args()
    args_1.action_interval = 10

    if _is_head:
        if obs_task:
            _start = np.array([float(220), float(64)])
            _target = np.array([float(64), float(64)])
            random_range = 56
        else:
            _start = np.array([float(240), float(64)])
            _target = np.array([float(160), float(64)])
            random_range = 32
        env_name = f'Flow_env_Upper_dim_{state_dim_mode}_lcforward'
    else:
        if obs_task:
            _start = np.array([float(220), float(64)])
            _target = np.array([float(64), float(64)])
            random_range = 56
        else:
            _start = np.array([float(240), float(64)])
            _target = np.array([float(160), float(64)])
            random_range = 32
        if theta_mode:
            env_name = f'Flow_env_Upper_dim_{state_dim_mode}_lcalldirection_actiondim1'
        else:
            if not _obs_mode:
                if lc_train:
                    env_name = f'train_4_dim_{state_dim_mode}_lc_train_no_obs'
                else:
                    env_name = f'train_4_dim_{state_dim_mode}_no_obs'
            else:
                env_name = f'train_4__dim_{state_dim_mode}_obstacle'

    effective_cylinder_diameter = 16.0 if cylinder_diameter is None else cylinder_diameter
    effective_agent_major_axis = 8.0 if agent_major_axis is None else agent_major_axis
    use_geometry_scaled_flow = (
        cylinder_diameter is not None
        or flow_reference_diameter is not None
        or agent_major_axis is not None
    )

    server_sketch_dir = "PinballCFD_server"
    use_cylinder_specific_init_dirs = False
    experiment_subdirs = []
    if use_geometry_scaled_flow:
        server_sketch_dir = "PinballCFD_server_new"
        use_cylinder_specific_init_dirs = True
        experiment_subdirs.append(format_new_cylinder_folder_name(effective_cylinder_diameter))
        if flow_reference_diameter is not None:
            experiment_subdirs.append(format_new_flow_reference_folder_name(flow_reference_diameter))
        if reynolds_number != 500:
            experiment_subdirs.append(format_new_reynolds_folder_name(reynolds_number))
        env_name = f"{env_name}_D_{format_cylinder_diameter_tag(effective_cylinder_diameter)}"
        if agent_major_axis is not None:
            experiment_subdirs.append(format_new_agent_folder_name(effective_agent_major_axis))
            env_name = f"{env_name}_A_{format_agent_major_axis_tag(effective_agent_major_axis)}"
    elif reynolds_number != 500:
        experiment_subdirs.append(format_new_reynolds_folder_name(reynolds_number))

    env = HierarchicalNavigationEnv(
        args_1,
        max_step=max_steps, start_center=_start, target_center=_target,
        _random_range=random_range, _init_flow_num=flow_seed, _pos_normalize=_is_normalize, _is_test=test_mode,
        _state_dim=state_dim_mode, _is_random=true_random, _set_random=random_seed, _switch_range=switch_range,
        u_range=input_max, v_range=input_max,
        _forward_only=_is_head, _obstacle_avoid=True,
        _theta_mode=theta_mode, _is_switch=switch_mode, _switch_probability=switch_probability,
        u_clip=clip_max, v_clip=clip_max, _near_mode=_obs_mode,
        _server_sketch_dir=server_sketch_dir,
        _use_cylinder_specific_init_dirs=use_cylinder_specific_init_dirs,
        _cylinder_diameter=effective_cylinder_diameter,
        _flow_reference_diameter=flow_reference_diameter,
        _agent_major_axis=effective_agent_major_axis,
    )

    cleanup_state = {"done": False, "log_f": None}

    def _cleanup_training_resources():
        if cleanup_state["done"]:
            return
        cleanup_state["done"] = True

        log_handle = cleanup_state["log_f"]
        if log_handle is not None and not log_handle.closed:
            log_handle.close()

        env.terminate()
        try:
            atexit.unregister(_cleanup_training_resources)
        except Exception:
            pass

    atexit.register(_cleanup_training_resources)

    # state space dimension
    state_dim = env.observation_space.shape[0]

    # high-level controller action space
    action_output_scale = np.array([])
    action_output_bias = np.array([])
    if has_continuous_action_space:
        # action space dimension
        action_dim = env.action_space.shape[0]
        action_output_scale = (env.action_space.high - env.action_space.low) / 2.0
        action_output_bias = (env.action_space.high + env.action_space.low) / 2.0
    else:
        action_dim = env.action_space.n
    

    # low-level controller action space
    lc_action_output_scale = np.array([])
    lc_action_output_bias = np.array([])
    if has_continuous_action_space:
        # low-level controller action space dimension
        lc_action_dim = env.lc_action_space.shape[0]
        lc_action_output_scale = (env.lc_action_space.high - env.lc_action_space.low) / 2.0
        lc_action_output_bias = (env.lc_action_space.high + env.lc_action_space.low) / 2.0
    else:
        lc_action_dim = env.lc_action_space.n

    ###########################################################
    # -------------------- Logging and saving paths --------------------
    ###########################################################
    # PPO log folder
    if experiment_subdirs:
        log_dir = os.path.join("PPO_logs", *experiment_subdirs, env_name)
    else:
        log_dir = os.path.join("PPO_logs", env_name)
    os.makedirs(log_dir, exist_ok=True)

    # log file name
    rl_method = "PPO"
    training_tag = f"maxll_{max_ll_steps}_r_{subgoal_radius}"
    if reynolds_number != 500:
        training_tag += f"_re_{reynolds_number}"
    if flow_reference_diameter is not None:
        training_tag += f"_fd_{format_cylinder_diameter_tag(flow_reference_diameter)}"
    if agent_major_axis is not None:
        training_tag += f"_a_{format_agent_major_axis_tag(effective_agent_major_axis)}"

    log_f_name = os.path.join(
        log_dir,
        f"{rl_method}_{env_name}_{training_tag}_log_{pretrained_model_ID}_seed_{random_seed}" + ("_normalize.csv" if _is_normalize else ".csv")
    )

    print(f"Current logging model ID for {env_name}: {pretrained_model_ID}")
    print(f"Logging at: {log_f_name}")

    # Check if log file exists and recover progress metadata.
    i_episode, time_step, max_model_avg_return = 0, 0, -np.inf
    # High-level decision count is the only training budget that matters here.
    hl_time_step = 0
    log_rows = read_training_log_rows(log_f_name)
    if log_rows:
        print(f"Warning: Log file already exists. Appending new data.")
        latest_log_row = log_rows[-1]
        print("Last line of log file:")
        print(
            f"{latest_log_row['episode']},{latest_log_row['time_step']},{latest_log_row['high_steps']},"
            f"{latest_log_row['avg_return']},{latest_log_row['action_std']}"
        )
        recovered_state = build_resume_state_from_log(log_rows)
        i_episode = recovered_state["i_episode"]
        time_step = recovered_state["time_step"]
        hl_time_step = recovered_state["hl_time_step"]
        max_model_avg_return = recovered_state["max_model_avg_return"]
        action_std = recovered_state["action_std"]
        print(
            f"Loaded progress from log: i_episode={i_episode}, time_step={time_step}, "
            f"high_steps={hl_time_step}, max_logged_avg_return={max_model_avg_return}, std={action_std}"
        )
    else:
        # create new log file and write header
        try:
            with open(log_f_name, "w") as log_f:
                log_f.write(
                    'episode,timestep,high_steps,avg_return_in_period,'
                    'action_std,reserved_metric,avg_return_in_period_lc\n'
                )
                print("Log file created and header written.")
        except Exception as e:
            print(f"Failed to create log file: {e}")

    # PPO checkpoint folder
    if experiment_subdirs:
        checkpoint_dir = os.path.join(
            "PPO_preTrained",
            *experiment_subdirs,
            env_name,
            f"PPO_{env_name}_{training_tag}_ID_{pretrained_model_ID}_seed_{random_seed}",
        )
    else:
        checkpoint_dir = os.path.join(
            "PPO_preTrained",
            env_name,
            f"PPO_{env_name}_{training_tag}_ID_{pretrained_model_ID}_seed_{random_seed}",
        )
    os.makedirs(checkpoint_dir, exist_ok=True)
    print(f"Checkpoint save directory: {checkpoint_dir}")
    directory = checkpoint_dir

    resume_checkpoint_metadata = None
    if checkpoint_path_high:
        resume_checkpoint_metadata = load_checkpoint_resume_metadata(checkpoint_path_high)
        if checkpoint_path_low is None and lc_train:
            inferred_low_level_path = infer_low_level_checkpoint_path(checkpoint_path_high)
            if os.path.exists(inferred_low_level_path):
                checkpoint_path_low = inferred_low_level_path
                print(f"Inferred low-level checkpoint path: {checkpoint_path_low}")
    elif resume_latest:
        resume_checkpoint_metadata = find_latest_resume_checkpoint_pair(directory, require_low_level=lc_train)
        if resume_checkpoint_metadata is None:
            raise FileNotFoundError(
                f"--resume was requested, but no matching checkpoint pair was found in: {directory}"
            )
        checkpoint_path_high = resume_checkpoint_metadata["path"]
        checkpoint_path_low = resume_checkpoint_metadata["low_level_path"]
        resume_checkpoint_metadata = load_checkpoint_resume_metadata(checkpoint_path_high)
        print(
            f"Auto-resume enabled. Using latest checkpoint pair:\n"
            f"  high: {checkpoint_path_high}\n"
            f"  low : {checkpoint_path_low}"
        )

    if resume_checkpoint_metadata is not None:
        recovered_state = build_resume_state_from_log(log_rows, checkpoint_metadata=resume_checkpoint_metadata)
        i_episode = recovered_state["i_episode"]
        time_step = recovered_state["time_step"]
        hl_time_step = recovered_state["hl_time_step"]
        max_model_avg_return = recovered_state["max_model_avg_return"]
        action_std = recovered_state["action_std"]
        if recovered_state["resume_source"] == "checkpoint":
            print(
                "Resume state loaded directly from checkpoint: "
                f"i_episode={i_episode}, time_step={time_step}, high_steps={hl_time_step}, "
                f"max_model_avg_return={max_model_avg_return}, std={action_std}"
            )
        else:
            print(
                f"Resume state aligned to checkpoint: checkpoint_timestep={resume_checkpoint_metadata['time_step']}, "
                f"checkpoint_std={resume_checkpoint_metadata['action_std']}, "
                f"log_timestep={recovered_state['selected_log_time_step']}, high_steps={hl_time_step}"
            )
    elif log_rows and checkpoint_path_high is None and checkpoint_path_low is None:
        print(
            "Existing log detected without checkpoint resume. Progress counters will continue from the log, "
            "but model weights will start fresh. Use --resume to continue from the latest saved checkpoints."
        )

    ###########################################################
    # -------------------- Print training information -----------------------
    ###########################################################

    print("="*80)
    print(f"Max high-level training steps: {hl_max_training_timesteps}")
    print(f"Equivalent low-level rollout steps (max): {hl_max_training_timesteps * max_ll_steps}")
    print(f"Max timesteps per episode: {max_ep_len}")
    print(f"Model saving frequency: every {save_model_freq} high-level steps")
    print(f"Log frequency: every {log_freq} high-level steps")
    print(f"Printing average reward over last: {print_freq} high-level steps")
    print("-"*80)
    print(f"State space dimension: {state_dim}")
    print(f"Action space dimension: {action_dim}")
    print("-"*80)
    if has_continuous_action_space:
        print("Continuous action space policy")
        print(
            f"Starting std: {action_std}, Decay rate: {action_std_decay_rate}, "
            f"Min std: {min_action_std}, Decay freq: every {action_std_decay_freq} high-level steps"
        )
        print(
            f"Std schedule: {num_action_std_decays} decays over {hl_max_training_timesteps} high-level steps, "
            f"target final std = {min_action_std}"
        )
    else:
        print("Discrete action space policy")
    print("-"*80)
    print(
        f"RL update frequency: every {update_timestep} high-level steps, "
        f"K epochs: {K_epochs}, Epsilon clip: {eps_clip}, Gamma: {gamma}"
    )
    print(f"Actor LR: {lr_actor}, Critic LR: {lr_critic}")
    print(f"Cylinder diameter: {effective_cylinder_diameter}")
    print(
        "Flow reference diameter for viscosity scaling: "
        f"{effective_cylinder_diameter if flow_reference_diameter is None else flow_reference_diameter}"
    )
    print(f"Reynolds number: {reynolds_number}")
    print(f"Agent major axis: {effective_agent_major_axis}")
    print(f"Server sketch: {server_sketch_dir}")
    if switch_mode:
        print(
            "Direction mix: "
            f"upstream/right-to-left={1.0 - switch_probability:.0%}, "
            f"downstream/left-to-right={switch_probability:.0%}"
        )
    if random_seed:
        print(f"Random seed: {random_seed}")
        torch.manual_seed(random_seed)
        np.random.seed(random_seed)
    print("="*80)

    ###########################################################
    # -------------------- PPO Agent Initialization -------------------
    ###########################################################

    ppo_agent = Classic_PPO(
        state_dim, action_dim, lr_actor, lr_critic, gamma, K_epochs, eps_clip,
        has_continuous_action_space,
        action_std, continuous_action_output_scale=action_output_scale,
        continuous_action_output_bias=action_output_bias
    )

    if lc_train:
        print("[Low-Level Controller] Training from scratch.")
        ppo_agent_lc = Classic_PPO(
            lc_state_dim, lc_action_dim, lr_actor, lr_critic, gamma, K_epochs, eps_clip,
            has_continuous_action_space,
            action_std,
            continuous_action_output_scale=lc_action_output_scale,
            continuous_action_output_bias=lc_action_output_bias
        )
    else:
        print(f"[Low-Level Controller] Loading pre-trained model from: {ppo_path}")
        ppo_agent_lc = Classic_PPO(
            lc_state_dim, lc_action_dim, lr_actor, lr_critic, gamma, K_epochs, eps_clip,
            has_continuous_action_space,
            action_std_init=action_std_4_test,
            continuous_action_output_scale=lc_action_output_scale,
            continuous_action_output_bias=lc_action_output_bias
        )
        ppo_agent_lc.load_full(ppo_path)

    ###########################################################
    # -------------------- Optional checkpoint loading -----------------
    ###########################################################

    if checkpoint_path_high:
        print(f"Loading high-level checkpoint from: {checkpoint_path_high}")
        ppo_agent.load_full(checkpoint_path_high)

    if checkpoint_path_low:
        print(f"Loading low-level checkpoint from: {checkpoint_path_low}")
        ppo_agent_lc.load_full(checkpoint_path_low)

    if not lc_train:
        ppo_agent_lc.set_eval_mode(True)
        print("[Low-Level Controller] Eval mode enabled; frozen low-level policy will not accumulate rollout buffer.")

    if has_continuous_action_space:
        action_std = get_scheduled_action_std(
            initial_action_std=initial_action_std,
            min_action_std=min_action_std,
            action_std_decay_rate=action_std_decay_rate,
            current_high_level_step=hl_time_step,
            action_std_decay_freq=action_std_decay_freq,
            num_action_std_decays=num_action_std_decays,
        )
        ppo_agent.set_action_std(action_std)
        ppo_agent_lc.set_action_std(action_std)
        print(f"Synchronized action std to high-level schedule at step {hl_time_step}: {action_std}")

    if resume_checkpoint_metadata is not None:
        recovered_state = build_resume_state_from_log(log_rows, checkpoint_metadata=resume_checkpoint_metadata)
        if restore_rng_state(recovered_state.get("rng_state")):
            print("Restored RNG state from checkpoint.")

    def build_checkpoint_training_state(max_model_avg_return_override=None):
        return {
            "format_version": 2,
            "i_episode": int(i_episode),
            "time_step": int(time_step),
            "hl_time_step": int(hl_time_step),
            "action_std": float(ppo_agent.action_std),
            "max_model_avg_return": float(
                max_model_avg_return if max_model_avg_return_override is None else max_model_avg_return_override
            ),
            "rng_state": capture_rng_state(),
        }

    ################################################################################################################## 
    ################# Printing and Logging variables ################
    print_running_return = 0
    print_running_episodes = 0
    log_running_return = 0
    log_running_episodes = 0
    cur_model_running_return = 0
    cur_model_running_episodes = 0
    if lc_train:
        lc_print_running_return = 0
        lc_print_running_episodes = 0
        lc_log_running_return = 0
        lc_log_running_episodes = 0

    # write training data
    log_f = open(log_f_name, "a")
    cleanup_state["log_f"] = log_f
    # track total training time
    start_time = datetime.now().replace(microsecond=0)
    print("Started training at (GMT) : ", start_time)
    print("============================================================================================")
    ################################################################################################################## 

    ################################################################################################################## 
    ################# Training Procedure ################
    reserved_metric = 1.0
    subgoal_threshold = 1.0
    if _is_head:
        print(colored("**** Forward Mode **** ", 'green'))
    else:
        print(colored("**** Normal Mode **** ", 'green'))

    while hl_time_step < hl_max_training_timesteps:
        # === Environment initialization ===
        state, info = env.reset(_Re=reynolds_number)
        state_14 = env.state_14
        agent_position = env.agent_pos
        target_position = env.target_position

        # Save previous valid state (used for difference/reward)
        prev_state = state.copy()
        prev_state_14 = state_14.copy()
        prev_agent_position = agent_position.copy()

        print("position_reset:", agent_position)

        # === Episode statistics variables ===
        current_ep_return = 0
        lc_current_ep_return = 0 if lc_train else None
        t = 0
        done = False

        # === High-level reference angle ===
        target_2_agent = np.arctan2(
            target_position[1] - agent_position[1],
            target_position[0] - agent_position[0]
        )
        if _is_head:
            # prev_high_action = target_2_agent - np.pi/2
            # prev_high_action = np.pi/2
            prev_high_action = None
        else:
            prev_high_action = target_2_agent

        # === High-level control loop ===
        while not done and t < max_ep_len and hl_time_step < hl_max_training_timesteps:
            # === High-level decision: update every max_ll_steps ===
            high_state = state
            high_action = ppo_agent.select_action(high_state)     # high-level output target angle
            high_action = np.clip(high_action, env.low, env.high) # limit action range
            hl_time_step += 1

            # === Convert angle to subgoal coordinates ===
            agent_position = env.agent_pos

            if _is_head:
                lc_target_x, lc_target_y = compute_subgoal_forward(pos=agent_position, angle=high_action, r=subgoal_radius)
            else:
                if not theta_mode:
                    vec = high_action
                    norm = np.linalg.norm(vec) + 1e-6
                    vec = vec / norm
                    high_action = np.arctan2(vec[1], vec[0])
                lc_target_x, lc_target_y = compute_subgoal(pos=agent_position, angle=high_action, r=subgoal_radius)
            relative_dist_to_subgoal = np.linalg.norm(agent_position - np.array([lc_target_x, lc_target_y]))

            cumulative_high_reward = 0
            ll_step = 0
            done_lc = False

            # === Smoothness penalty for high-level action difference ===
            if prev_high_action is not None:
                high_action_diff = np.linalg.norm(high_action - prev_high_action)
                smoothness_penalty = -20 * high_action_diff/np.pi
                cumulative_high_reward += smoothness_penalty
            prev_high_action = high_action.copy()


            # === Low-level control loop ===
            lc_current_ep_return = 0
            while ll_step < max_ll_steps:
                agent_angle_old = env.angle

                # Construct low-level state: add relative position of subgoal
                low_state = state_14.copy()
                low_state[3] = lc_target_x - agent_position[0]
                low_state[4] = lc_target_y - agent_position[1]

                if lc_state_dim == 3:
                    low_state = low_state[3:6]
                elif lc_state_dim == 6:
                    low_state = low_state[:6]
                elif lc_state_dim == 11:
                    low_state = np.hstack([low_state[3:6], low_state[6:14]]).astype(np.float32)

                dist_to_subgoal_old = np.linalg.norm(agent_position - np.array([lc_target_x, lc_target_y]))

                # === Execute low-level action ===
                if np.isnan(low_state).any():
                    print(colored(f"[!!!!!!!!!! Warning !!!!!!!!!!] NaN detected in low_state before select_action, timestep {time_step}. Replacing with safe values.", 'red'))
                    if prev_state_14 is not None and not np.isnan(prev_state_14).any():
                        if lc_state_dim == 3:
                            low_state = prev_state_14[3:6].copy()
                        elif lc_state_dim == 6:
                            low_state = prev_state_14[:6].copy()
                        elif lc_state_dim == 11:
                            low_state = np.hstack([prev_state_14[3:6], prev_state_14[6:14]]).astype(np.float32)
                    else:
                        low_state = np.nan_to_num(low_state, nan=0.0, posinf=240, neginf=0.0).astype(np.float32)

                low_action = ppo_agent_lc.select_action(low_state)
                state, reward, terminated, truncated, info = env.step(low_action)
                agent_position = env.agent_pos
                state_14 = env.state_14

                # === NaN detection and replacement ===
                if np.isnan(state).any() or np.isnan(low_state).any():
                    truncated = True
                    reward = -500

                # === Update previous valid state ===
                prev_state = state.copy()
                prev_state_14 = state_14.copy()
                prev_agent_position = agent_position.copy()

                done = terminated or truncated

                dist_to_subgoal = np.linalg.norm(agent_position - np.array([lc_target_x, lc_target_y]))
                # === Determine if low-level completes subgoal, fails, or reaches max steps ===
                if dist_to_subgoal < subgoal_threshold or done or ll_step + 1 >= max_ll_steps:
                    done_lc = True

                ##############################################################################
                # Low-level training
                if lc_train:
                    # === Low-level reward ===
                    reward_lc = -0.05 + 10 * (dist_to_subgoal_old - dist_to_subgoal)
                    # === Angle penalty (encourage smoothness) ===
                    angle_diff = np.abs(np.arctan2(np.sin(env.angle - agent_angle_old),
                                np.cos(env.angle - agent_angle_old)))
                    reward_lc += -20 * angle_diff/(np.pi)
                    angle_abs = np.abs(env.angle)
                    if angle_abs > np.pi/2:
                        excess = angle_abs - np.pi/2
                        reward_lc += - 360 * min(excess, np.pi/36)/(np.pi)
                    if dist_to_subgoal < subgoal_threshold:
                        reward_lc += 50
                    # === Store ===
                    ppo_agent_lc.buffer.rewards.append(reward_lc)
                    ppo_agent_lc.buffer.is_terminals.append(done_lc)
                    lc_current_ep_return += reward_lc
                ##############################################################################
                
                # === Update counters ===
                cumulative_high_reward += reward
                time_step += 1
                t += 1
                ll_step += 1
                if done_lc:
                    break
            
            if lc_train:
                lc_print_running_return += lc_current_ep_return
                lc_print_running_episodes += 1
                lc_log_running_return += lc_current_ep_return
                lc_log_running_episodes += 1

            # === Mixed training: based on subgoal proximity ===
            subgoal_reward = 10 * max((relative_dist_to_subgoal - dist_to_subgoal), -2)
            if lc_train:
                cumulative_high_reward += subgoal_reward
            current_ep_return += cumulative_high_reward
            
            # === Mixed training: based on subgoal proximity ===
            # cumulative_high_reward += 2 * max((relative_dist_to_subgoal - dist_to_subgoal), -5)
            # current_ep_return += cumulative_high_reward

            # === Store high-level experience ===
            ppo_agent.buffer.rewards.append(cumulative_high_reward)
            ppo_agent.buffer.is_terminals.append(done)
            # === Update ===
            if hl_time_step % update_timestep == 0:
                # return per episode
                cur_model_avg_return = cur_model_running_return / cur_model_running_episodes
                if cur_model_avg_return > max_model_avg_return:
                    print("Better Model.")
                    checkpoint_path = os.path.join(directory, f"best_model_time_step{time_step}_std{ppo_agent.action_std}.pth")
                    if lc_train:
                        checkpoint_path_lc = os.path.join(directory, f"best_model_time_step{time_step}_std{ppo_agent_lc.action_std}_lc.pth")
                    print("saving model at : " + checkpoint_path)

                    ############################################################
                    checkpoint_training_state = build_checkpoint_training_state(
                        max_model_avg_return_override=cur_model_avg_return
                    )
                    ppo_agent.save_full(checkpoint_path, training_state=checkpoint_training_state)
                    if lc_train:
                        ppo_agent_lc.save_full(checkpoint_path_lc, training_state=checkpoint_training_state)
                    ############################################################

                    max_model_avg_return = cur_model_avg_return
                cur_model_running_return = 0
                cur_model_running_episodes = 0

                print(
                    "Policy Updated. At Episode : {}  Low-Level Timestep : {}  High-Level Step : {}".format(
                        i_episode, time_step, hl_time_step
                    )
                )
                ppo_agent.update()
                if lc_train:
                    ppo_agent_lc.update()
                
            # Keep action std on the exact high-level schedule so it reaches
            # min_action_std exactly at the end of 2e5 high-level steps.
            if has_continuous_action_space:
                scheduled_action_std = get_scheduled_action_std(
                    initial_action_std=initial_action_std,
                    min_action_std=min_action_std,
                    action_std_decay_rate=action_std_decay_rate,
                    current_high_level_step=hl_time_step,
                    action_std_decay_freq=action_std_decay_freq,
                    num_action_std_decays=num_action_std_decays,
                )
                if not np.isclose(scheduled_action_std, action_std):
                    action_std = scheduled_action_std
                    ppo_agent.set_action_std(action_std)
                    ppo_agent_lc.set_action_std(action_std)
                    print(
                        f"setting actor output action_std to scheduled value : "
                        f"{action_std} at high-level step {hl_time_step}"
                    )

            # log in logging file, record average return over multiple episodes
            if hl_time_step % log_freq == 0:
                log_avg_return = log_running_return / log_running_episodes
                log_avg_return = round(log_avg_return, 4)
                if lc_train:
                    lc_log_avg_return = lc_log_running_return / lc_log_running_episodes
                    lc_log_avg_return = round(lc_log_avg_return, 4)
                else:
                    lc_log_avg_return = 0
                log_f.write(
                    '{},{},{},{},{},{},{}\n'.format(
                        i_episode,
                        time_step,
                        hl_time_step,
                        log_avg_return,
                        action_std,
                        reserved_metric,
                        lc_log_avg_return,
                    )
                )
                log_f.flush()
                log_running_return = 0
                log_running_episodes = 0
                if lc_train:
                    lc_log_running_return = 0
                    lc_log_running_episodes = 0

            # printing average reward
            if hl_time_step % print_freq == 0:
                print_avg_return = print_running_return / print_running_episodes
                print_avg_return = round(print_avg_return, 2)
                if lc_train:
                    lc_print_avg_return = lc_print_running_return / lc_print_running_episodes
                    lc_print_avg_return = round(lc_print_avg_return, 2)
                else:
                    lc_print_avg_return = 0

                print("Episode : {} \t\t Timestep : {} \t\t Average Return H : {} \t\t Average Return L : {}".format(i_episode, time_step, print_avg_return, lc_print_avg_return))

                print_running_return = 0
                print_running_episodes = 0
                if lc_train:
                    lc_print_running_return = 0
                    lc_print_running_episodes = 0

            # save model weights
            if hl_time_step % save_model_freq == 0:
                print("--------------------------------------------------------------------------------------------")
                checkpoint_path = os.path.join(directory, f"timestep_{time_step}_std_{ppo_agent.action_std:.2f}.pth")
                if lc_train:
                    checkpoint_path_lc = os.path.join(directory, f"timestep_{time_step}_std_{ppo_agent_lc.action_std:.2f}_lc.pth")
                print("saving model at : " + checkpoint_path)

                ############################################################
                checkpoint_training_state = build_checkpoint_training_state()
                ppo_agent.save_full(checkpoint_path, training_state=checkpoint_training_state)
                if lc_train:
                    ppo_agent_lc.save_full(checkpoint_path_lc, training_state=checkpoint_training_state)
                ############################################################

                print("model saved")
                print("Elapsed Time  : ", datetime.now().replace(microsecond=0) - start_time)
                print("--------------------------------------------------------------------------------------------")

            # break; if the episode is over
            if done:
                print(colored(f"**** Episode Reward:{current_ep_return} **** ", "yellow"))
                break
            if t == max_ep_len:
                print(colored("**** Episode Terminated **** Reaches Training Episode Time limit.", 'blue'))
        print_running_return += current_ep_return
        print_running_episodes += 1

        log_running_return += current_ep_return
        log_running_episodes += 1

        cur_model_running_return += current_ep_return
        cur_model_running_episodes += 1

        i_episode += 1

    _cleanup_training_resources()

    # print total training time
    print("============================================================================================")
    _end_time = datetime.now().replace(microsecond=0)
    print("Started training at (GMT) : ", start_time)
    print("Finished training at (GMT) : ", _end_time)
    print("Total training time  : ", _end_time - start_time)
    print(f"Final high-level training steps: {hl_time_step}")
    print(f"Final low-level rollout steps: {time_step}")
    print("============================================================================================")
    


if __name__ == '__main__':
    # create ArgumentParser object
    parser = argparse.ArgumentParser(
        description="train_joint: jointly train the high-level and low-level PPO controllers"
    )

    # required arguments: start ID and training times
    parser.add_argument('start_id', type=int, help='Starting ID for training')
    parser.add_argument('train_times', type=int, help='Number of training times')

    # optional arguments: specify checkpoint paths for high-level and low-level models
    parser.add_argument('--checkpoint-path-high', type=str, default=None,
                        help='Path to a high-level PPO checkpoint .pth file')
    parser.add_argument('--checkpoint-path-low', type=str, default=None,
                        help='Path to a low-level PPO checkpoint .pth file')
    parser.add_argument('--cylinder-diameter', type=float, default=None,
                        help='If set, use this geometric cylinder diameter and train against PinballCFD_server_new.')
    parser.add_argument('--flow-reference-diameter', type=float, default=None,
                        help='Reference diameter used only in viscosity scaling. When omitted with --cylinder-diameter, defaults to 16 for geometry-only scaling studies and uses saved/init_<geom>_fd_<ref> when needed.')
    parser.add_argument('--agent-major-axis', type=float, default=None,
                        help='Agent major-axis length. When set, training uses PinballCFD_server_new and defaults to the baseline D=16, flow-reference-diameter=16 unless overridden.')
    parser.add_argument('--re', type=int, default=500,
                        help='Training Reynolds number. Special init folders are used for D=8, FD=8, Re=250 and D=32, FD=32, Re=1000.')
    parser.add_argument('--resume', action='store_true',
                        help='Resume training from the latest high/low checkpoint pair in the resolved checkpoint directory, while reusing the saved progress metadata from the log.')

    # parse command line arguments
    args = parser.parse_args()

    start_id = args.start_id
    train_times = args.train_times
    checkpoint_path_high = args.checkpoint_path_high
    checkpoint_path_low = args.checkpoint_path_low
    cylinder_diameter = args.cylinder_diameter
    flow_reference_diameter = args.flow_reference_diameter
    agent_major_axis = args.agent_major_axis
    reynolds_number = args.re
    resume_latest = args.resume

    # training delayed start prompt
    total_delay = 1  # can be increased if needed, e.g., 10
    interval = total_delay if total_delay < 10 else 10

    for remaining in range(total_delay, 0, -interval):
        print(f"Program will start in {remaining} seconds...")
        time.sleep(interval)

    print("Starting train_joint...")

    start_time = datetime.now().replace(microsecond=0)

    # training loop
    for i in range(start_id, start_id + train_times):
        print(f'\n======================== Training ID = {i} ========================')
        train(
            model_id=i,
            checkpoint_path_high=checkpoint_path_high,
            checkpoint_path_low=checkpoint_path_low,
            cylinder_diameter=cylinder_diameter,
            flow_reference_diameter=flow_reference_diameter,
            agent_major_axis=agent_major_axis,
            reynolds_number=reynolds_number,
            resume_latest=resume_latest,
        )

    end_time = datetime.now().replace(microsecond=0)

    # print training summary
    print(colored("============================================================================================", 'red'))
    print(colored(f"train_joint completed for {train_times} run(s).", 'red'))
    print(colored(f"train_joint start time (GMT) : {start_time}", 'red'))
    print(colored(f"train_joint end time (GMT) : {end_time}", 'red'))
    print(colored(f"train_joint total time : {end_time - start_time}", 'red'))
    print(colored("============================================================================================", 'red'))
    pass
