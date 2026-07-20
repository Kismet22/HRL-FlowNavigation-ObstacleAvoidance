"""train_finetune: train the high-level PPO while keeping the low-level controller fixed."""

import os
import argparse
import torch
import numpy as np
import atexit
from datetime import datetime
from termcolor import colored
import time

####### PPO_METHOD #######
import my_ppo_net_1
from my_ppo_net_1 import Classic_PPO
from PIDcontroller import LowLevelState6PIDController

####### ENVIRONMENT #######
from env_new.env_hierarchical_navigation import HierarchicalNavigationEnv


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

def subgoal_reached(pos, target, threshold=4.0):
    dx = pos[0] - target[0]
    dy = pos[1] - target[1]
    return np.sqrt(dx**2 + dy**2) < threshold


def build_low_level_state6_pid_controller(env, desired_speed=6.0, pid_overrides=None):
    sample_time = float(getattr(env, "dt", 0.075)) * float(getattr(env, "action_interval", 1))
    max_acc = float(env.lc_high[0]) if hasattr(env, "lc_high") else 15.0
    max_yaw_acc = float(env.lc_high[2]) if hasattr(env, "lc_high") and len(env.lc_high) >= 3 else 5.0
    pid_attr_map = {
        "kp_vel": "KP_vel",
        "ki_vel": "KI_vel",
        "kd_vel": "KD_vel",
        "kp_yaw": "KP_yaw",
        "ki_yaw": "KI_yaw",
        "kd_yaw": "KD_yaw",
    }
    controller = LowLevelState6PIDController(
        sample_time=sample_time,
        desired_speed=desired_speed,
        max_acc=max_acc,
        max_yaw_acc=max_yaw_acc,
        limit_mode="component",
        align_heading=False,
        stabilize_heading=True,
        yaw_tracking_mode="heading_reference",
    )
    for key, value in normalize_pid_overrides(**(pid_overrides or {})).items():
        attr_name = pid_attr_map.get(key, key)
        if not hasattr(controller, attr_name):
            raise ValueError(f"Unsupported PID override: {key}")
        setattr(controller, attr_name, float(value))
    return controller


def normalize_pid_overrides(**kwargs):
    return {key: value for key, value in kwargs.items() if value is not None}


def build_pid_config_tag(pid_target_speed, pid_overrides):
    def _fmt(value):
        return f"{float(value):g}".replace("-", "m").replace(".", "p")

    tag_parts = [f"ps_{_fmt(pid_target_speed)}"]
    ordered_keys = [
        ("kpv", "kp_vel"),
        ("kiv", "ki_vel"),
        ("kdv", "kd_vel"),
        ("kpy", "kp_yaw"),
        ("kiy", "ki_yaw"),
        ("kdy", "kd_yaw"),
    ]
    for short_key, key in ordered_keys:
        if key in pid_overrides:
            tag_parts.append(f"{short_key}_{_fmt(pid_overrides[key])}")
    return "_".join(tag_parts)


def format_cylinder_diameter_tag(cylinder_diameter):
    value = float(cylinder_diameter)
    if abs(value - round(value)) < 1e-6:
        return str(int(round(value)))
    return f"{value:g}"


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


def train(
    model_id,
    render_mode=None,
    checkpoint_path_high=None,
    checkpoint_path_low=None,
    low_level_mode="rl",
    pid_target_speed=10.0,
    task_mode="avoid",
    subgoal_radius=4.0,
    max_ll_steps=8,
    pid_kp_vel=None,
    pid_ki_vel=None,
    pid_kd_vel=None,
    pid_kp_yaw=None,
    pid_ki_yaw=None,
    pid_kd_yaw=None,
    cylinder_diameter=None,
):
    print("============================================================================================")
    if low_level_mode not in {"rl", "pid_point"}:
        raise ValueError(f"Unsupported low_level_mode: {low_level_mode}")
    if task_mode not in {"avoid", "free"}:
        raise ValueError(f"Unsupported task_mode: {task_mode}")
    pid_overrides = normalize_pid_overrides(
        kp_vel=pid_kp_vel,
        ki_vel=pid_ki_vel,
        kd_vel=pid_kd_vel,
        kp_yaw=pid_kp_yaw,
        ki_yaw=pid_ki_yaw,
        kd_yaw=pid_kd_yaw,
    )
    #########
    state_dim_mode = 10 if task_mode == "avoid" else 6
    lc_state_dim = 6
    #########

    # continuous action space; else discrete
    has_continuous_action_space = True

    # max time_steps in one episode
    max_steps = 360 if task_mode == "avoid" else 300
    max_ep_len = max_steps + 20

    # Keep the high-level training budget aligned with train_joint.
    hl_max_training_timesteps = int(2e5)

    # Note : print/log frequencies should be more than max_ep_len
    #########
    # print avg reward in the interval (in num timesteps)
    print_freq = 300
    #########

    #########
    # log avg reward in the interval (in num timesteps)
    log_freq = 300
    #########

    #########
    # saving frequent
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

    num_action_std_decays, action_std_decay_freq = build_high_level_std_schedule(
        initial_action_std=initial_action_std,
        min_action_std=min_action_std,
        action_std_decay_rate=action_std_decay_rate,
        total_high_level_steps=hl_max_training_timesteps,
    )

    #########
    # update policy every n timesteps
    update_timestep = 1000
    #########   


    ################ RL Hyperparameters ################
    # training ID, change this to prevent overwriting weights in same env_name folder
    pretrained_model_ID = model_id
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
    # lc_train = True
    lc_train = False
    if low_level_mode == "pid_point" and lc_train:
        print("[Low-Level Controller] PID mode selected; disabling low-level RL training.")
        lc_train = False

    # ppo_path = './models/easy_task/0705_lc.pth' # all direction
    ppo_path = f'./models/exp/lc_dim{lc_state_dim}.pth'

    # set random mode(True : real random mode; else : random.seed(random_seed))
    true_random = True
    if true_random:
        random_seed = 0
    else:
        random_seed = 1
    
    test_mode = True
    switch_range = 1
    theta_mode = False
    switch_mode = task_mode == "free"
    _near_mode = False
    _is_normalize = True
    
    obs_task = task_mode == "avoid"

    _fov = np.pi
    _fov_angle = 180
    # _fov = np.pi/2
    # _fov_angle = 90
    # _fov = 3 * np.pi/2
    # _fov_angle = 270
    # self_center = True
    self_center = False
    r_low = float(subgoal_radius)
    
    input_max = 15.0
    clip_max = 15.0  
    #####################################################


    parser_1 = argparse.ArgumentParser()
    args_1, unknown = parser_1.parse_known_args()
    args_1.action_interval = 10

    if _is_head:
        if obs_task:
            # _start = np.array([float(220), float(64)])
            # _target = np.array([float(64), float(64)])
            # random_range = 56
            _start = np.array([float(180), float(64)])
            _target = np.array([float(64), float(64)])
            random_range = 32
        else:
            _start = np.array([float(240), float(64)])
            _target = np.array([float(160), float(64)])
            random_range = 32
        env_name = f'Flow_env_Upper_dim_{state_dim_mode}_lcforward'
    else:
        if obs_task:
            # _start = np.array([float(220), float(64)])
            # _target = np.array([float(64), float(64)])
            # random_range = 56
            _start = np.array([float(180), float(64)])
            _target = np.array([float(64), float(64)])
            random_range = 32
        else:
            _start = np.array([float(240), float(64)])
            _target = np.array([float(160), float(64)])
            random_range = 32
        if theta_mode:
            env_name = f'Flow_env_Upper_dim_{state_dim_mode}_lcalldirection_actiondim1'
        else:
            if not _near_mode:
                if obs_task:
                    env_name = f'train_5_dim_{state_dim_mode}_small_scale_r_{r_low}_{_fov_angle}'
                else:
                    env_name = f'train_5_dim_{state_dim_mode}_no_obs'
            else:
                env_name = f'Flow_env_Upper_dim_{state_dim_mode}_obstacle_small_scale'

    server_sketch_dir = "PinballCFD_server"
    use_cylinder_specific_init_dirs = False
    cylinder_tag = ""
    diameter_subdir = None
    if cylinder_diameter is not None:
        server_sketch_dir = "PinballCFD_server_new"
        use_cylinder_specific_init_dirs = True
        cylinder_tag = f"_D_{format_cylinder_diameter_tag(cylinder_diameter)}"
        diameter_subdir = f"D_{format_cylinder_diameter_tag(cylinder_diameter)}"
        env_name = f"{env_name}{cylinder_tag}"

    run_name = env_name
    if low_level_mode == "pid_point":
        pid_config_tag = build_pid_config_tag(pid_target_speed=pid_target_speed, pid_overrides=pid_overrides)
        run_name = f"{env_name}_r_{r_low:g}_T_{max_ll_steps}_ll_pid_point_{pid_config_tag}"
    else:
        run_name = f"{env_name}_r_{r_low:g}_T_{max_ll_steps}"

    env = HierarchicalNavigationEnv(
        args_1, max_step=max_steps, start_center=_start, target_center=_target,
        _random_range=random_range, _init_flow_num=flow_seed, _pos_normalize=_is_normalize,
        _is_test=test_mode, _state_dim=state_dim_mode, _is_random=true_random,
        _set_random=random_seed, _switch_range=switch_range, u_range=input_max,
        v_range=input_max, _forward_only=_is_head, _obstacle_avoid=True,
        _theta_mode=theta_mode, _is_switch=switch_mode, u_clip=clip_max,
        v_clip=clip_max, _near_mode=_near_mode, _fov=_fov, _self_center=self_center,
        _server_sketch_dir=server_sketch_dir,
        _use_cylinder_specific_init_dirs=use_cylinder_specific_init_dirs,
        _cylinder_diameter=(16.0 if cylinder_diameter is None else cylinder_diameter),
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
    if diameter_subdir is not None:
        log_dir = os.path.join("PPO_logs", diameter_subdir, run_name)
    else:
        log_dir = os.path.join("PPO_logs", run_name)
    os.makedirs(log_dir, exist_ok=True)

    rl_method = "PPO"
    log_f_name = os.path.join(
        log_dir,
        f"{rl_method}_{run_name}_log_{pretrained_model_ID}_seed_{random_seed}" + ("_normalize.csv" if _is_normalize else ".csv")
    )
    preferred_log_header = (
        "episode,timestep,high_steps,avg_return_in_period,action_std,avg_return_in_period_lc\n"
    )
    legacy_log_header = (
        "episode,timestep,high_steps,avg_return_in_period,action_std,ratio,avg_return_in_period_lc\n"
    )
    legacy_log_f_name = None
    if os.path.exists(log_f_name):
        try:
            with open(log_f_name, "r") as existing_log_f:
                first_line = existing_log_f.readline()
            if first_line == legacy_log_header:
                legacy_log_f_name = log_f_name
                log_f_name = log_f_name[:-4] + "_clean.csv"
                print(
                    f"Legacy 7-column log detected at: {legacy_log_f_name}\n"
                    f"Updated logs will be written to: {log_f_name}"
                )
        except Exception:
            pass

    print(f"Current logging model ID for {run_name}: {pretrained_model_ID}")
    print(f"Logging at: {log_f_name}")

    i_episode, time_step, max_model_avg_return = 0, 0, -np.inf
    # High-Level Steps
    hl_time_step = 0
    log_resume_path = log_f_name if os.path.exists(log_f_name) else legacy_log_f_name
    if log_resume_path is not None and os.path.exists(log_resume_path):
        if log_resume_path == log_f_name:
            print("Warning: Log file already exists. Appending new data.")
        else:
            print(f"Resuming training state from legacy log: {log_resume_path}")
        try:
            with open(log_resume_path, "r") as log_f:
                lines = log_f.readlines()
                if len(lines) >= 2:
                    last_line = lines[-1].strip()
                    print("Last line of log file:")
                    print(last_line)
                    try:
                        last_line_values = last_line.split(',')
                        i_episode = int(last_line_values[0])
                        time_step = int(last_line_values[1])
                        hl_time_step = int(last_line_values[2])
                        max_model_avg_return = float(last_line_values[3])
                        action_std = float(last_line_values[4])
                        print(f"Loaded from last log entry: i_episode={i_episode}, "
                            f"time_step={time_step}, high_steps={hl_time_step}, max_model_avg_return={max_model_avg_return}, std={action_std}")
                    except ValueError:
                        print("Failed to parse last line. Starting from 0.")
        except Exception as e:
            print(f"Failed to read log file: {e}")
    else:
        try:
            with open(log_f_name, "w") as log_f:
                log_f.write(preferred_log_header)
                print("Log file created and header written.")
        except Exception as e:
            print(f"Failed to create log file: {e}")

    if diameter_subdir is not None:
        checkpoint_dir = os.path.join(
            "PPO_preTrained",
            diameter_subdir,
            run_name,
            f"PPO_{run_name}_ID_{pretrained_model_ID}_seed_{random_seed}",
        )
    else:
        checkpoint_dir = os.path.join(
            "PPO_preTrained",
            run_name,
            f"PPO_{run_name}_ID_{pretrained_model_ID}_seed_{random_seed}",
        )
    os.makedirs(checkpoint_dir, exist_ok=True)
    print(f"Checkpoint save directory: {checkpoint_dir}")
    directory = checkpoint_dir

    ###########################################################
    # -------------------- Print training information -----------------------
    ###########################################################

    print("="*80)
    print(f"Max high-level training steps: {hl_max_training_timesteps}")
    print(f"Equivalent low-level rollout steps (max): {hl_max_training_timesteps * max_ll_steps}")
    print(f"Max timesteps per episode: {max_ep_len}")
    print(f"Task mode: {task_mode}")
    print(f"Subgoal radius r: {r_low}")
    print(f"Low-level horizon T: {max_ll_steps}")
    print(f"Low-level mode: {low_level_mode}")
    print(f"Cylinder diameter: {16.0 if cylinder_diameter is None else cylinder_diameter}")
    print(f"Server sketch: {server_sketch_dir}")
    if low_level_mode == "pid_point":
        print(f"PID target speed: {pid_target_speed}")
        if pid_overrides:
            print(f"PID gain overrides: {pid_overrides}")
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

    ppo_agent_lc = None
    pid_controller = None
    if low_level_mode == "pid_point":
        print(f"[Low-Level Controller] Using PID point tracker, target speed = {pid_target_speed}")
        pid_controller = build_low_level_state6_pid_controller(
            env,
            desired_speed=pid_target_speed,
            pid_overrides=pid_overrides,
        )
    elif lc_train:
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

    if checkpoint_path_low and low_level_mode == "rl":
        print(f"Loading low-level checkpoint from: {checkpoint_path_low}")
        ppo_agent_lc.load_full(checkpoint_path_low)
    elif checkpoint_path_low and low_level_mode == "pid_point":
        print("[Low-Level Controller] PID mode ignores low-level RL checkpoints.")

    if low_level_mode == "rl" and not lc_train and ppo_agent_lc is not None:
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
        if ppo_agent_lc is not None:
            ppo_agent_lc.set_action_std(action_std)
        print(f"Synchronized action std to high-level schedule at step {hl_time_step}: {action_std}")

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
    subgoal_threshold = 1.0
    if _is_head:
        print(colored("**** Forward Mode **** ", 'green'))
    else:
        print(colored("**** Normal Mode **** ", 'green'))

    while hl_time_step < hl_max_training_timesteps:
        state, info = env.reset()
        state_14 = env.state_14
        agent_position = env.agent_pos
        target_position = env.target_position
        if pid_controller is not None:
            pid_controller.reset()

        prev_state = state.copy()
        prev_state_14 = state_14.copy()
        prev_agent_position = agent_position.copy()

        print("position_reset:", agent_position)

        current_ep_return = 0
        lc_current_ep_return = 0 if lc_train else None
        t = 0
        done = False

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

        while not done and t < max_ep_len and hl_time_step < hl_max_training_timesteps:
            high_state = state
            high_action = ppo_agent.select_action(high_state)
            high_action = np.clip(high_action, env.low, env.high)
            hl_time_step += 1

            agent_position = env.agent_pos

            # lc_target_x, lc_target_y = compute_subgoal(pos=agent_position, angle=high_action[0], r=high_action[1])
            if _is_head:
                lc_target_x, lc_target_y = compute_subgoal_forward(pos=agent_position, angle=high_action, r=r_low)
            else:
                if not theta_mode:
                    vec = high_action
                    norm = np.linalg.norm(vec) + 1e-6
                    vec = vec / norm
                    high_action = np.arctan2(vec[1], vec[0])
                lc_target_x, lc_target_y = compute_subgoal(pos=agent_position, angle=high_action, r=r_low)
            relative_dist_to_subgoal = np.linalg.norm(agent_position - np.array([lc_target_x, lc_target_y]))

            cumulative_high_reward = 0
            ll_step = 0
            done_lc = False

            # === Smoothness penalty for high-level action difference ===
            if prev_high_action is not None:
                high_action_diff = np.linalg.norm(high_action - prev_high_action)
                smoothness_penalty = -5 * high_action_diff/np.pi
                cumulative_high_reward += smoothness_penalty
            prev_high_action = high_action.copy()


            lc_current_ep_return = 0
            while ll_step < max_ll_steps:
                agent_angle_old = env.angle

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

                if low_level_mode == "pid_point":
                    desired_speed = min(pid_target_speed, max(0.0, float(np.linalg.norm(low_state[3:5]))))
                    low_action = pid_controller.control_from_low_state(
                        low_state=low_state,
                        desired_speed=desired_speed,
                    )
                    low_action = env.clip_action(low_action)
                else:
                    low_action = ppo_agent_lc.select_action(low_state)
                state, reward, terminated, truncated, info = env.step(low_action)
                agent_position = env.agent_pos
                state_14 = env.state_14

                if np.isnan(state).any() or np.isnan(low_state).any():
                    truncated = True
                    reward = -500

                prev_state = state.copy()
                prev_state_14 = state_14.copy()
                prev_agent_position = agent_position.copy()

                done = terminated or truncated

                dist_to_subgoal = np.linalg.norm(agent_position - np.array([lc_target_x, lc_target_y]))

                if dist_to_subgoal < subgoal_threshold or done or ll_step + 1 >= max_ll_steps:
                    done_lc = True

                ##############################################################################
                if lc_train:
                    reward_lc = -0.05 + 10 * (dist_to_subgoal_old - dist_to_subgoal)
                    angle_diff = np.abs(np.arctan2(np.sin(env.angle - agent_angle_old),
                                np.cos(env.angle - agent_angle_old)))
                    reward_lc += -20 * angle_diff/(np.pi)
                    angle_abs = np.abs(env.angle)
                    if angle_abs > np.pi/2:
                        excess = angle_abs - np.pi/2
                        reward_lc += - 360 * min(excess, np.pi/36)/(np.pi)
                    if dist_to_subgoal < subgoal_threshold:
                        reward_lc += 50
                    ppo_agent_lc.buffer.rewards.append(reward_lc)
                    ppo_agent_lc.buffer.is_terminals.append(done_lc)
                    lc_current_ep_return += reward_lc
                ##############################################################################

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

            subgoal_reward = 10 * max((relative_dist_to_subgoal - dist_to_subgoal), -2)
            if lc_train:
                cumulative_high_reward += subgoal_reward
            current_ep_return += cumulative_high_reward

            ppo_agent.buffer.rewards.append(cumulative_high_reward)
            ppo_agent.buffer.is_terminals.append(done)

            # === Update ===
            if hl_time_step % update_timestep == 0:
                # return per episode
                cur_model_avg_return = cur_model_running_return / cur_model_running_episodes
                if cur_model_avg_return > max_model_avg_return:
                    print("Better Model.")
                    # checkpoint_path = directory + f"best_model_time_step{time_step}_std{ppo_agent.action_std}.pth"
                    checkpoint_path = os.path.join(directory, f"best_model_time_step{time_step}_std{ppo_agent.action_std}.pth")
                    if lc_train:
                        # checkpoint_path_lc = directory + f"best_model_time_step{time_step}_std{ppo_agent_lc.action_std}_lc.pth"
                        checkpoint_path_lc = os.path.join(directory, f"best_model_time_step{time_step}_std{ppo_agent_lc.action_std}_lc.pth")
                    print("saving model at : " + checkpoint_path)

                    ############################################################
                    ppo_agent.save_full(checkpoint_path)
                    if lc_train:
                        ppo_agent_lc.save_full(checkpoint_path_lc)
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

            # Keep action std on the exact high-level schedule.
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
                    if ppo_agent_lc is not None:
                        ppo_agent_lc.set_action_std(action_std)
                    print(
                        f"setting actor output action_std to scheduled value : "
                        f"{action_std} at high-level step {hl_time_step}"
                    )

            # log in logging file
            if hl_time_step % log_freq == 0:
                # log average return till last episode
                log_avg_return = log_running_return / log_running_episodes
                log_avg_return = round(log_avg_return, 4)
                if lc_train:
                    lc_log_avg_return = lc_log_running_return / lc_log_running_episodes
                    lc_log_avg_return = round(lc_log_avg_return, 4)
                else:
                    lc_log_avg_return = 0
                log_f.write('{},{},{},{},{},{}\n'.format(
                    i_episode,
                    time_step,
                    hl_time_step,
                    log_avg_return,
                    action_std,
                    lc_log_avg_return,
                ))
                log_f.flush()
                log_running_return = 0
                log_running_episodes = 0
                if lc_train:
                    lc_log_running_return = 0
                    lc_log_running_episodes = 0

            # printing average reward
            if hl_time_step % print_freq == 0:
                # print average reward till last episode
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
                # checkpoint_path = directory + f"timestep_{time_step}_std_{ppo_agent.action_std:.2f}.pth"
                checkpoint_path = os.path.join(directory, f"timestep_{time_step}_std_{ppo_agent.action_std:.2f}.pth")
                if lc_train:
                    # checkpoint_path_lc = directory + f"timestep_{time_step}_std_{ppo_agent_lc.action_std:.2f}_lc.pth"
                    checkpoint_path_lc = os.path.join(directory, f"timestep_{time_step}_std_{ppo_agent_lc.action_std:.2f}_lc.pth")
                print("saving model at : " + checkpoint_path)

                ############################################################
                ppo_agent.save_full(checkpoint_path)
                if lc_train:
                    ppo_agent_lc.save_full(checkpoint_path_lc)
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

    # print total_step training time
    print("============================================================================================")
    _end_time = datetime.now().replace(microsecond=0)
    print("Started training at (GMT) : ", start_time)
    print("Finished training at (GMT) : ", _end_time)
    print("Total training time  : ", _end_time - start_time)
    print(f"Final high-level training steps: {hl_time_step}")
    print("============================================================================================")
    


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="train_finetune: train the high-level controller with a frozen low-level policy/controller"
    )

    parser.add_argument('start_id', type=int, help='Starting ID for training')
    parser.add_argument('train_times', type=int, help='Number of training times')

    parser.add_argument('--checkpoint-path-high', type=str, default=None,
                        help='Path to a high-level PPO checkpoint .pth file')
    parser.add_argument('--checkpoint-path-low', type=str, default=None,
                        help='Path to a low-level PPO checkpoint .pth file')
    parser.add_argument('--low-level-mode', type=str, choices=['rl', 'pid_point'], default='rl',
                        help='Choose RL low-level policy or PID point-tracking controller.')
    parser.add_argument('--task', type=str, choices=['avoid', 'free'], default='avoid',
                        help='Training task mode. Use free to match the no-obstacle task setting.')
    parser.add_argument('--subgoal-radius', type=float, default=4.0,
                        help='Subgoal radius r used by the high-level controller.')
    parser.add_argument('--max-ll-steps', type=int, default=8,
                        help='Maximum number of low-level rollout steps per high-level subgoal.')
    parser.add_argument('--pid-speed', type=float, default=6.0,
                        help='Desired cruise speed used when low-level mode is pid_point.')
    parser.add_argument('--pid-kp-vel', type=float, default=None,
                        help='Override velocity-loop proportional gain for the PID low-level controller.')
    parser.add_argument('--pid-ki-vel', type=float, default=None,
                        help='Override velocity-loop integral gain for the PID low-level controller.')
    parser.add_argument('--pid-kd-vel', type=float, default=None,
                        help='Override velocity-loop derivative gain for the PID low-level controller.')
    parser.add_argument('--pid-kp-yaw', type=float, default=None,
                        help='Override yaw-loop proportional gain for the PID low-level controller.')
    parser.add_argument('--pid-ki-yaw', type=float, default=None,
                        help='Override yaw-loop integral gain for the PID low-level controller.')
    parser.add_argument('--pid-kd-yaw', type=float, default=None,
                        help='Override yaw-loop derivative gain for the PID low-level controller.')
    parser.add_argument('--cylinder-diameter', type=float, default=None,
                        help='If set, train this run against PinballCFD_server_new and sample flows from saved/init_<d>.')

    args = parser.parse_args()

    start_id = args.start_id
    train_times = args.train_times
    checkpoint_path_high = args.checkpoint_path_high
    checkpoint_path_low = args.checkpoint_path_low
    low_level_mode = args.low_level_mode
    task_mode = args.task
    subgoal_radius = args.subgoal_radius
    max_ll_steps = args.max_ll_steps
    pid_target_speed = args.pid_speed
    pid_kp_vel = args.pid_kp_vel
    pid_ki_vel = args.pid_ki_vel
    pid_kd_vel = args.pid_kd_vel
    pid_kp_yaw = args.pid_kp_yaw
    pid_ki_yaw = args.pid_ki_yaw
    pid_kd_yaw = args.pid_kd_yaw
    cylinder_diameter = args.cylinder_diameter

    total_delay = 1
    interval = total_delay if total_delay < 10 else 10

    for remaining in range(total_delay, 0, -interval):
        print(f"Training will start in {remaining} seconds...")
        time.sleep(interval)

    print("Starting train_finetune...")

    start_time = datetime.now().replace(microsecond=0)

    for i in range(start_id, start_id + train_times):
        print(f'\n======================== Training ID = {i} ========================')
        train(
            model_id=i,
            checkpoint_path_high=checkpoint_path_high,
            checkpoint_path_low=checkpoint_path_low,
            low_level_mode=low_level_mode,
            task_mode=task_mode,
            subgoal_radius=subgoal_radius,
            max_ll_steps=max_ll_steps,
            pid_target_speed=pid_target_speed,
            pid_kp_vel=pid_kp_vel,
            pid_ki_vel=pid_ki_vel,
            pid_kd_vel=pid_kd_vel,
            pid_kp_yaw=pid_kp_yaw,
            pid_ki_yaw=pid_ki_yaw,
            pid_kd_yaw=pid_kd_yaw,
            cylinder_diameter=cylinder_diameter,
        )

    end_time = datetime.now().replace(microsecond=0)

    print(colored("============================================================================================", 'red'))
    print(colored(f"train_finetune completed for {train_times} run(s).", 'red'))
    print(colored(f"train_finetune start time (GMT) : {start_time}", 'red'))
    print(colored(f"train_finetune end time (GMT) : {end_time}", 'red'))
    print(colored(f"train_finetune total time : {end_time - start_time}", 'red'))
    print(colored("============================================================================================", 'red'))
    pass
