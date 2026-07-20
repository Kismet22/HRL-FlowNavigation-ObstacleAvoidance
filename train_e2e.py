"""train_e2e: end-to-end PPO baseline without hierarchical decomposition."""

import gym
import os
import argparse
import torch
import numpy as np
from datetime import datetime
from termcolor import colored
import time

####### PPO_METHOD #######
import my_ppo_net_1
from my_ppo_net_1 import Classic_PPO

####### ENVIRONMENT #######
from env_new.env_e2e_navigation import EndToEndNavigationEnv


####### DEVICE #######
device = my_ppo_net_1.device


def train(model_id, render_mode=None, checkpoint_path=None):
    print("============================================================================================")

    
    has_continuous_action_space = True    # continuous action space; else discrete
    # max_steps = 300
    # max_steps = 200
    max_steps = 360                       # max time_steps in one episode
    max_ep_len = max_steps + 20

    # ==========================
    # Training Configuration
    # ==========================
    # # ---- Training Control ----
    # max_training_timesteps = int(8e5)     # total training timesteps
    # update_timestep = max_ep_len * 10     # policy update interval (in timesteps)

    # # ---- Logging & Saving ----
    # print_freq = max_ep_len * 5           # print average reward every n timesteps
    # log_freq = max_ep_len * 5             # log average reward every n timesteps
    # save_model_freq = int(1e4)            # model saving frequency (in timesteps)

    # # ---- Action Std Decay ----
    # action_std_decay_freq = int(5e4)      # frequency (in timesteps) to decay action std

    # ---- Training Control ----
    max_training_timesteps = 2 * int(6e5)     # total training timesteps
    update_timestep = int(1e4)     # policy update interval (in timesteps)

    # ---- Logging & Saving ----
    print_freq = 1500          # print average reward every n timesteps
    log_freq = 1500            # log average reward every n timesteps
    save_model_freq = int(2e4)            # model saving frequency (in timesteps)

    # ---- Action Std Decay ----
    action_std_decay_freq = int(6e4)      # frequency (in timesteps) to decay action std

    action_std = 0.5                      # initial std for action distribution
    action_std_decay_rate = 0.02          # linear decay rate of action std
    min_action_std = 0.1                  # lower bound for action std

    # ---- Model ID ----
    pretrained_model_ID = model_id        # prevent overwriting weights in same env folder
    #####################################################

    ################ PPO Settings ################
    K_epochs = 40
    eps_clip = 0.2  # clip rate for PPO
    gamma = 0.99  # discount factor γ
    lr_actor = 0.0001  # learning rate for actor network
    lr_critic = 0.0002  # learning rate for critic network
    #####################################################

    ################ Env Settings ################
    flow_seed = 0  # set flow seed if required (0 = no random seed)

    true_random = True
    if true_random:
        random_seed = 0
    else:
        random_seed = 1

    test_mode = True
    _switch_range = 1
    
    # switch_mode = True
    switch_mode = False

    _is_normalize = True
    # _is_normalize = False

    acc_max = 15.0
    #####################################################
    

    ################ Env Settings ################
    state_dim_mode = 10
    env_name = f'10_RL_obstacle_state_dim_{state_dim_mode}'

    parser_1 = argparse.ArgumentParser()
    args_1, unknown = parser_1.parse_known_args()
    args_1.action_interval = 10


    _start = np.array([float(180), float(64)])
    _target = np.array([float(64), float(64)])
    _random_range = 32

    env = EndToEndNavigationEnv(args_1, max_step=max_steps, start_center=_start, target_center=_target, _random_range=_random_range, _switch_range=_switch_range, 
    _init_flow_num=flow_seed, _pos_normalize=_is_normalize, _state_dim=state_dim_mode, 
    _is_random = true_random, _set_random=random_seed, _is_test = test_mode, _is_switch = switch_mode, u_range=acc_max, v_range=acc_max, u_clip=acc_max, v_clip=acc_max)


    # state space dimension
    state_dim = env.observation_space.shape[0]

    # action space dimension
    action_output_scale = np.array([])
    action_output_bias = np.array([])
    if has_continuous_action_space:
        action_dim = env.action_space.shape[0]
        action_output_scale = (env.action_space.high - env.action_space.low) / 2.0
        action_output_bias = (env.action_space.high + env.action_space.low) / 2.0

    else:
        action_dim = env.action_space.n
    #####################################################

    # log files for multiple runs are NOT overwritten

    log_dir = "PPO_logs"
    ######################

    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    log_dir = log_dir + '/' + env_name + '/'
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    rl_method = '/PPO'
    ######################
    log_f_name = log_dir + rl_method + env_name + "_log_" + str(pretrained_model_ID) + "_seed_" + str(random_seed) + ".csv"

    print("current logging model ID for " + env_name + " : ", pretrained_model_ID)
    print("logging at : " + log_f_name)

    if os.path.exists(log_f_name):
        print(f"Warning: Log file for model ID {pretrained_model_ID} already exists. Appending new data.")
        try:
            with open(log_f_name, "r") as log_f:
                lines = log_f.readlines()
                if lines:
                    last_line = lines[-1]
                    print("Last log line:")
                    print(last_line)
                else:
                    print("Log file is empty; cannot read the last line.")
        except Exception as e:
            print(f"Failed to read log file: {e}")
    else:
        try:
            with open(log_f_name, "w+") as log_f:
                log_f.write('episode,timestep,avg_return_in_period,action_std,reserved_metric\n')
                print("Log header written successfully.")
        except Exception as e:
            print(f"Failed to write log file: {e}")
    log_f.close()

    directory = "PPO_preTrained"
    ######################

    if not os.path.exists(directory):
        os.makedirs(directory)

    method_name = "PPO_{}_ID_{}_seed_{}"
    ######################

    directory = directory + '/' + env_name + '/' + method_name.format(env_name, pretrained_model_ID, random_seed) + '/'

    if not os.path.exists(directory):
        os.makedirs(directory)

    print("save checkpoint directory : " + directory)
    ##################################################### 

    print("--------------------------------------------------------------------------------------------")
    print("max training timesteps : ", max_training_timesteps)
    print("max timesteps per episode : ", max_ep_len)
    print("model saving frequency : " + str(save_model_freq) + " timesteps")
    print("log frequency : " + str(log_freq) + " timesteps")
    print("printing average reward over episodes in last : " + str(print_freq) + " timesteps")
    print("--------------------------------------------------------------------------------------------")
    print("state space dimension : ", state_dim)
    print("action space dimension : ", action_dim)
    print("--------------------------------------------------------------------------------------------")
    if has_continuous_action_space:
        print("Initializing a continuous action space policy")
        print("--------------------------------------------------------------------------------------------")
        print("starting std of action distribution : ", action_std)
        print("decay rate of std of action distribution : ", action_std_decay_rate)
        print("minimum std of action distribution : ", min_action_std)
        print("decay frequency of std of action distribution : " + str(action_std_decay_freq) + " timesteps")
    else:
        print("Initializing a discrete action space policy")
    print("--------------------------------------------------------------------------------------------")
    print("RL_METHOD update frequency : " + str(update_timestep) + " timesteps")
    print("RL_METHOD K epochs : ", K_epochs)
    print("RL_METHOD epsilon clip : ", eps_clip)
    print("discount factor (gamma) : ", gamma)
    print("--------------------------------------------------------------------------------------------")
    print("optimizer learning rate actor : ", lr_actor)
    print("optimizer learning rate critic : ", lr_critic)
    if random_seed:
        print("--------------------------------------------------------------------------------------------")
        print("setting random seed to ", random_seed)
        # torch.manual_seed(random_seed)
        np.random.seed(random_seed)
    print("============================================================================================")
    #####################################################

    ################# training procedure ################
    ppo_agent = Classic_PPO(state_dim, action_dim, lr_actor, lr_critic, gamma, K_epochs, eps_clip,
                            has_continuous_action_space,
                            action_std, continuous_action_output_scale=action_output_scale,
                            continuous_action_output_bias=action_output_bias)

    if checkpoint_path:
        print(f"Loading checkpoint from: {checkpoint_path}")
        ppo_agent.load_full(checkpoint_path)
        print("Model loaded successfully.")
        print("============================================================================================")
        time_step = 0
        i_episode = 0
        max_model_avg_return = -np.inf
        if os.path.exists(log_f_name):
            with open(log_f_name, "r") as log_f:
                lines = log_f.readlines()
                if lines:
                    try:
                        last_line_values = last_line.strip().split(',')
                        i_episode = int(last_line_values[0])
                        time_step = int(last_line_values[1])
                        max_model_avg_return = float(last_line_values[2])
                        _init_std = float(last_line_values[3])
                        action_std = _init_std
                        log_f.close()
                        print(f"Loaded values from the last log entry: i_episode = {i_episode}, time_step = {time_step}, max_model_avg_return = {max_model_avg_return}")
                    except ValueError as e:
                        print(f"Failed to parse the last log line: {e}")
                else:
                    print("Log file is empty; cannot read the last line.")
        else:
            print("Log file does not exist; metrics cannot be resumed.")

    else:
        print("Model created successfully.")
        time_step = 0
        i_episode = 0
        max_model_avg_return = -np.inf


    # printing and logging variables
    print_running_return = 0
    print_running_episodes = 0
    log_running_return = 0
    log_running_episodes = 0
    cur_model_running_return = 0
    cur_model_running_episodes = 0
    
    # write training data
    log_f = open(log_f_name, "a")
    # track total training time
    start_time = datetime.now().replace(microsecond=0)
    print("Started training at (GMT) : ", start_time)
    print("============================================================================================")
    reserved_metric = 1.0
    # training loop
    while time_step <= max_training_timesteps:
        state, info = env.reset()
        print("position_reset:", env.agent_pos)

        current_ep_return = 0
        for t in range(1, max_ep_len + 1):
            # select action with policy
            action = ppo_agent.select_action(state)

            state, reward, terminated, truncated, info = env.step(action)
            # print(f"Step Reward:{reward}")
            # time.sleep(1)

            done = terminated or truncated

            # saving reward and is_terminals
            ppo_agent.buffer.rewards.append(reward)
            ppo_agent.buffer.is_terminals.append(done)

            # saving next_state
            state_next = torch.tensor(state, device=device, dtype=torch.float32)
            ppo_agent.buffer.next_states.append(state_next)

            time_step += 1
            current_ep_return += reward

            # update RL agent
            if time_step % update_timestep == 0:
                cur_model_avg_return = cur_model_running_return / cur_model_running_episodes
                if cur_model_avg_return > max_model_avg_return:
                    print("Better Model.")
                    checkpoint_path = directory + f"best_model_time_step{time_step}_std{ppo_agent.action_std}.pth"
                    print("saving model at : " + checkpoint_path)

                    ############################################################
                    ppo_agent.save_full(checkpoint_path)
                    ############################################################

                    max_model_avg_return = cur_model_avg_return
                cur_model_running_return = 0
                cur_model_running_episodes = 0

                print("Policy Updated. At Episode : {}  Timestep : {}".format(i_episode, time_step))
                ppo_agent.update()

            # if continuous action space; then decay action std of output action distribution
            if has_continuous_action_space and time_step % action_std_decay_freq == 0:
                action_std = ppo_agent.decay_action_std(action_std_decay_rate, min_action_std)

            if time_step % log_freq == 0:
                # log average return till last episode
                log_avg_return = log_running_return / log_running_episodes
                log_avg_return = round(log_avg_return, 4)
                log_f.write('{},{},{},{},{}\n'.format(i_episode, time_step, log_avg_return, action_std, reserved_metric))
                log_f.flush()
                log_running_return = 0
                log_running_episodes = 0

            # printing average reward
            if time_step % print_freq == 0:
                # print average reward till last episode
                print_avg_return = print_running_return / print_running_episodes
                print_avg_return = round(print_avg_return, 2)

                print("Episode : {} \t\t Timestep : {} \t\t Average Return : {}".format(i_episode, time_step,
                                                                                        print_avg_return))

                print_running_return = 0
                print_running_episodes = 0

            # save model weights
            if time_step % save_model_freq == 0:
                print("--------------------------------------------------------------------------------------------")
                checkpoint_path = directory + f"timestep_{time_step}_std_{ppo_agent.action_std:.2f}.pth"
                print("saving model at : " + checkpoint_path)

                ############################################################
                ppo_agent.save_full(checkpoint_path)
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

    log_f.close()
    # env.close()
    env.terminate()

    # print total_step training time
    print("============================================================================================")
    _end_time = datetime.now().replace(microsecond=0)
    print("Started training at (GMT) : ", start_time)
    print("Finished training at (GMT) : ", _end_time)
    print("Total training time  : ", _end_time - start_time)
    print("============================================================================================")
    


if __name__ == '__main__':
    """
    (conda Env: pytorch310) python ./train_e2e.py start_id train_times
    """
    parser = argparse.ArgumentParser(
        description="train_e2e: train a single-level end-to-end PPO baseline"
    )
    parser.add_argument('start_id', type=int, help='Starting ID for training')
    parser.add_argument('train_times', type=int, help='Number of training times')
    # parser.add_argument('--use-gpu', action='store_true', help='Use GPU if CUDA is available')
    parser.add_argument('--checkpoint-path', type=str, default=None, help='Path to a PPO checkpoint .pth file')

    args = parser.parse_args()

    start_id = args.start_id
    train_times = args.train_times
    checkpoint_path = args.checkpoint_path

    total_delay = 1
    interval = total_delay if total_delay < 10 else 10

    for remaining in range(total_delay, 0, -interval):
        print(f"Program will start in {remaining} seconds...")
        time.sleep(interval)

    print("Starting train_e2e...")

    start_time = datetime.now().replace(microsecond=0)
    for i in range(start_id, start_id + train_times):
        print(f'======================== Training ID = {i} ========================')
        train(i, checkpoint_path=checkpoint_path)
        # if i:
        #     train(i)
        # else:
        #     train(i, checkpoint_path=checkpoint_path)

    print(
        colored("============================================================================================", 'red'))
    print(colored(f"train_e2e completed for {train_times} run(s).", 'red'))
    end_time = datetime.now().replace(microsecond=0)
    print(colored(f"train_e2e start time (GMT) : {start_time}", 'red'))
    print(colored(f"train_e2e end time (GMT) : {end_time}", 'red'))
    print(colored(f"train_e2e total time : {end_time - start_time}", 'red'))
    print(
        colored(f"============================================================================================", 'red'))

    pass
