# Training Entry Points

This repository provides three training entry points:

- `train_joint.py`: jointly train the high-level PPO and the low-level PPO
- `train_finetune.py`: train only the high-level policy while keeping the low-level controller frozen, either as an RL policy or as a PID point tracker
- `train_e2e.py`: single-level end-to-end PPO baseline without hierarchical decomposition

Environment-specific notes are documented in [env_new/README_EN.md](env_new/README_EN.md). The Chinese version is [env_new/README.md](env_new/README.md).

## Before Running

- Run all three scripts from the repository root.
- On this machine, `python` still points to Python 2.7, so use `python3`.
- The full training scripts expect the corresponding `PinballCFD_server` or `PinballCFD_server_new` directories to exist locally. The code auto-searches this repository and its parent directories for those assets, and can also use the environment variables documented in [EXTERNAL_ASSETS.md](EXTERNAL_ASSETS.md).
- Training logs are written to `PPO_logs/` by default, and checkpoints are written to `PPO_preTrained/`.
- `start_id train_times` means the script will run `start_id, start_id + 1, ..., start_id + train_times - 1`.

## Which Trainer Should You Use?

| Script | What is trained | Low-level source | Typical use |
| --- | --- | --- | --- |
| `train_joint.py` | high-level + low-level | low-level PPO | Main HRL method |
| `train_finetune.py` | high-level only | frozen low-level RL or PID | Ablations with a fixed low-level controller |
| `train_e2e.py` | single-level PPO | no hierarchy | Baseline |

## `train_joint.py`

### Role

`train_joint.py` is the current joint-training entry point. It trains both:

- the high-level policy, which proposes local subgoals
- the low-level policy, which converts those subgoals into control actions

In the current release, this script is hard-wired to the no-obstacle training line, because `obs_task = False`, and it also enables direction switching by default with `switch_mode = True`.

### Command Format

```bash
python3 train_joint.py START_ID TRAIN_TIMES [OPTIONS]
```

### Command-Line Arguments

| Argument | Type | Meaning |
| --- | --- | --- |
| `start_id` | `int` | First run ID in the batch |
| `train_times` | `int` | Number of consecutive run IDs to execute |
| `--checkpoint-path-high` | `str` | Path to a high-level PPO checkpoint `.pth` file |
| `--checkpoint-path-low` | `str` | Path to a low-level PPO checkpoint `.pth` file |
| `--cylinder-diameter` | `float` | Geometric cylinder diameter; when set, the script switches to `PinballCFD_server_new`-style paths |
| `--flow-reference-diameter` | `float` | Reference diameter used for viscosity scaling; useful when geometry scaling and flow scaling are intentionally separated |
| `--agent-major-axis` | `float` | Agent major-axis length for geometry-scaling experiments |
| `--re` | `int` | Reynolds number, default `500` |
| `--resume` | flag | Search the resolved checkpoint directory for the latest matching high/low checkpoint pair and resume progress using the saved log metadata |

### Example

```bash
python3 train_joint.py 1 2 --cylinder-diameter 32 --flow-reference-diameter 32 --re 1000
```

This means:

- start from run ID `1`
- execute `2` runs, namely `ID=1` and `ID=2`
- use cylinder diameter `32`
- use reference diameter `32` for flow scaling
- train at `Re=1000`

### Important Settings Not Exposed Through CLI

The following experiment-defining variables are still edited directly inside `train_joint.py`:

| Variable | Default | Meaning |
| --- | --- | --- |
| `base_subgoal_radius` | `4` | Base local-subgoal radius. This is the main setting behind the local target radius |
| `subgoal_radius` | `2 if obs_task else base_subgoal_radius` | Actual radius used to place local subgoals. In the current no-obstacle setup, it equals `base_subgoal_radius` |
| `max_ll_steps` | `3.5 * base_subgoal_radius` | Maximum number of low-level rollout steps per high-level command. This is effectively the high-level command interval |
| `subgoal_threshold` | `1.0` | Early-stop radius for deciding that the low-level controller has reached the current local subgoal |
| `args_1.action_interval` | `10` | Number of simulator steps for which each low-level action is held |
| `hl_max_training_timesteps` | `2e5` | Total high-level training budget |
| `update_timestep` | `1000` | PPO update frequency, counted in high-level steps |
| `print_freq` / `log_freq` / `save_model_freq` | `300 / 300 / 2000` | Print, log, and checkpoint frequencies, counted in high-level steps |
| `initial_action_std` / `action_std_decay_rate` / `min_action_std` | `0.5 / 0.02 / 0.1` | Exploration-noise schedule for the continuous PPO policy |
| `lc_train` | `True` | Whether the low-level PPO is actually trained. Changing this turns the experiment away from true joint training |
| `obs_task` | `False` | The current joint script is not configured as the obstacle-avoidance version |
| `_start` / `_target` / `random_range` | currently `([240, 64], [160, 64], 32)` | Start center, target center, and reset randomization range |
| `switch_mode` / `switch_probability` | `True / 0.5` | Whether both flow directions are mixed, and the probability of sampling the downstream direction |
| `flow_seed` | `0` | Initial flow selector passed into the environment |
| `true_random` / `random_seed` | `True / 0 or 1` | Whether the environment is fully random. The explicit seed only matters when `true_random=False` |

## `train_finetune.py`

### Role

`train_finetune.py` trains only the high-level policy. The low-level controller is no longer jointly optimized. Instead, it is either:

- a frozen low-level RL policy, or
- a PID point-tracking controller

Compared with `train_joint.py`, this script already exposes more ablation-relevant knobs through CLI, including `avoid/free`, subgoal radius, and the high-level horizon over low-level steps.

### Command Format

```bash
python3 train_finetune.py START_ID TRAIN_TIMES [OPTIONS]
```

### Command-Line Arguments

| Argument | Type | Meaning |
| --- | --- | --- |
| `start_id` | `int` | First run ID in the batch |
| `train_times` | `int` | Number of consecutive run IDs to execute |
| `--checkpoint-path-high` | `str` | Path to a high-level PPO checkpoint `.pth` file |
| `--checkpoint-path-low` | `str` | Path to a low-level PPO checkpoint `.pth` file; only meaningful when `--low-level-mode rl` |
| `--low-level-mode` | `rl` or `pid_point` | Choose a frozen RL low-level policy or a PID point tracker |
| `--task` | `avoid` or `free` | `avoid` means the obstacle-avoidance task, `free` means the no-obstacle task |
| `--subgoal-radius` | `float` | Radius used by the high-level policy when creating local subgoals |
| `--max-ll-steps` | `int` | Maximum number of low-level rollout steps allowed for each high-level subgoal |
| `--pid-speed` | `float` | Desired cruise speed for the PID controller when `--low-level-mode pid_point` |
| `--pid-kp-vel` | `float` | Velocity-loop proportional gain |
| `--pid-ki-vel` | `float` | Velocity-loop integral gain |
| `--pid-kd-vel` | `float` | Velocity-loop derivative gain |
| `--pid-kp-yaw` | `float` | Yaw-loop proportional gain |
| `--pid-ki-yaw` | `float` | Yaw-loop integral gain |
| `--pid-kd-yaw` | `float` | Yaw-loop derivative gain |
| `--cylinder-diameter` | `float` | When set, switch to `PinballCFD_server_new` and the corresponding diameter-specific directory structure |

### Example

```bash
python3 train_finetune.py 10 3 --task avoid --low-level-mode rl --subgoal-radius 4 --max-ll-steps 8
```

This means:

- start from run ID `10`
- execute `3` runs, namely `ID=10,11,12`
- use the `avoid` task
- keep a frozen RL low-level policy
- place local subgoals with radius `4`
- allow at most `8` low-level steps per local subgoal

If you want to use the PID low-level controller instead, replace `--low-level-mode rl` with `--low-level-mode pid_point`, and then optionally add `--pid-speed` and PID gains.

### Important Settings Not Exposed Through CLI

| Variable | Default | Meaning |
| --- | --- | --- |
| `lc_train` | `False` | This script is intentionally a high-level-only finetuning script. Changing it to `True` changes the experiment definition |
| `ppo_path` | `./models/exp/lc_dim{lc_state_dim}.pth` | Default low-level RL checkpoint used when no explicit low-level checkpoint is passed |
| `subgoal_threshold` | `1.0` | Early-stop radius for deciding that the local subgoal has been reached |
| `args_1.action_interval` | `10` | Number of simulator steps for which each low-level action is held |
| `hl_max_training_timesteps` | `2e5` | Total high-level training budget |
| `update_timestep` | `1000` | PPO update frequency, counted in high-level steps |
| `print_freq` / `log_freq` / `save_model_freq` | `300 / 300 / 2000` | Print, log, and checkpoint frequencies, counted in high-level steps |
| `initial_action_std` / `action_std_decay_rate` / `min_action_std` | `0.5 / 0.02 / 0.1` | Exploration schedule for the high-level PPO policy |
| `_fov` / `_fov_angle` | `pi / 180` | Field-of-view settings for local perception |
| `self_center` | `False` | Whether to use self-centered observations |
| `_start` / `_target` / `random_range` | `avoid`: `([180, 64], [64, 64], 32)`; `free`: `([240, 64], [160, 64], 32)` | Start center, target center, and reset randomization range |
| `switch_mode` | `task_mode == "free"` | In the current code, only the `free` task mixes directions by default |
| `flow_seed` | `0` | Initial flow selector passed into the environment |
| `true_random` / `random_seed` | `True / 0 or 1` | Whether the environment is fully random. The explicit seed matters only when `true_random=False` |

## `train_e2e.py`

### Role

`train_e2e.py` is the flat PPO baseline. There is no high-level / low-level split, and the policy outputs control actions directly.

In the current release, this script is a fairly fixed obstacle-style baseline:

- `state_dim_mode = 10`
- `switch_mode = False`
- the start and target centers are fixed to one obstacle-navigation configuration

### Command Format

```bash
python3 train_e2e.py START_ID TRAIN_TIMES [--checkpoint-path PATH_TO_PTH]
```

### Command-Line Arguments

| Argument | Type | Meaning |
| --- | --- | --- |
| `start_id` | `int` | First run ID in the batch |
| `train_times` | `int` | Number of consecutive run IDs to execute |
| `--checkpoint-path` | `str` | Path to a single-level PPO checkpoint `.pth` file |

### Example

```bash
python3 train_e2e.py 20 1 --checkpoint-path /absolute/path/to/checkpoint.pth
```

This means:

- run only `ID=20`
- load an existing end-to-end PPO checkpoint before training continues

### Important Settings Not Exposed Through CLI

| Variable | Default | Meaning |
| --- | --- | --- |
| `state_dim_mode` | `10` | Observation dimension used by the current baseline. Changing it changes the baseline definition |
| `max_steps` / `max_ep_len` | `360 / 380` | Maximum episode length |
| `max_training_timesteps` | `1.2e6` | Total training budget |
| `update_timestep` | `1e4` | PPO update interval |
| `print_freq` / `log_freq` / `save_model_freq` | `1500 / 1500 / 20000` | Print, log, and checkpoint frequencies |
| `action_std` / `action_std_decay_freq` / `action_std_decay_rate` / `min_action_std` | `0.5 / 60000 / 0.02 / 0.1` | Exploration-noise schedule |
| `args_1.action_interval` | `10` | Number of simulator steps for which each action is held |
| `_start` / `_target` / `_random_range` | `([180, 64], [64, 64], 32)` | Start center, target center, and reset randomization range |
| `test_mode` | `True` | Test-mode flag used during environment construction |
| `switch_mode` | `False` | The current baseline does not mix directions |
| `acc_max` | `15.0` | Action magnitude limit, also passed into the environment as the control bound and clip limit |
| `flow_seed` | `0` | Initial flow selector passed into the environment |
| `true_random` / `random_seed` | `True / 0 or 1` | Whether the environment is fully random. The explicit seed matters only when `true_random=False` |

## Implementation Notes

Several experiment-defining variables remain fixed inside the scripts to match the original experiment configurations:

- `base_subgoal_radius` in `train_joint.py`
- `max_ll_steps` in `train_joint.py`
- `args_1.action_interval` in all three training scripts
- the shared training-budget and logging-frequency variables

Changing these values changes the experiment definition and should be documented when reporting new ablations.
