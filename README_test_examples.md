# test.py Mode Guide

This document explains the `mode` values in [test.py](test.py), which is the main legacy evaluation multiplexer kept for compatibility with the original experiments.

If you only want the CLI help, you can also run:

```bash
python3 test.py -h
```

## Before Running

- Run `python3 test.py ...` from the repository root.
- On this machine, `python` still points to Python 2.7, so use `python3`.
- The repository includes the cleaned `PinballCFD_server_new/` backend for navigation and obstacle-avoidance evaluations. Optional legacy `PinballCFD_server/` assets and large pretrained checkpoint collections can be resolved from this repository, parent directories, or the environment variables documented in [EXTERNAL_ASSETS.md](EXTERNAL_ASSETS.md).
- `test.py` is still a legacy umbrella entry point. For paper-style experiments, modes `2`, `6`, and `8` are the most important ones here, and the standalone scripts `run_fixed_benchmark_pairs.py`, `test_free_upstream_configs.py`, and `test_multi_cylinder_avoid.py` are often cleaner choices.
- Modes `4`, `5`, and `6` have now also been split into standalone scripts:
  [test_staged_hybrid_task.py](test_staged_hybrid_task.py),
  [test_hover_only.py](test_hover_only.py),
  and [test_trajectory_tracking.py](test_trajectory_tracking.py).

## Mode Overview

| mode | Function | Role |
| --- | --- | --- |
| `0` | `test()` | Single navigation rollout for `HRL / HEADING / JOINT` |
| `1` | `test_1()` | Legacy single free-space rollout for end-to-end RL |
| `2` | `success_rate_test()` | Main navigation success-rate benchmark for `avoid / free` and `HRL / HEADING / JOINT` |
| `3` | `success_rate_test_RL()` | Success-rate benchmark for the flat RL baseline |
| `4` | `test_m()` | Staged hybrid demo: hover -> trajectory -> planner/HRL |
| `5` | `test_hover_only()` | Hover-only test for the low-level controller |
| `6` | `test_traj_only()` | Single trajectory-tracking rollout |
| `7` | `test_RL()` | Single obstacle-navigation rollout for the flat RL baseline |
| `8` | `trajectory_success_rate_test()` | Trajectory-tracking success-rate benchmark across multiple flows and trajectories |

## Shared Command-Line Arguments

These arguments are provided by the global parser, but each mode uses only a subset of them:

| Argument | Type | Main modes | Meaning |
| --- | --- | --- | --- |
| `mode` | `int` | all | Select which test mode to run |
| `--id` | `int` | almost all | Random seed or flow-sampling identifier |
| `--control` | `HRL / HEADING / JOINT` | `0, 2, 4` | High-level control mode |
| `--task` | `avoid / free` | `0, 2, 4` | Obstacle or free-navigation task |
| `--u-inf` | `float` | `2` | Inflow speed passed into the environment in mode 2 |
| `--re` | `int` | `0, 2` | Reynolds number |
| `--low-level` | `rl / pid_direction` | `0, 2, 4, 6, 8` | Low-level controller type |
| `--pid-speed` | `float` | `0, 2, 4, 6, 8` | Target speed for PID low-level control |
| PID gain flags | `float` | `0, 2, 4, 6, 8` | Velocity-loop and yaw-loop PID gains |
| `--high-model-path` | `str` | `2` | Explicit high-level model path in mode 2 |
| `--joint-high-variant` | `high / high_same` | `2` | JOINT free-model variant in mode 2 |
| `--save-traj` | flag | `2` | Save per-step trajectories and subgoal sequences in mode 2 |
| `--direct-target` | flag | `0` | In mode 0, use the final target directly instead of intermediate subgoals |
| `--cylinder-diameter` | `float` | `0, 2` | Geometric cylinder diameter; switches testing to `PinballCFD_server_new` |
| `--flow-reference-diameter` | `float` | `0, 2` | Reference diameter used only for viscosity scaling |
| `--agent-major-axis` | `float` | `0, 2` | Agent major-axis length |

## Mode 0: Single Navigation Rollout

### Role

Mode `0` calls `test()`. It is mainly used for one visualized navigation rollout, useful for checking:

- HRL / HEADING / JOINT behavior
- free vs avoid task behavior
- RL low-level vs PID low-level behavior on a single episode

### Example

```bash
python3 test.py 0 --id 3 --control HRL --task avoid --low-level rl
```

### CLI-Tunable Parameters

- `--id`
- `--control`
- `--task`
- `--low-level`
- `--pid-speed` and all PID gains
- `--direct-target`
- `--re`
- `--cylinder-diameter`
- `--flow-reference-diameter`
- `--agent-major-axis`

### Parameters Edited in Code

| Variable | Current value / logic | Meaning |
| --- | --- | --- |
| `args_1.action_interval` | `10` | Number of simulator steps per low-level action |
| `base_subgoal_radius` | `2 if TASK_MODE == "avoid" else 8` | Local-subgoal radius |
| `max_ll_steps` | `5` for `avoid`, `base_subgoal_radius` for `free` | High-level command interval in low-level steps |
| `state_dim_mode` | currently `10` | High-level observation dimension; current code is still obstacle-oriented |
| `ppo_path` | currently an avoid-task high-level model path | High-level model selection |
| `ppo_path_1` | `get_joint_model_path(..., "low", ...)` | Low-level model path |
| `_start / _target / random_range` | one default set for `avoid` and another for `free` | Start center, target center, reset perturbation range |
| `max_steps` | currently `600` | Maximum rollout length |
| `_extra_obs` | currently `False` | Whether extra virtual obstacles are injected at reset |
| `switch_range` | `8` | Near-target fallback threshold |
| `save_dir` | `./Experiment/Single_test/` | Output directory for saved high-level states and positions |

## Mode 1: Legacy RL Free-Space Rollout

### Role

Mode `1` calls `test_1()`. It is an older end-to-end RL single-rollout path, mainly for free-space / no-obstacle debugging.

### Example

```bash
python3 test.py 1 --id 5
```

### CLI-Tunable Parameters

- `--id`

### Parameters Edited in Code

| Variable | Current value / logic | Meaning |
| --- | --- | --- |
| `args_1.action_interval` | `10` | Action hold interval |
| `state_dim_mode` | `6` | Observation dimension |
| `ppo_path` | `./models/exp/rl/dim6/9083.pth` | Model path |
| `flow_seed` | `10` | Flow identifier |
| `_start / _target / random_range` | `([240, 64], [160, 64], 32)` | Start center, target center, reset range |
| `max_steps` | `300` | Maximum episode length |
| `switch_mode` | `False` | Whether direction switching is enabled |

## Mode 2: Main Navigation Success-Rate Benchmark

### Role

Mode `2` calls `success_rate_test()`. This is the most important evaluation entry inside `test.py`. It supports:

- `avoid / free`
- `HRL / HEADING / JOINT`
- `rl / pid_direction` low-level controllers
- optional trajectory saving
- optional geometry scaling, Reynolds-number changes, and inflow-speed changes

### Example

```bash
python3 test.py 2 --id 1 --control JOINT --task free --low-level pid_direction --pid-speed 6.0 --pid-kd-yaw 0.4 --save-traj
```

### CLI-Tunable Parameters

- `--id`
- `--control`
- `--task`
- `--u-inf`
- `--low-level`
- `--pid-speed` and all PID gains
- `--high-model-path`
- `--joint-high-variant`
- `--save-traj`
- `--re`
- `--cylinder-diameter`
- `--flow-reference-diameter`
- `--agent-major-axis`

### Parameters Edited in Code

| Variable | Current value / logic | Meaning |
| --- | --- | --- |
| `args_1.action_interval` | `10` | Number of simulator steps per low-level action |
| `base_subgoal_radius` | currently `8`, but switches to `4` for free-task PID-navigation evaluation | Local-subgoal radius |
| `max_ll_steps` | currently `round(3.5 * base_subgoal_radius)`; reset to `5` in `avoid`; reset to `10` for free-task PID-navigation evaluation | High-level command interval |
| `pid_navigation_subgoal_radius / pid_navigation_max_ll_steps` | `4 / 10` | Special configuration for free-task PID-navigation evaluation |
| `model_id / lc_id` | currently `1 / 2` | Default high-level / low-level model IDs |
| `_fov / _fov_angle` | `pi / 180` | Field-of-view settings that also affect avoid-task high-level model paths |
| `use_new_obs8` | currently `False` | Switch for the obstacle-task obs8 layout |
| `_center_mode` | currently `False` | Self-centered observation mode |
| `_extra_obs` | currently `False` | Whether extra virtual obstacles are injected at reset |
| `test_time` | `20` when saving trajectories, otherwise `2000` | Number of evaluation episodes |
| `subgoal_threshold` | `1` | Subgoal-reached threshold |
| `flow_seed` | `1` when saving trajectories, otherwise `0` | Environment flow selector |
| `switch_range` | `4` when saving trajectories, otherwise `8` | Fallback switching threshold |
| `max_steps` | currently `1500` for `avoid`, `300` for `free`, and `400` for saved free-task trajectories | Maximum episode length |
| `_start / _target / random_range` | separate defaults for `avoid` and `free`; downstream and cross-stream alternatives remain in comments | Start center, target center, reset range |
| `ppo_path_hl / ppo_path_lc` | derived from task, control mode, and geometry settings | High-level and low-level model paths |

## Mode 3: RL Baseline Success Rate

### Role

Mode `3` calls `success_rate_test_RL()`, which evaluates the end-to-end RL baseline over many episodes.

### Example

```bash
python3 test.py 3 --id 2
```

### CLI-Tunable Parameters

- `--id`

### Parameters Edited in Code

| Variable | Current value / logic | Meaning |
| --- | --- | --- |
| `_save_traj` | currently `True` | Whether trajectories are saved |
| `_save_state` | currently `False` | Whether per-step state/action data is saved to HDF5 |
| `_extra_obs` | currently `False` | Whether extra obstacles are injected |
| `flow_seed / switch_range` | change with the `_save_traj` branch | Flow selector and switching range |
| `_start / _target / random_range` | currently downstream: `([160, 64], [240, 64], 32)` | Start/target centers and reset range |
| `state_dim_mode` | currently `6` | Observation dimension of the RL baseline |
| `_id / ppo_path` | currently `_id=9213` with `./models/exp/rl/dim6_switch/...` | RL model path |
| `test_time` | `20` or `2000` | Number of evaluation episodes |

## Mode 4: Staged Hybrid Task

### Role

Mode `4` calls `test_m()`. This is not a standard navigation benchmark. It is a three-phase demonstration:

1. hover
2. trajectory tracking
3. planner / HRL navigation

The recommended direct entry point is now:

```bash
python3 test_staged_hybrid_task.py --id 1 --control HRL --task avoid --low-level rl
```

### Example

```bash
python3 test.py 4 --id 1 --control HRL --task avoid --low-level pid_direction --pid-speed 6.0
```

### CLI-Tunable Parameters

- `--id`
- `--control`
- `--task`
- `--low-level`
- `--pid-speed` and all PID gains

### Parameters Edited in Code

| Variable | Current value / logic | Meaning |
| --- | --- | --- |
| `args_1.action_interval` | `10` | Low-level action hold interval |
| `_hover_position / _phase2_start / _phase2_target` | three fixed points | Spatial layout of the three-stage task |
| `generate_double_arc_traj_fixed_radius(...)` | currently used to generate the transition trajectory | Trajectory generator for phase 2 |
| `hover_steps` | `50` | Duration of the hover phase |
| `traj_reach_th` | `1.0` | Waypoint-reached threshold in phase 2 |
| `state_dim_mode` | currently `10` | High-level observation dimension |
| `ppo_path / ppo_path_1` | currently obstacle high-level + `lc_dim6` low-level | Model choices |
| `_start / _target / max_steps` | depend on `TASK_MODE` | Scene boundary and total time budget |

## Mode 5: Hover-Only Low-Level Test

### Role

Mode `5` calls `test_hover_only()`, which isolates the low-level controller on a fixed hover target.

The recommended direct entry point is now:

```bash
python3 test_hover_only.py --id 7
```

### Example

```bash
python3 test.py 5 --id 7
```

### CLI-Tunable Parameters

- `--id`

### Parameters Edited in Code

| Variable | Current value / logic | Meaning |
| --- | --- | --- |
| `_hover_position` | `[180, 32]` | Hover target point |
| `base_subgoal_radius / lc_id` | `8 / 1` | Used to resolve the low-level model path |
| `ppo_path` | `get_joint_model_path(..., "low", ...)` | Low-level model path |
| `max_steps` | `250` | Maximum hover duration |
| `state_dim_mode` | `6` | Low-level state dimension |
| `_start / _target` | `([220, 64], [64, 64])` | Environment initialization centers |

## Mode 6: Single Trajectory Tracking

### Role

Mode `6` calls `test_traj_only()`, which shows how one reference trajectory is tracked by either an RL low-level controller or a PID low-level controller.

The recommended direct entry point is now:

```bash
python3 test_trajectory_tracking.py --id 4 --low-level pid_direction --pid-speed 6.0 --pid-kp-yaw 1.0
```

### Example

```bash
python3 test.py 6 --id 4 --low-level pid_direction --pid-speed 6.0 --pid-kp-yaw 1.0
```

### CLI-Tunable Parameters

- `--id`
- `--low-level`
- `--pid-speed` and all PID gains

### Parameters Edited in Code

| Variable | Current value / logic | Meaning |
| --- | --- | --- |
| `args_1.action_interval` | `10` | Low-level action hold interval |
| `max_steps` | `1500` | Maximum tracking length |
| `fixed_start_points` | currently `(180, 64)` | Start point of the reference trajectory |
| `traj_points` | currently a figure-8; circle / ellipse / two-half-circle alternatives remain in code | Reference trajectory shape |
| `ppo_agent_lc.load_full(...)` | currently `./models/exp/lc_dim6.pth` | RL low-level model path |
| `traj_reach_th` | `1.0` | Waypoint-reached threshold |
| `video_dir` | `./0201_EXP_Trajectory/video_frames` | Output directory |

## Mode 7: RL Baseline Obstacle Rollout

### Role

Mode `7` calls `test_RL()`, which runs one obstacle-navigation rollout for the end-to-end RL baseline.

### Example

```bash
python3 test.py 7 --id 3
```

### CLI-Tunable Parameters

- `--id`

### Parameters Edited in Code

| Variable | Current value / logic | Meaning |
| --- | --- | --- |
| `args_1.action_interval` | `10` | Action hold interval |
| `_id` | currently `3` | Model index |
| `ppo_path` | `./models/exp/rl/dim10/3.pth` | Baseline model path |
| `_start / _target / random_range` | `([220, 64], [64, 64], 56)` | Obstacle-task start/target centers and reset range |
| `max_steps` | `600` | Maximum rollout length |
| `_extra_obs` | currently `True` | Whether extra virtual obstacles are injected |
| `_start_position_init / _target_position_init` | later replaced by a fixed pair of coordinates | Explicit rollout start/target positions |

## Mode 8: Trajectory Success-Rate Benchmark

### Role

Mode `8` calls `trajectory_success_rate_test()`. It evaluates tracking success over multiple predefined trajectories and multiple flow IDs.

### Example

```bash
python3 test.py 8 --id 1 --low-level rl
```

### CLI-Tunable Parameters

- `--id`
- `--low-level`
- `--pid-speed` and all PID gains

### Parameters Edited in Code

| Variable | Current value / logic | Meaning |
| --- | --- | --- |
| `args_1.action_interval` | `10` | Low-level action hold interval |
| `flow_ids` | `1..25` | Flow IDs included in the benchmark |
| `tracking_trajectories` | `build_default_tracking_trajectories()` | Set of trajectories included in the benchmark |
| `reference_traj` | defaults to the first trajectory in the set | Initial trajectory attached to the environment |
| `state_dim_mode` | `6` | Low-level state dimension for tracking |
| `ppo_agent_lc.load_full(...)` | currently `./models/exp/lc_dim6.pth` | RL low-level model path |
| `max_steps` | `1500` | Maximum execution length for one trajectory |
| `traj_reach_th` | `1.0` | Waypoint-reached threshold |
| `save_dir` | `./EXP_3_2/trajectory_success_rate` | Output directory |

## Practical Next Step

If you want the evaluation side to look more like a paper-ready repository, the next cleanup step should probably be:

- expose repeated settings such as `action_interval`, `max_ll_steps`, and `subgoal_radius` through CLI in modes `0`, `2`, `6`, and `8`
- split specialized modes such as `4`, `5`, and `6` out of `test.py` into standalone files
- add a named wrapper layer so that `python3 test.py 2` eventually becomes a more explicit script name or subcommand
