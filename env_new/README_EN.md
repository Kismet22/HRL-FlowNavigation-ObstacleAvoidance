# `env_new` Guide

This directory contains the core environment code for the paper-oriented repository. All environments share the same CFD interaction pipeline, but they target different training paradigms, evaluation tasks, and visualization needs, so they are split into more clearly scoped modules.

One small convention is worth mentioning first: many parameter names start with `_`, such as `_state_dim`, `_u_inf`, and `_is_test`. In this codebase, those names come from the original experiment style. They should still be treated as externally configurable arguments rather than strictly private variables.

## 1. File Responsibilities

| File | Main class alias | Typical callers | Main purpose |
| --- | --- | --- | --- |
| `env_hierarchical_navigation.py` | `HierarchicalNavigationEnv` | `train_joint.py`, `train_finetune.py`, `test.py` | Main HRL environment, where the high-level policy outputs subgoals and the low-level controller executes them |
| `env_e2e_navigation.py` | `EndToEndNavigationEnv` | `train_e2e.py`, `test.py` | Flat end-to-end PPO baseline environment, where actions directly map to control inputs |
| `env_benchmark_navigation.py` | `BenchmarkNavigationEnv` | `benchmark_replay_utils.py`, `test_free_upstream_configs.py`, `test.py` | General benchmark environment for free-space evaluation and geometry-scaled testing |
| `env_multi_cylinder_navigation.py` | `MultiCylinderNavigationEnv` | `test_multi_cylinder_avoid.py` | Multi-cylinder benchmark environment, implemented as an extension of `BenchmarkNavigationEnv` |
| `env_legacy_experiment_navigation.py` | `LegacyExperimentNavigationEnv` | `test.py` | Legacy multi-purpose environment supporting navigation, hovering, tracking, and force visualization |
| `server_process_utils.py` | - | All environments that launch a server | Safely starts and tears down CFD/Processing subprocesses |

If you only care about the main paper pipeline, the three environments below are the most important:

- HRL training and evaluation: `HierarchicalNavigationEnv`
- E2E baseline: `EndToEndNavigationEnv`
- Benchmark reproducibility experiments: `BenchmarkNavigationEnv`

## 2. Environment Execution Pipeline

Although these files serve different purposes, most of them follow a similar execution pattern.

### 2.1 Construction Stage `__init__`

This stage usually handles:

- Geometry and physical scales: window size, obstacle size, agent size
- Observation and action spaces: including high-level action space, low-level action space, and clipping ranges
- Task configuration: how start/target positions are sampled, whether the flow is random, whether obstacle avoidance is enabled, whether direction switching is enabled, and so on
- Starting or connecting to the CFD server through XML-RPC
- Initializing rendering and runtime buffers such as output directories, flow caches, trajectories, pressure logs, and force logs

### 2.2 Reset Stage `reset(...)`

`reset` prepares a new episode by resampling or reloading the environment state. Typical operations include:

- Choosing the flow case id `flow_init`
- Setting the start and target positions
- Optionally overriding geometry parameters such as cylinder diameter, reference diameter, and agent major axis
- Building a reset payload and sending it to the server
- Receiving the initial observation `state` and extra metadata `info`

The main differences between environments at reset time are:

- Whether geometry-scaling parameters can be overridden
- Whether explicit layout directories are supported
- Whether virtual obstacles or custom obstacles can be injected
- Whether special task initialization for hovering or tracking is supported

### 2.3 Interaction Stage `step(action)`

`step` is the main per-timestep loop. It usually does the following:

- Clips the action to a valid range
- Advances the CFD/dynamics simulation through the server
- Reads updated agent pose, velocity, and flow-related observations
- Updates reward, termination conditions, and status labels such as collision, out-of-bounds, and success
- Returns Gym-style outputs:
  `state, reward, terminated, truncated, info`

For HRL environments, keep in mind:

- The high-level action is typically not a direct control input; it is a subgoal direction or subgoal position
- The low-level action space `lc_action_space` still exists for either RL low-level control or PID low-level control

### 2.4 Rendering and Export

Most environments also provide export utilities used for paper figures or debugging:

- `_render_frame(...)`
- `plot_env(...)`
- `save_start_target_map(...)`
- `save_flow_field_map(...)`
- `save_hover_task_setup(...)`

These functions are mainly used for:

- Trajectory plots
- Start/target diagrams
- Flow vector field visualizations
- Hovering and tracking task visualizations
- Auxiliary plots for force and pressure analysis

### 2.5 Shutdown Stage `close()`

`close()` is responsible for:

- Closing the XML-RPC connection
- Cleaning up subprocesses
- Releasing rendering resources

`server_process_utils.py` exists to avoid orphaned server, xvfb, or java subprocesses after the Python parent exits.

## 3. Meaning of Common Hyperparameters

Below is a grouped explanation of the most common and most important environment parameters.

### 3.1 Task and Initialization Parameters

- `target_center`: Center used when randomly sampling the target position.
- `target_position`: Fixed target position. If provided, the target is no longer random.
- `start_center`: Center used when randomly sampling the start position.
- `start_position`: Fixed start position. If provided, the start is no longer random.
- `max_step`: Maximum number of environment steps allowed in one episode.
- `_random_range`: Sampling radius or range around the start/target centers.
- `_switch_range`: Spatial threshold used in some modes for direction switching, target switching, or obstacle-triggered logic.
- `_init_flow_num`: Fixed flow case id. When set to 0 or left empty, the environment typically samples a random flow.

### 3.2 Observation Parameters

- `_state_dim`: Observation dimension. Different experiments may use 6D, 8D, 10D, 18D, and so on.
- `_include_flow`: Whether flow information is directly included in the observation.
- `_pos_normalize`: Whether position-related features are normalized.
- `_use_new_obs8`: Whether the newer 8D observation design is enabled. Only supported by some environments.
- `_near_mode`: Whether near-field obstacle observation and reward logic is used.
- `_fov`: Field of view angle, typically used for local obstacle sensing or direction-aware observations.
- `_self_center`: Whether the observation is expressed in an agent-centered coordinate frame.

### 3.3 Action and Control Range Parameters

- `u_range`, `v_range`, `w_range`: Physical action-space bounds, usually corresponding to x/y acceleration and angular acceleration.
- `u_clip`, `v_clip`, `w_clip`: Action clipping bounds during execution. These can match the sampling range or be more conservative.
- `_forward_only`: Whether the high-level action is constrained to a forward-only form.
- `_theta_mode`: Key switch controlling whether the high-level action is interpreted as an angle or as a vector/coordinate-style output.
- `_obstacle_avoid`: Whether obstacle-avoidance task logic is enabled.

### 3.4 Randomness, Test Mode, and Data Selection

- `_is_test`: Whether the environment runs in test mode. This often affects sampling, rendering, logging, and termination behavior.
- `_is_random`: Whether start/target/flow selection is truly random.
- `_set_random`: Fixed random seed for reproducible evaluation.
- `_is_switch`: Whether flow direction or task direction switching is enabled.
- `_switch_probability`: When switching is enabled, the probability of switching to the alternative direction or layout. Mainly used in the HRL environment.
- `_fixed_test`: Whether a fixed test procedure is used. Mainly seen in the E2E environment.

### 3.5 Flow and Geometry Parameters

- `_u_inf`: Inflow speed.
- `_Re`: Reynolds number. This controls the flow regime and mainly appears in benchmark, legacy, and hierarchical reset functions.
- `_cylinder_diameter`: Actual geometric cylinder diameter.
- `_flow_reference_diameter`: Reference diameter used for viscosity scaling or reference-flow matching. It does not necessarily equal the geometric cylinder diameter.
- `_agent_major_axis`: Agent major-axis length, used to change the ellipse size of the swimmer/agent.
- `_use_cylinder_specific_init_dirs`: Whether to choose geometry-specific `init_*` flow directories.

The intuition for these three geometry-related parameters is:

- `_cylinder_diameter` defines how large the obstacle really is
- `_flow_reference_diameter` defines the reference scale used to interpret the flow
- `_agent_major_axis` defines how large the agent really is

### 3.6 Visualization and Experiment Export Parameters

- `_plot_flow`: Whether to draw the flow field background.
- `_proccess_flow`: Whether to preprocess flow data.
- `video_dir`: Output directory for frames and static figures.
- `_test_info`: Whether to output more detailed test information.
- `plot_mode`: Plotting mode, such as full global view or simplified view.
- `_plot_task`: Task label used by the legacy environment, typically `navigation`, `hovering`, or `tracking`.
- `custom_trajectory`: Reference trajectory used in tracking tasks.
- `hover_points`: Reference hover point(s) used in hovering tasks.
- `plot_p`: Whether to additionally plot pressure curves. Mainly used by the E2E environment.

### 3.7 Server and Runtime Parameters

- `config.action_interval`: Number of simulator substeps executed for each environment action. This is a key synchronization parameter between the environment and the server.
- `local_port`, `network_port`: XML-RPC communication ports.
- `_server_sketch_dir`: Which Processing server directory to use.
- `info`: Optional extra startup information passed to the server.

## 4. Environment-Specific Characteristics

### 4.1 `HierarchicalNavigationEnv`

Main characteristics:

- Designed primarily for HRL
- Contains both a high-level action space and a low-level action space `lc_action_space`
- Supports directional switching through `_switch_probability`
- Supports geometry scaling and different server directories
- `reset(...)` can override `_Re`, `_u_inf`, `_cylinder_diameter`, `_flow_reference_diameter`, and `_agent_major_axis` at the episode level

Best suited for:

- `train_joint.py`
- `train_finetune.py`
- HRL evaluation with explicit subgoal logic

### 4.2 `EndToEndNavigationEnv`

Main characteristics:

- Single-layer control, with the action directly interpreted as a 3D control signal
- Simpler logic and parameterization, which makes it a good flat PPO baseline
- Supports `_add_virtual_cylinders` and `_custom_cylinders` for obstacle-layout testing
- Supports `plot_p` pressure-related visualization

Best suited for:

- `train_e2e.py`
- End-to-end baseline comparisons against HRL

### 4.3 `BenchmarkNavigationEnv`

Main characteristics:

- The most modular structure; initialization is split into several `_init_*` helper stages
- Supports free-space experiments, geometry scaling, and benchmark replay
- Supports virtual obstacle injection through `_add_virtual_cylinders`
- Supports geometry-specific `saved/init_*` directory selection

Best suited for:

- Fixed-pair benchmark evaluation
- Free-upstream configuration testing
- Cross-geometry and cross-regime evaluation

### 4.4 `MultiCylinderNavigationEnv`

Main characteristics:

- Inherits from `BenchmarkNavigationEnv`
- Allows direct selection of a layout directory through `_flow_layout_dir`
- Automatically scans valid `init_*.txt/.bdim` files under that directory
- Supports `_strict_flow_ids` to guarantee that only existing flow ids are used
- Can parse any number of real cylinders instead of assuming exactly three

Best suited for:

- Multi-obstacle benchmark evaluation
- Reproducible experiments tied to explicit layout folders

### 4.5 `LegacyExperimentNavigationEnv`

Main characteristics:

- The broadest and most feature-heavy environment
- Supports `navigation`, `hovering`, and `tracking`
- Includes heavier experiment plotting, force history, reference trajectory, and hover-point logic
- Useful for reproducing older experiments, but not recommended as the main environment for new training code

Best suited for:

- Legacy experiment reproduction
- Hovering and tracking figure generation
- Quick debugging of force, trajectory, and map exports

## 5. Recommended Environment Selection

- If you are training HRL: use `HierarchicalNavigationEnv`
- If you are training a flat PPO baseline: use `EndToEndNavigationEnv`
- If you are running fixed benchmark, free-space evaluation, or geometry-scaled tests: use `BenchmarkNavigationEnv`
- If you are evaluating multi-cylinder layouts: use `MultiCylinderNavigationEnv`
- If you only need to reproduce old hovering or tracking figures: use `LegacyExperimentNavigationEnv`

## 6. Practical Notes

- Most environments depend on `config.action_interval`, and this directly affects the control frequency as well as the low-level controller sampling time.
- `video_dir` is not only for videos; many static figures are also saved there.
- If your goal is a clean, reproducible paper pipeline, try to minimize dependence on `LegacyExperimentNavigationEnv`.
- If the repository is further cleaned up later, a good next step is to extract the shared XML-RPC interaction layer, shared plotting utilities, and shared geometry-scaling logic into reusable helper modules.
