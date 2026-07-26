# HRL-FlowNavigation-ObstacleAvoidance

Official implementation for:

**Navigation and obstacle avoidance in complex vortical flows via hierarchical reinforcement learning**  
DOI: to be added after publication.

This repository provides the Python-side training, evaluation, and demonstration code for hierarchical reinforcement learning (HRL) navigation in unsteady vortical flow environments. The method separates long-horizon strategic planning from short-horizon dynamical control: a high-level policy proposes local subgoals, while a low-level controller generates dynamically feasible actions in the fluid environment.

## Overview

Autonomous navigation in fluid environments is challenged by unsteady disturbances, fluid-structure coupling, and limited sensory observability. These factors couple rapid stabilization with long-horizon decision making, making conventional controllers and end-to-end reinforcement learning policies difficult to generalize across complex flow scenarios.

This codebase includes:

- HRL training code for joint and finetuned policies
- End-to-end PPO baseline training code
- Evaluation scripts for navigation, hovering, trajectory tracking, multi-cylinder avoidance, and diameter-transfer cases
- Cleaned environment implementations under `env_new/`
- A cleaned Processing/Lilypad CFD backend under `PinballCFD_server_new/`
- A lightweight reviewer demo under `review_demo/`
- Demonstration videos under `video/`

Large pretrained checkpoint collections can be stored outside this repository and resolved through environment variables. See [EXTERNAL_ASSETS.md](EXTERNAL_ASSETS.md).

## Key Features

### Low-Level Fluid-Aware Controller

The low-level controller learns short-horizon fluid-structure interaction dynamics and generates feasible control forces. It supports:

- stable hovering under vortex disturbances
- trajectory tracking in time-varying flows
- rejection of instantaneous flow perturbations

### High-Level Strategic Planner

The high-level policy generates directional local subgoals from partial sensory observations. It supports:

- long-distance autonomous navigation
- obstacle avoidance under limited perception
- more interpretable decision structure than flat end-to-end control

## Demonstration Videos

### Hovering Under Unsteady Flow

Demonstrates disturbance rejection and stable hovering in vortical flow fields.

![Hovering demo](./video/hovering.gif)

### Trajectory Tracking In Time-Varying Flow

Shows path-following behavior while compensating for dynamic flow perturbations.

![Trajectory tracking demo](./video/path_tracking.gif)

### Autonomous Navigation With Obstacle Avoidance

Demonstrates long-range navigation with simultaneous obstacle avoidance in a complex flow environment.

![Navigation and obstacle avoidance demo](./video/navigation_obstacle.gif)

## Repository Layout

```text
.
├── train_joint.py
├── train_finetune.py
├── train_e2e.py
├── test.py
├── test_hover_only.py
├── test_staged_hybrid_task.py
├── test_trajectory_tracking.py
├── test_free_upstream_configs.py
├── test_multi_cylinder_avoid.py
├── run_fixed_benchmark_pairs.py
├── env_new/
├── PinballCFD_server_new/
├── review_demo/
├── video/
├── README_train_examples.md
├── README_test_examples.md
├── EXTERNAL_ASSETS.md
├── requirements.txt
└── environment.yml
```

## Setup

### 1. Create the Python environment

Recommended:

```bash
conda env create -f environment.yml
conda activate hrl-flow-navigation
```

Alternative minimal pip setup:

```bash
pip install -r requirements.txt
```

### 2. Install Processing 4

The CFD simulator is based on Lilypad/Processing. Install Processing 4.3 from:

```text
https://processing.org/download
```

Set the `processing-java` executable path if it is not already on `PATH`:

```bash
export NAV_PROCESSING_JAVA=/absolute/path/to/processing-4.3/processing-java
```

### 3. Install XVFB For Headless Runs

On Linux servers:

```bash
sudo apt install xvfb
```

### 4. Provide External Assets

This repository includes the cleaned `PinballCFD_server_new/` backend used by the navigation and obstacle-avoidance experiments. Full training and evaluation runs may still require pretrained checkpoints or optional legacy CFD assets. The code can find these assets either inside this repository, in a parent directory, or through environment variables:

```bash
export NAV_SERVER_ROOT=/path/to/folder/containing/PinballCFD_server_dirs
export NAV_MODELS_DIR=/path/to/models
```

Details are documented in [EXTERNAL_ASSETS.md](EXTERNAL_ASSETS.md).

## Quick Reviewer Demo

For a compact runnable demonstration, use:

```bash
cd review_demo
python3 run_review_demo.py
```

Run one demo:

```bash
python3 run_review_demo.py navigation_avoid
python3 run_review_demo.py navigation_avoid_virtual
python3 run_review_demo.py navigation_avoid_cylinder4
python3 run_review_demo.py navigation_free
python3 run_review_demo.py navigation_free_d8
python3 run_review_demo.py navigation_free_d32
python3 run_review_demo.py hover
python3 run_review_demo.py tracking
```

The reviewer demo bundles a minimal CFD server, fixed flow assets, and the checkpoints required for these representative visual rollouts.

## Main Training Entry Points

```bash
python3 train_joint.py START_ID TRAIN_TIMES
python3 train_finetune.py START_ID TRAIN_TIMES --task avoid --low-level-mode rl
python3 train_e2e.py START_ID TRAIN_TIMES
```

Detailed training examples are provided in:

- [README_train_examples.md](README_train_examples.md)

## Main Evaluation Entry Points

```bash
python3 test.py -h
python3 test_hover_only.py --id 1
python3 test_trajectory_tracking.py --id 1
python3 test_multi_cylinder_avoid.py --flow-id 4 --layout-dirs cylinder_4
python3 test_free_upstream_configs.py --id 1
```

Detailed evaluation examples are provided in:

- [README_test_examples.md](README_test_examples.md)

## Environment Documentation

Environment classes and task-specific settings are documented in:

- [env_new/README.md](env_new/README.md)

## Outputs

Generated training and evaluation artifacts are written to ignored output folders such as:

- `PPO_logs/`
- `PPO_preTrained/`
- `Experiment/`
- `SuccessTest/`
- `model_output/`
- `outputs/`

## Notes For Rebuttal Review

- `review_demo/` is the recommended lightweight entry point for fast visual inspection.
- The root repository contains the fuller training and evaluation code.
- `PinballCFD_server_new/` is bundled as a cleaned release backend; optional legacy CFD assets and large pretrained model collections can still be supplied externally.
- DOI, license, and citation metadata should be finalized before public archival release.
