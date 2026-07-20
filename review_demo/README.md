# Review Demo Code

This repository is a lightweight, self-contained demo package for visualizing the core experiments in the paper. It is intended for the paper review stage: compact enough to inspect easily, but complete enough to run representative rollouts with the bundled policies and CFD assets.

The package focuses on demonstration, not training. It includes pretrained checkpoints, fixed flow/layout files, and a unified minimal `PinballCFD_server_new/` runtime folder. Training scripts, large experiment logs, and the full model zoo are intentionally excluded.

## Demo Scope

All demos use fixed start/target settings and bundled flow assets for reproducible visual rollouts. Most demos use `flow_id=1`; the four-cylinder demo uses `flow_id=4`.

| Demo name | Experiment shown | Policy used |
| --- | --- | --- |
| `navigation_avoid` | Navigation with obstacle avoidance | HRL avoidance policy |
| `navigation_avoid_virtual` | Navigation with additional virtual obstacles | HRL avoidance policy |
| `navigation_avoid_cylinder4` | Navigation with a real four-cylinder layout using `flow_id=4` | HRL avoidance policy |
| `navigation_free` | Free-space navigation | HRL free-navigation policy |
| `navigation_free_d8` | Zero-shot free-navigation transfer with cylinder diameter `D=8`; agent major axis remains `8` | Same HRL free-navigation policy |
| `navigation_free_d32` | Zero-shot free-navigation transfer with cylinder diameter `D=32`; agent major axis remains `8` | Same HRL free-navigation policy |
| `hover` | Local hovering control | Low-level policy |
| `tracking` | Trajectory tracking | Low-level policy |

The diameter-variation cases are zero-shot tests: no diameter-specific policy is added to this demo package, and the agent geometry is kept fixed with major-axis length `8`.

## Repository Contents

- `run_review_demo.py`: single entry point for all demos
- `demo_navigation.py`: standard navigation, free navigation, and virtual-obstacle navigation
- `demo_multicylinder.py`: four-cylinder real-obstacle navigation
- `demo_diameter_variation.py`: `D=8` and `D=32` zero-shot transfer demos
- `demo_hover.py`: hovering demo
- `demo_tracking.py`: trajectory-tracking demo
- `env_new/`: minimal environment implementations required by the demos
- `models/`: bundled pretrained checkpoints used by the demos
- `PinballCFD_server_new/`: unified minimal CFD server and saved flow/layout assets

The full research code originally used both `PinballCFD_server/` and `PinballCFD_server_new/`. This demo consolidates all required layouts into `PinballCFD_server_new/` so reviewers only need one server folder. The bundled layout folders are `saved/init_16/`, `saved/cylinder_4/`, `saved/init_8_250/`, and `saved/init_32_1000/`.

## Setup

Install Python dependencies:

```bash
pip install -r requirements.txt
```

Install external runtime dependencies:

- Linux with `xvfb-run`
- Processing 4 with `processing-java`

If `processing-java` is not available on `PATH`, set:

```bash
export NAV_PROCESSING_JAVA=/path/to/processing-4.3/processing-java
```

## Run The Demo Suite

From this folder, run:

```bash
python3 run_review_demo.py
```

This runs the default reviewer suite:

```text
navigation_avoid
navigation_avoid_virtual
navigation_avoid_cylinder4
navigation_free
navigation_free_d8
navigation_free_d32
hover
tracking
```

The same suite can also be launched with:

```bash
bash run_demo.sh
```

## Run One Demo

Use one consistent command form:

```bash
python3 run_review_demo.py <demo_name>
```

Examples:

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

## Outputs

Generated visual outputs are written under:

```text
./outputs/
```

The demos also display rollout visualizations during execution. Navigation and hovering demos use the two-panel visualization where applicable: a global map on the left and a local agent-centered view on the right. The tracking demo uses a single global trajectory view.

## Reproducibility Notes

- The demo package bundles `flow_id=1` for standard and diameter-transfer layouts, and `flow_id=4` for the four-cylinder layout.
- Start and target positions are fixed in the demo scripts.
- The bundled checkpoints are the minimum required for these examples.
- This package is a visual demonstration subset, not a complete reproduction package for all paper tables and training curves.
