# External Assets and Path Resolution

This repository contains the Python-side experiment code and a lightweight reviewer demo. Full-scale CFD server sketches and pretrained checkpoint collections can live outside this folder unless you explicitly copy them in.

## What the code looks for

The code can now auto-discover:

- `models/`
- `PinballCFD_server/`
- `PinballCFD_server_new/`
- `processing-java`

The lightweight `review_demo/` directory already bundles its own minimal server assets and checkpoints for the reviewer demos. The external asset lookup described here is mainly for the full training and evaluation scripts in the repository root.

The search order is:

1. explicit environment variables
2. the current repository
3. parent directories of the repository
4. for `processing-java`, also the system `PATH`

This means the current nested layout already works well:

```text
Navigation_understand-master/
├── PinballCFD_server/
├── PinballCFD_server_new/
├── models/
└── HRL-FlowNavigation-ObstacleAvoidance/
```

## Environment Variables

| Variable | Meaning |
| --- | --- |
| `NAV_PROCESSING_JAVA` | Full path to the `processing-java` executable |
| `NAV_MODELS_DIR` | Root directory containing the `models/` checkpoints |
| `NAV_SERVER_ROOT` | Parent directory that contains `PinballCFD_server/` and `PinballCFD_server_new/` |
| `NAV_PINBALL_SERVER_DIR` | Override path for `PinballCFD_server/` only |
| `NAV_PINBALL_SERVER_NEW_DIR` | Override path for `PinballCFD_server_new/` only |

## Example

```bash
export NAV_PROCESSING_JAVA=/path/to/processing-4.3/processing-java
export NAV_SERVER_ROOT=/path/to/Navigation_understand-master
export NAV_MODELS_DIR=/path/to/Navigation_understand-master/models
```

Then run commands from this repository root, for example:

```bash
python3 train_joint.py 1 1
python3 test_hover_only.py --id 1
```

## Notes

- The environment code does not modify the Processing server sketches.
- If you later decide to copy `models/` or `PinballCFD_server*/` into this repo directly, the same lookup logic will still work.
- Large binary assets are intentionally not tracked by the local `.gitignore` defaults.
