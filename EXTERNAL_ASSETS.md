# External Assets and Path Resolution

This repository contains the Python-side experiment code, a cleaned `PinballCFD_server_new/` backend, and a lightweight reviewer demo. Large pretrained checkpoint collections and optional legacy CFD assets can live outside this folder.

## What the code looks for

The code can now auto-discover:

- `models/`
- `PinballCFD_server/`
- `PinballCFD_server_new/`
- `processing-java`

The repository root now includes `PinballCFD_server_new/`, so navigation and obstacle-avoidance runs can use the bundled cleaned backend by default. The lightweight `review_demo/` directory also bundles its own minimal server assets and checkpoints for the reviewer demos. External asset lookup is mainly needed for pretrained checkpoint collections, optional legacy `PinballCFD_server/` runs, or user-supplied CFD assets.

The search order is:

1. explicit environment variables
2. the current repository
3. parent directories of the repository
4. for `processing-java`, also the system `PATH`

This means the current nested layout already works well:

```text
Navigation_understand-master/
├── models/
└── HRL-FlowNavigation-ObstacleAvoidance/
    └── PinballCFD_server_new/
```

## Environment Variables

| Variable | Meaning |
| --- | --- |
| `NAV_PROCESSING_JAVA` | Full path to the `processing-java` executable |
| `NAV_MODELS_DIR` | Root directory containing the `models/` checkpoints |
| `NAV_SERVER_ROOT` | Parent directory that contains optional external CFD server folders |
| `NAV_PINBALL_SERVER_DIR` | Override path for `PinballCFD_server/` only |
| `NAV_PINBALL_SERVER_NEW_DIR` | Override path for `PinballCFD_server_new/` only |

## Example

```bash
export NAV_PROCESSING_JAVA=/path/to/processing-4.3/processing-java
export NAV_MODELS_DIR=/path/to/Navigation_understand-master/models
```

Then run commands from this repository root, for example:

```bash
python3 train_joint.py 1 1
python3 test_hover_only.py --id 1
```

## Notes

- The bundled `PinballCFD_server_new/` is a cleaned release copy with English-only code comments.
- The unused `save_1/` directory is omitted from the bundled server.
- `saved/cylinder_5/` keeps only the layout derived from the original `init_2` files, renamed to `init_1`.
- The environment code does not modify the Processing server sketches.
- If you later decide to copy `models/` or optional legacy CFD assets into this repo directly, the same lookup logic will still work.
- Large binary assets are intentionally not tracked by the local `.gitignore` defaults.
