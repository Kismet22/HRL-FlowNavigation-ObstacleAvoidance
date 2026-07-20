"""Environment index for the paper-oriented navigation codebase.

Available environments:
- ``HierarchicalNavigationEnv``: main HRL training/evaluation environment.
- ``EndToEndNavigationEnv``: flat end-to-end PPO baseline environment.
- ``BenchmarkNavigationEnv``: free-space and geometry-scaled benchmark environment.
- ``MultiCylinderNavigationEnv``: explicit multi-cylinder benchmark extension.
- ``LegacyExperimentNavigationEnv``: older multi-purpose environment for hover/tracking/plot tasks.
"""

from .env_benchmark_navigation import BenchmarkNavigationEnv
from .env_e2e_navigation import EndToEndNavigationEnv
from .env_hierarchical_navigation import HierarchicalNavigationEnv
from .env_legacy_experiment_navigation import LegacyExperimentNavigationEnv
from .env_multi_cylinder_navigation import MultiCylinderNavigationEnv

__all__ = [
    "BenchmarkNavigationEnv",
    "EndToEndNavigationEnv",
    "HierarchicalNavigationEnv",
    "LegacyExperimentNavigationEnv",
    "MultiCylinderNavigationEnv",
]
