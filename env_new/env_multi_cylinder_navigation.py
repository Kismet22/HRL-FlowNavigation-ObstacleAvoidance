"""Benchmark navigation environment for explicit multi-cylinder layouts."""

import os
import random
import re

import numpy as np

from . import env_benchmark_navigation
from .server_process_utils import get_server_saved_layout_path


class foil_env(env_benchmark_navigation.foil_env):
    """
    Extended avoidance environment for explicit multi-cylinder flow folders such
    as saved/cylinder_4 and saved/cylinder_5.

    Differences from BenchmarkNavigationEnv / env_benchmark_navigation.foil_env:
    - allows an explicit flow layout directory instead of geometry-derived names
    - parses any number of real cylinders from the layout .txt file
    - samples only from the init ids that actually exist in the chosen folder
    """

    def __init__(self, *args, _flow_layout_dir=None, _strict_flow_ids=True, **kwargs):
        self.explicit_flow_layout_dir = self._normalize_layout_dir(_flow_layout_dir)
        self.strict_flow_ids = bool(_strict_flow_ids)
        self.available_flow_ids = []
        self.real_cylinder_count = 3
        self.total_cylinder_count = 3
        super().__init__(*args, **kwargs)
        self.available_flow_ids = self._discover_available_flow_ids()

        if self.explicit_flow_layout_dir and not self.available_flow_ids:
            layout_root = self._get_layout_root()
            raise FileNotFoundError(
                f"No valid init_*.txt/.bdim pairs found in explicit flow layout dir: {layout_root}"
            )

    def _normalize_layout_dir(self, layout_dir):
        if layout_dir is None:
            return None
        layout_dir = str(layout_dir).strip()
        return layout_dir or None

    def _get_flow_layout_dirname(self):
        if self.explicit_flow_layout_dir is not None:
            return self.explicit_flow_layout_dir
        return super()._get_flow_layout_dirname()

    def _get_layout_root(self):
        return os.path.dirname(
            get_server_saved_layout_path(
                self.server_sketch_dir,
                self._get_flow_layout_dirname(),
                "init_0.txt",
                required=False,
            )
        )

    def _discover_available_flow_ids(self):
        layout_root = self._get_layout_root()
        if not os.path.isdir(layout_root):
            return []

        matched_suffixes = {}
        pattern = re.compile(r"^init_(\d+)\.(txt|bdim)$")
        for file_name in os.listdir(layout_root):
            match = pattern.match(file_name)
            if match is None:
                continue
            flow_id = int(match.group(1))
            suffix = match.group(2)
            matched_suffixes.setdefault(flow_id, set()).add(suffix)

        return sorted(
            flow_id
            for flow_id, suffixes in matched_suffixes.items()
            if {"txt", "bdim"}.issubset(suffixes)
        )

    def _build_circle_layout(self, centers):
        flat_centers = np.asarray(centers, dtype=float).reshape(-1)
        if flat_centers.size < 6 or flat_centers.size % 2 != 0:
            raise ValueError(
                "Obstacle layout must contain an even number of coordinates for at least 3 cylinders, "
                f"got {flat_centers.size} values from {self._get_flow_layout_dirname()}"
            )

        layout = []
        for index in range(0, flat_centers.size, 2):
            layout.append(
                {
                    "center": (float(flat_centers[index]), float(flat_centers[index + 1])),
                    "radius": self.cylinder_radius,
                }
            )

        self.real_cylinder_count = len(layout)
        return layout

    def _load_obstacle_layout(self, flow_init, _add_virtual_cylinders=False, _custom_cylinders=None):
        if self.strict_flow_ids and self.available_flow_ids and int(flow_init) not in self.available_flow_ids:
            raise ValueError(
                f"flow_init={flow_init} is not available in {self._get_flow_layout_dirname()}. "
                f"Available ids: {self.available_flow_ids}"
            )

        super()._load_obstacle_layout(
            flow_init=flow_init,
            _add_virtual_cylinders=_add_virtual_cylinders,
            _custom_cylinders=_custom_cylinders,
        )
        self.total_cylinder_count = len(self.circles)

    def _resolve_flow_init(self, _flow_init):
        if _flow_init:
            flow_init = int(_flow_init)
            print(f"Flow Reset Input:{flow_init}")
        elif self.flow_num:
            flow_init = int(self.flow_num)
            print(f"Flow Reset Fixed:{flow_init}")
        elif self.available_flow_ids:
            flow_init = int(random.choice(self.available_flow_ids))
            print(
                f"Flow Reset Random From {self._get_flow_layout_dirname()}:"
                f"{flow_init} candidates={self.available_flow_ids}"
            )
        else:
            flow_init = super()._resolve_flow_init(_flow_init)

        if self.strict_flow_ids and self.available_flow_ids and flow_init not in self.available_flow_ids:
            raise ValueError(
                f"Requested flow_init={flow_init} is not available in {self._get_flow_layout_dirname()}. "
                f"Available ids: {self.available_flow_ids}"
            )

        return flow_init

    def _build_reset_payload(self, flow_init, agent_init_x, agent_init_y):
        payload = super()._build_reset_payload(flow_init, agent_init_x, agent_init_y)
        if self.explicit_flow_layout_dir is not None:
            payload["flow_layout_dir"] = self.explicit_flow_layout_dir
        return payload

    def _build_info_dict(self, state):
        info = super()._build_info_dict(state)
        info["flow_layout_dir"] = self._get_flow_layout_dirname()
        info["real_cylinder_count"] = int(self.real_cylinder_count)
        info["total_cylinder_count"] = int(self.total_cylinder_count)
        return info


MultiCylinderNavigationEnv = foil_env
