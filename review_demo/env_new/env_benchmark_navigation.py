"""Benchmark navigation environment for free-space and geometry-scaled evaluation."""

from xmlrpc.client import ServerProxy
import subprocess
import json
import time
import random
import numpy as np
import argparse
from gym.spaces import Box
import os
import signal
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
try:
    from termcolor import colored
except ImportError:
    def colored(text, *_args, **_kwargs):
        return text
from math import *
import matplotlib.colors as mcolors
import matplotlib.patches as patches
from matplotlib.patches import Arc, Wedge
from mpl_toolkits.axes_grid1 import make_axes_locatable

from .server_process_utils import (
    build_processing_server_command,
    build_server_launch_command,
    build_server_popen_kwargs,
    get_server_saved_layout_path,
)


# Port Check
def is_port_in_use(port: int) -> bool:
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(('localhost', port)) == 0

class foil_env:
    def __init__(self, config=None, info='', local_port=None, network_port=None,
             target_center=None, target_position=None, start_center=None,
             start_position=None, max_step=None, _include_flow=False,
             _plot_flow=False, _proccess_flow=False, _random_range = 56, _flow_range=16, _switch_range = 12, _init_flow_num=0, _pos_normalize=True, _is_test=False, _is_random = True, _set_random=0,
             _state_dim=18, u_range=20.0, v_range=20.0, w_range=5.0, _forward_only = False, _obstacle_avoid=False, _is_switch=False, _theta_mode=False, u_clip=20.0, v_clip=20.0, w_clip=5.0,
             _use_new_obs8=False, _test_info=False, video_dir="./hrl_model_output/video_frames", _near_mode=False, _fov = np.pi, verbose=True, plot_mode="full", custom_trajectory=None, hover_points=None, _self_center=False, _u_inf=1.0,
             _server_sketch_dir="PinballCFD_server_new", _use_cylinder_specific_init_dirs=False, _cylinder_diameter=16.0, _flow_reference_diameter=None, _agent_major_axis=8.0):
        """
        Basic Info:
        - Expansion Factor: 16
        - Window Range: 320 * 128
        - Real Range: 20 * 8
        - Ellipse Agent: a = 1.5 * b; a = 4
        - Cylinder(3): r = 8
        """
        self._init_core_settings(
            _init_flow_num=_init_flow_num,
            _obstacle_avoid=_obstacle_avoid,
            _is_switch=_is_switch,
            _theta_mode=_theta_mode,
            _test_info=_test_info,
            _near_mode=_near_mode,
            _fov=_fov,
            verbose=verbose,
            plot_mode=plot_mode,
            custom_trajectory=custom_trajectory,
            hover_points=hover_points,
            _self_center=_self_center,
            _u_inf=_u_inf,
            _server_sketch_dir=_server_sketch_dir,
            _use_cylinder_specific_init_dirs=_use_cylinder_specific_init_dirs,
            _cylinder_diameter=_cylinder_diameter,
            _flow_reference_diameter=_flow_reference_diameter,
            _agent_major_axis=_agent_major_axis,
        )
        self._init_state_space(
            _include_flow=_include_flow,
            _pos_normalize=_pos_normalize,
            _is_test=_is_test,
            _is_random=_is_random,
            _set_random=_set_random,
            _state_dim=_state_dim,
            _use_new_obs8=_use_new_obs8,
        )
        self._init_action_spaces(
            u_range=u_range,
            v_range=v_range,
            w_range=w_range,
            _forward_only=_forward_only,
            u_clip=u_clip,
            v_clip=v_clip,
            w_clip=w_clip,
        )
        self._init_episode_settings(max_step=max_step, video_dir=video_dir)
        self._init_runtime_settings(config=config, local_port=local_port)
        self._init_target_settings(
            target_center=target_center,
            target_position=target_position,
            start_center=start_center,
            start_position=start_position,
            _random_range=_random_range,
            _switch_range=_switch_range,
        )
        self._init_runtime_buffers(_proccess_flow=_proccess_flow, _flow_range=_flow_range)
        self._init_plot_settings(_plot_flow=_plot_flow)
        self._connect_server(info=info, local_port=local_port, network_port=network_port)
        self._seed_random_generators()

    # Initialization helpers
    def _init_core_settings(self, _init_flow_num, _obstacle_avoid, _is_switch, _theta_mode,
                            _test_info, _near_mode, _fov, verbose, plot_mode,
                            custom_trajectory, hover_points, _self_center, _u_inf,
                            _server_sketch_dir, _use_cylinder_specific_init_dirs, _cylinder_diameter,
                            _flow_reference_diameter, _agent_major_axis):
        self.window_r = 16
        self.x_range = 20 * self.window_r
        self.y_range = 8 * self.window_r
        self.reference_obstacle_radius = self.window_r / 2.0
        self.server_sketch_dir = _server_sketch_dir
        self.use_cylinder_specific_init_dirs = _use_cylinder_specific_init_dirs
        self._set_agent_geometry(_agent_major_axis)
        self._set_cylinder_geometry(_cylinder_diameter)
        self._set_flow_reference_diameter(_flow_reference_diameter)
        self.circles = [
            {"center": (53, 32), "radius": self.cylinder_radius},
            {"center": (53, 96), "radius": self.cylinder_radius},
            {"center": (109, 64), "radius": self.cylinder_radius},
        ]
        self.flow_num = _init_flow_num
        self._obstacle_avoid = _obstacle_avoid
        self._is_switch = _is_switch
        self._theta_mode = _theta_mode
        self._test_info = _test_info
        self._obstacle_mode = _near_mode
        self._fov = _fov
        self._self_center = _self_center
        self.flow_init = 0
        self.re = 500
        self.u_inf = float(_u_inf)
        self.verbose = verbose
        self.plot_mode = plot_mode
        self.custom_trajectory = [] if custom_trajectory is None else custom_trajectory
        self.hover_points = [] if hover_points is None else hover_points
        self.end_state = "moving"

    def _init_state_space(self, _include_flow, _pos_normalize, _is_test, _is_random,
                          _set_random, _state_dim, _use_new_obs8):
        self.include_flow = _include_flow
        self._pos_normalize = _pos_normalize
        self._is_test = _is_test
        self._is_random = _is_random
        self._set_random = _set_random
        self._use_new_obs8 = _use_new_obs8
        self.observation_dim = _state_dim
        self.state = np.zeros(self.observation_dim)
        self.pre_state = np.zeros(self.observation_dim)
        self.observation_space = Box(low=-1e6, high=1e6, shape=[self.observation_dim])

    def _init_action_spaces(self, u_range, v_range, w_range, _forward_only, u_clip, v_clip, w_clip):
        self.forward_mode = _forward_only
        if _forward_only:
            self.action_dim = 1
            low = np.array([0], dtype=np.float32)
            high = np.array([np.pi], dtype=np.float32)
        elif self._theta_mode:
            self.action_dim = 1
            low = np.array([-np.pi], dtype=np.float32)
            high = np.array([np.pi], dtype=np.float32)
        else:
            self.action_dim = 2
            low = np.array([-1.0, -1.0], dtype=np.float32)
            high = np.array([1.0, 1.0], dtype=np.float32)

        self.low = low
        self.high = high
        self.action_space = Box(low=low, high=high, shape=(self.action_dim,), dtype=np.float32)

        self.lc_action_dim = 3
        self.lc_low = np.array([-float(u_range), -float(v_range), -float(w_range)], dtype=np.float32)
        self.lc_high = np.array([float(u_range), float(v_range), float(w_range)], dtype=np.float32)
        self.lc_action_space = Box(
            low=self.lc_low,
            high=self.lc_high,
            shape=(self.lc_action_dim,),
            dtype=np.float32,
        )

        self.clip_low = np.array([-float(u_clip), -float(v_clip), -float(w_clip)], dtype=np.float32)
        self.clip_high = np.array([float(u_clip), float(v_clip), float(w_clip)], dtype=np.float32)

    def _init_episode_settings(self, max_step, video_dir):
        self.step_counter = 0
        self.steps_default = 300
        self.dt = 0.075
        self.t_step_max = max_step if max_step else self.steps_default
        self.reward = 0
        self.done = False
        self.frame_id = 0
        self.video_dir = video_dir

    def _init_runtime_settings(self, config, local_port):
        self.action_interval = config.action_interval
        self.unwrapped = self
        self.unwrapped.spec = None
        self.local_port = local_port
        self.server = None
        self.proxy = None
        self._terminated = False

    def _init_target_settings(self, target_center, target_position, start_center, start_position,
                              _random_range, _switch_range):
        self.agent_pos = np.array([0.0, 0.0])
        self.prev_agent_pos = np.array([0.0, 0.0])
        self.target_r = 0.5
        self.random_range = _random_range
        self.switch_range = _switch_range

        self.target_default = np.array([64, 64], dtype=float)
        if target_center is not None:
            self.target_default = np.array(target_center, dtype=float)

        self.start_default = np.array([220, 64], dtype=float)
        if start_center is not None:
            self.start_default = np.array(start_center, dtype=float)

        self.target_position = self.target_default.copy()
        self.target_position_lc = self.target_position.copy()
        self.start_position = self.start_default.copy()
        self._is_fixed_target = target_position is not None
        self._is_fixed_start = start_position is not None

        if target_position is not None:
            self.target_default = np.array(target_position, dtype=float)
            self.target_position = self.target_default.copy()
        if start_position is not None:
            self.start_default = np.array(start_position, dtype=float)
            self.start_position = self.start_default.copy()

        self.d_2_target = 0
        self.d_2_target_min = np.inf
        self._rolls = 0
        self._roll_count = 0
        self._collision_count = 0
        self._roll_punish = -50
        self._old_dis_2_barricade = self.max_detect_dis
        self.safe_range_flag = False
        self.old_direction = 0
        self.old_angle = 1

    def _format_cylinder_diameter_tag(self, diameter=None):
        value = float(self.cylinder_diameter if diameter is None else diameter)
        if abs(value - round(value)) < 1e-6:
            return str(int(round(value)))
        return f"{value:g}"

    def _set_agent_geometry(self, agent_major_axis):
        agent_major_axis = float(agent_major_axis)
        if agent_major_axis <= 0.0:
            raise ValueError(f"agent_major_axis must be positive, got {agent_major_axis}")
        self.agent_major_axis = agent_major_axis
        self.agent_aspect_ratio = 1.5
        self.ellipse_a = 0.5 * self.agent_major_axis
        self.ellipse_b = self.ellipse_a / self.agent_aspect_ratio

    def _set_cylinder_geometry(self, cylinder_diameter):
        self.cylinder_diameter = float(cylinder_diameter)
        self.cylinder_radius = max(0.0, 0.5 * self.cylinder_diameter)
        self.max_detect_dis = max(0.0, 24 - self.reference_obstacle_radius)

    def _set_flow_reference_diameter(self, flow_reference_diameter):
        if flow_reference_diameter is None:
            flow_reference_diameter = self.cylinder_diameter
        flow_reference_diameter = float(flow_reference_diameter)
        if flow_reference_diameter <= 0.0:
            raise ValueError(f"flow_reference_diameter must be positive, got {flow_reference_diameter}")
        self.flow_reference_diameter = flow_reference_diameter

    def _get_obstacle_sensing_threshold(self):
        return self.max_detect_dis + self.reference_obstacle_radius

    def _get_special_flow_layout_dirname(self):
        if not np.isclose(self.flow_reference_diameter, self.cylinder_diameter, atol=1e-6):
            return None
        re_value = int(round(getattr(self, "re", -1)))
        if np.isclose(self.cylinder_diameter, 8.0, atol=1e-6) and re_value == 250:
            return "init_8_250"
        if np.isclose(self.cylinder_diameter, 32.0, atol=1e-6) and re_value == 1000:
            return "init_32_1000"
        return None

    def _get_flow_layout_dirname(self):
        if self.use_cylinder_specific_init_dirs or self.server_sketch_dir.endswith("_new"):
            special_layout_dir = self._get_special_flow_layout_dirname()
            if special_layout_dir is not None:
                return special_layout_dir
            geometry_tag = self._format_cylinder_diameter_tag()
            flow_tag = self._format_cylinder_diameter_tag(self.flow_reference_diameter)
            if not np.isclose(self.flow_reference_diameter, self.cylinder_diameter, atol=1e-6):
                return f"init_{geometry_tag}_fd_{flow_tag}"
            return f"init_{geometry_tag}"
        return "init"

    def _get_flow_layout_path(self, flow_init, suffix):
        layout_dir = self._get_flow_layout_dirname()
        return get_server_saved_layout_path(
            self.server_sketch_dir,
            layout_dir,
            f"init_{flow_init}{suffix}",
        )

    def _init_runtime_buffers(self, _proccess_flow, _flow_range):
        self.agent_pos_history = []
        self.angle = 0
        self.vel_angle = 0
        self.speed = 0
        self.agent_velocity = []
        self.pressure = []
        self.u_flow = []
        self.v_flow = []
        self._proccess_flow = _proccess_flow
        self.flow_speed = 0
        if self._proccess_flow:
            self.flow_range = _flow_range
            self.last_flow_x = np.zeros((2 * self.flow_range, 2 * self.flow_range))
            self.last_flow_y = np.zeros((2 * self.flow_range, 2 * self.flow_range))
        self.action = []
        self.state_14 = []
        self.pre_state_14 = []

    def _init_plot_settings(self, _plot_flow):
        self._plot_flow = _plot_flow
        self.frame_pause = 0.03
        self.fig, self.ax = plt.subplots(figsize=(16, 9))

    def _connect_server(self, info, local_port, network_port):
        flow_flag = 'true' if self.include_flow else 'false'
        port = self._select_network_port(network_port)
        if local_port is None:
            base_command = build_processing_server_command(
                self.server_sketch_dir,
                port,
                flow_flag,
                self.re,
                self.u_inf,
            )
            command = build_server_launch_command(base_command)
            self.server = subprocess.Popen(command, **build_server_popen_kwargs())
            time.sleep(20)
            print("server start")
            self.proxy = ServerProxy(f"http://localhost:{port}/")
        else:
            self.proxy = ServerProxy(f"http://localhost:{local_port}/")

    def _select_network_port(self, network_port):
        if network_port is not None:
            return network_port
        while True:
            port = random.randint(6000, 8000)
            if not is_port_in_use(port):
                return port

    def _seed_random_generators(self):
        if self._is_random:
            random.seed(None)
            np.random.seed(None)
        else:
            random.seed(self._set_random)
            np.random.seed(self._set_random)


    def get_flow_velocity(self):
        """
        Compute the velocity field around the agent and store it in 16x16 grids.
        All returned values will be clipped to [-2.5, 2.5].

        Returns:
        v_x_grid, v_y_grid : Two numpy arrays where the small square region is filled with 0,
                            and values clipped to [-2.5, 2.5].
        """
        v_x = self.u_flow
        v_y = self.v_flow
        x, y = self.agent_pos
        # Mask Range
        a = int(self.ellipse_a)
        r_large = int(self.flow_range)
        _cut_range = 2 * r_large
        # Flow Range
        H, W = v_x.shape

        # Checking NaN
        if np.isnan(x) or np.isnan(y):
            print(f"Warning: Agent position contains NaN (x={x}, y={y}).")
            return self.last_flow_x, self.last_flow_y

        # Checking Abnormal Position
        if x < -r_large or y < -r_large or x >= H + r_large or y >= W + r_large:
            print(f"Warning: Agent position out of bounds (x={x}, y={y}).")
            return self.last_flow_x, self.last_flow_y

        # Safety_margin
        safety_margin = 4
        pad_width = r_large + safety_margin

        # Mirror Padding
        v_x_padded = np.pad(v_x, pad_width=pad_width, mode='reflect')
        v_y_padded = np.pad(v_y, pad_width=pad_width, mode='reflect')
        x_padded = int(x + pad_width)
        y_padded = int(y + pad_width)

        v_x_region = v_x_padded[x_padded - r_large:x_padded + r_large + 1,
                                y_padded - r_large:y_padded + r_large + 1]
        v_y_region = v_y_padded[x_padded - r_large:x_padded + r_large + 1,
                                y_padded - r_large:y_padded + r_large + 1]

        mask = np.ones_like(v_x_region, dtype=bool)
        mask[r_large - a:r_large + a + 1, r_large - a:r_large + a + 1] = False
        v_x_region[~mask] = 0
        v_y_region[~mask] = 0

        # Clip values to [-2.5, 2.5]
        v_x_region = np.clip(v_x_region, -2.5, 2.5)
        v_y_region = np.clip(v_y_region, -2.5, 2.5)

        return v_x_region[:_cut_range, :_cut_range], v_y_region[:_cut_range, :_cut_range]


    def clip_action(self, action):
        # action = np.clip(action, self.lc_low, self.lc_high)
        action = np.clip(action, self.clip_low, self.clip_high)
        return action
    
    def sense(self,dist):
        sense_thresh = self._get_obstacle_sensing_threshold()
        if dist > sense_thresh:
            return 1.0
        return dist/ sense_thresh
    
    def set_lc_target(self, _lc_target):
        self.target_position_lc = _lc_target
    
    def set_target(self, _target):
        self.target_position = _target

    # Observation helpers
    def _build_info_dict(self, state):
        return {
            "vel_x": state[0],
            "vel_y": state[1],
            "vel_angle": state[2],
            "pos_x": state[3],
            "pos_y": state[4],
            "angle": state[5],
            "pressure_1": state[6],
            "pressure_2": state[7],
            "pressure_3": state[8],
            "pressure_4": state[9],
            "pressure_5": state[10],
            "pressure_6": state[11],
            "u_inf": self.u_inf,
            "pressure_7": state[12],
            "pressure_8": state[13],
        }

    def _decode_server_state(self, response):
        if self.include_flow:
            step_state, vflow_x, vflow_y = self.parseStep(response, self.include_flow)
            return (
                np.array(step_state, dtype=np.float32),
                np.array(vflow_x, dtype=np.float32),
                np.array(vflow_y, dtype=np.float32),
            )
        step_state = self.parseStep(response, self.include_flow)
        return np.array(step_state, dtype=np.float32), None, None

    def _update_agent_snapshot(self, state):
        self.agent_pos = np.array([state[3], state[4]], dtype=np.float32)
        self.angle = state[5]
        self.speed = sqrt(state[0] ** 2 + state[1] ** 2)
        self.agent_velocity = np.array([state[0], state[1]], dtype=np.float32)
        self.vel_angle = abs(state[2])
        self.pressure = state[6:14]

    def _build_low_level_state(self, raw_state):
        lc_state = raw_state.copy()
        lc_state[3] = self.target_position[0] - lc_state[3]
        lc_state[4] = self.target_position[1] - lc_state[4]
        return lc_state

    def _encode_target_relative_state(self, raw_state, distance_to_target):
        encoded_state = raw_state.copy()
        delta_x = self.target_position[0] - raw_state[3]
        delta_y = self.target_position[1] - raw_state[4]
        rel_x, rel_y, near_flag = 0.0, 0.0, 0.0

        if self._pos_normalize:
            near_threshold = self._get_obstacle_sensing_threshold()
            if distance_to_target < near_threshold:
                rel_x = delta_x
                rel_y = delta_y
                near_flag = 1.0
            encoded_state[3] = delta_x / near_threshold
            encoded_state[4] = delta_y / near_threshold
        else:
            encoded_state[3] = delta_x
            encoded_state[4] = delta_y

        return encoded_state, rel_x, rel_y, near_flag

    def _compute_obstacle_features(self):
        agent_pos = np.array(self.agent_pos, dtype=np.float32)
        cos_a = np.cos(-self.angle)
        sin_a = np.sin(-self.angle)
        rotation = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
        forward_local = np.array([-1.0, 0.0], dtype=np.float32)
        barricade_candidates = []

        for circle in self.circles:
            obstacle_pos = np.array(circle["center"], dtype=np.float32)
            obstacle_radius = circle.get("radius", 1.0)
            vec_world = obstacle_pos - agent_pos
            center_distance = np.linalg.norm(vec_world)
            edge_distance = center_distance - obstacle_radius
            if edge_distance < 1e-5 or edge_distance > self.max_detect_dis:
                continue

            unit_vec_world = vec_world / (center_distance + 1e-8)
            edge_point_world = obstacle_pos - unit_vec_world * obstacle_radius
            if self._self_center:
                vec_edge_local = rotation @ (edge_point_world - agent_pos)
            else:
                vec_edge_local = edge_point_world - agent_pos

            unit_vec_local = vec_edge_local / (np.linalg.norm(vec_edge_local) + 1e-8)
            angle = np.arccos(np.clip(np.dot(forward_local, unit_vec_local), -1.0, 1.0))
            if angle <= (self._fov / 2):
                barricade_candidates.append(
                    (edge_distance, vec_edge_local[0], vec_edge_local[1], edge_point_world)
                )

        if not barricade_candidates:
            self.safe_range_flag = False
            closest_distance = self.max_detect_dis
            if self._pos_normalize:
                closest_dx, closest_dy = -1.0, 1.0
            else:
                closest_dx, closest_dy = self.max_detect_dis, self.max_detect_dis
            direction = 0
            angle_rad = np.pi
        else:
            self.safe_range_flag = True
            barricade_candidates.sort(key=lambda item: item[0])
            closest_distance = barricade_candidates[0][0]

            if self._pos_normalize:
                closest_dx = np.clip(barricade_candidates[0][1] / self.max_detect_dis, -1.0, 0.0)
                closest_dy = np.clip(barricade_candidates[0][2] / self.max_detect_dis, -1.0, 1.0)
            else:
                closest_dx = barricade_candidates[0][1]
                closest_dy = barricade_candidates[0][2]

            obstacle_pos = np.array(barricade_candidates[0][3], dtype=np.float32)
            target_pos = np.array(self.target_position, dtype=np.float32)
            vec1 = agent_pos - obstacle_pos
            vec2 = target_pos - obstacle_pos
            unit_vec1 = vec1 / (np.linalg.norm(vec1) + 1e-8)
            unit_vec2 = vec2 / (np.linalg.norm(vec2) + 1e-8)
            dot = np.dot(unit_vec1, unit_vec2)
            cross = np.cross(unit_vec1, unit_vec2)
            angle_rad = np.arccos(np.clip(dot, -1.0, 1.0))
            direction = np.sign(cross)

        obstacle_distance = min(closest_distance, self.max_detect_dis)
        barricade_state = np.array([closest_dx, closest_dy], dtype=np.float32)
        angle_norm = angle_rad / np.pi
        return obstacle_distance, barricade_state, direction, angle_norm

    def _compute_border_state(self):
        x_min, x_max = 4, self.x_range - 4
        y_min, y_max = 4, self.y_range - 4
        x, y = np.array(self.agent_pos, dtype=np.float32)
        return np.array(
            [
                self.sense(x - x_min),
                self.sense(x_max - x),
                self.sense(y - y_min),
                self.sense(y_max - y),
            ],
            dtype=np.float32,
        )

    def _build_state_observation(self, state_1, barricade_state, direction, angle_norm,
                                 state_border, rel_x, rel_y, near_flag):
        if self.observation_dim == 3:
            return state_1[3:6]
        if self.observation_dim == 6:
            return state_1[:6]
        if self.observation_dim == 8:
            if self._use_new_obs8:
                return np.array(
                    [
                        state_1[3],
                        state_1[4],
                        state_1[0],
                        state_1[1],
                        barricade_state[0],
                        barricade_state[1],
                        direction,
                        angle_norm,
                    ],
                    dtype=np.float32,
                )
            return np.hstack([state_1[:6], barricade_state]).astype(np.float32)
        if self.observation_dim == 10:
            return np.hstack([state_1[:6], barricade_state, direction, angle_norm]).astype(np.float32)
        if self.observation_dim == 11:
            return np.hstack([state_1[3:6], state_1[6:14]]).astype(np.float32)
        if self.observation_dim == 14:
            return state_1
        if self.observation_dim == 16:
            return np.hstack([state_1, barricade_state]).astype(np.float32)
        if self.observation_dim == 18:
            if self._obstacle_avoid:
                return np.hstack([state_1, barricade_state, direction, angle_norm]).astype(np.float32)
            return np.hstack([state_1, state_border]).astype(np.float32)
        if self.observation_dim == 20:
            return np.hstack([state_1, barricade_state, state_border]).astype(np.float32)
        if self.observation_dim == 22:
            return np.hstack([state_1, barricade_state, direction, angle_norm, state_border]).astype(np.float32)
        if self.observation_dim == 25:
            return np.hstack([state_1, barricade_state, direction, angle_norm, state_border, rel_x, rel_y, near_flag]).astype(np.float32)
        raise ValueError(f"Unsupported observation_dim: {self.observation_dim}")

    # Transition helpers
    def _rollout_action(self, action):
        action_json = {"v1": float(action[0]), "v2": float(action[1]), "v3": float(action[2])}
        state = self.state.copy()
        state_check = state.copy()
        v_x = None
        v_y = None

        for _ in range(self.action_interval):
            response = self.proxy.connect.Step(json.dumps(action_json))
            state, v_x, v_y = self._decode_server_state(response)
            state_check = state.copy()

        return state, state.copy(), state_check, v_x, v_y

    def _compute_shaped_reward(self, distance_to_target, obstacle_distance, direction, angle_norm, state_border):
        if self.old_direction == 0 and direction != 0:
            print(colored(f"**** Direction Confirm: {direction} ****", 'magenta'))
        if self.old_direction != 0 and direction != 0 and self.old_direction != direction:
            print(colored(f"**** Direction Switch: {self.old_direction} -> {direction} ****", 'magenta'))

        time_punish = -2 * self.dt
        avoid_penalty = 50 * (obstacle_distance - self._old_dis_2_barricade)
        target_reward = 10 * (self.d_2_target - distance_to_target)
        angle_reward = 5 * (self.old_angle - angle_norm) * abs(self.old_direction) * abs(direction)
        roll_switch_punish = -100 * abs(direction - self.old_direction) * abs(self.old_direction) * abs(direction)
        border_penalty = -50 * np.sum(1.0 - state_border)
        near_threshold = self._get_obstacle_sensing_threshold()
        reward = 0

        if self.observation_dim in (14, 6, 11):
            reward = time_punish + target_reward
        if self.observation_dim in (16, 8):
            reward = time_punish + target_reward + avoid_penalty
        if self.observation_dim in (18, 10):
            if self._obstacle_avoid:
                reward = time_punish + target_reward + avoid_penalty + angle_reward + roll_switch_punish
            else:
                reward = time_punish + target_reward + border_penalty
        if self.observation_dim == 20:
            reward = time_punish + target_reward + avoid_penalty + border_penalty
        if self.observation_dim == 22:
            reward = time_punish + target_reward + 2 * avoid_penalty + angle_reward + roll_switch_punish + border_penalty
        if self.observation_dim == 25:
            reward = time_punish + target_reward + avoid_penalty + angle_reward + border_penalty + roll_switch_punish
            if distance_to_target < near_threshold:
                reward = time_punish + 5 * target_reward

        return reward

    def _evaluate_step_outcome(self, state_check, distance_to_target, obstacle_distance, direction, angle_norm, state_border):
        terminated = False
        truncated = False
        collide = False
        time_out = False
        out_bound = False
        reward = 0

        if self.is_out_of_bounds():
            out_bound = True
            truncated = True
            reward = -100 if self._obstacle_mode else -500
            self.end_state = "outbound"
            print(colored(f"**** Episode Finished At: {self.step_counter} **** Hit Boundary.", 'red'))
        elif np.isnan(state_check).any() or np.isinf(state_check).any():
            out_bound = True
            truncated = True
            reward = -500
            self.end_state = "outbound"
            print(colored(f"**** Episode Finished At: {self.step_counter} **** Invalid state_1 detected (NaN/Inf).", 'red'))
        elif self.is_in_circle(self.circles):
            self._collision_count += 1
            if self._collision_count > 0:
                self.end_state = "collide"
                collide = True
                truncated = True
                reward = -50 if self._obstacle_mode else -500
                print(colored(f"**** Episode Finished At: {self.step_counter} **** Too Many Collisions.", 'red'))
            else:
                reward = -50 if self._obstacle_mode else -250
                print(colored(f"**** Forbidden Move **** Hit Circles{int(self._collision_count)}.", 'yellow'))
        elif self.step_counter >= self.t_step_max or self.done:
            self.end_state = "timelimit"
            time_out = True
            truncated = True
            reward = -100 if self._obstacle_mode else 0
            print(colored(f"**** Episode Finished D_2_T: {distance_to_target}**** Reaches Env Time limit.", 'blue'))
        elif self.is_reach_target():
            self.end_state = "success"
            terminated = True
            reward = 200 if self._obstacle_mode else 500
            if self.verbose:
                print(colored(f"**** Episode Finished At: {self.step_counter} **** SUCCESS.", 'green'))
        else:
            reward = self._compute_shaped_reward(
                distance_to_target=distance_to_target,
                obstacle_distance=obstacle_distance,
                direction=direction,
                angle_norm=angle_norm,
                state_border=state_border,
            )
            current_roll_count = self.angle / (2 * pi)
            full_turns = int(current_roll_count) - int(self._roll_count)
            if full_turns != 0:
                self._rolls += 1
                print(colored(f"**** Over Roll: {int(self._roll_count)} to {int(current_roll_count)} ****", 'blue'))
                reward += abs(full_turns) * self._roll_punish
                if self._rolls > 5:
                    print(colored(f"**** Episode terminated: Over-Roll At: {self.step_counter} ****", 'red'))
                    truncated = True
                    reward = -500
            self._roll_count = current_roll_count

        return reward, terminated, truncated, collide, time_out, out_bound

    def _commit_transition(self, distance_to_target, obstacle_distance, reward, direction, angle_norm):
        self.d_2_target = distance_to_target
        self.d_2_target_min = min(self.d_2_target, self.d_2_target_min)
        self.reward = reward
        self._old_dis_2_barricade = obstacle_distance
        self.old_angle = angle_norm
        self.old_direction = direction

    def _build_step_return(self, terminated, truncated, info, v_x, v_y,
                           out_bound=False, time_out=False, collide=False):
        if self.include_flow:
            self.u_flow = v_x
            self.v_flow = v_y
            if self._plot_flow:
                self.agent_pos_history.append(self.agent_pos.copy())
                self._render_frame(_save=True)
            if self._proccess_flow:
                v_x_grid, v_y_grid = self.get_flow_velocity()
                self.last_flow_x = v_x_grid
                self.last_flow_y = v_y_grid
                flow_input = np.stack([v_x_grid, v_y_grid], axis=0)
                if self._test_info:
                    return self.state, self.reward, terminated, out_bound, time_out, collide, info, flow_input
                return self.state, self.reward, terminated, truncated, info, flow_input
        if self._test_info:
            return self.state, self.reward, terminated, out_bound, time_out, collide, info
        return self.state, self.reward, terminated, truncated, info

    def step(self, action):
        self.safe_range_flag = False
        self.step_counter += 1
        action = self.clip_action(action)
        self.action = action
        self.prev_agent_pos = self.agent_pos.copy()
        self.pre_state = self.state.copy()
        self.pre_state_14 = self.state_14.copy()
        self.end_state = "moving"

        state_1, state_2, state_check, v_x, v_y = self._rollout_action(action)
        _info = self._build_info_dict(state_1)
        if np.isnan(state_1).any() or np.isinf(state_1).any():
            self.reward = -500
            self.end_state = "outbound"
            if self._test_info:
                return self.state, self.reward, False, True, False, False, True, {"error": "NaN in state"}
            return self.state, self.reward, False, True, {"error": "NaN in state"}

        self._update_agent_snapshot(state_1)
        distance_to_target = np.linalg.norm(self.agent_pos - self.target_position)
        obstacle_distance, barricade_state, direction, angle_norm = self._compute_obstacle_features()
        state_border = self._compute_border_state()
        self.state_14 = self._build_low_level_state(state_2)
        encoded_state, rel_x, rel_y, near_flag = self._encode_target_relative_state(
            raw_state=state_1,
            distance_to_target=distance_to_target,
        )
        reward, terminated, truncated, collide, time_out, out_bound = self._evaluate_step_outcome(
            state_check=state_check,
            distance_to_target=distance_to_target,
            obstacle_distance=obstacle_distance,
            direction=direction,
            angle_norm=angle_norm,
            state_border=state_border,
        )
        self._commit_transition(
            distance_to_target=distance_to_target,
            obstacle_distance=obstacle_distance,
            reward=reward,
            direction=direction,
            angle_norm=angle_norm,
        )
        self.state = self._build_state_observation(
            state_1=encoded_state,
            barricade_state=barricade_state,
            direction=direction,
            angle_norm=angle_norm,
            state_border=state_border,
            rel_x=rel_x,
            rel_y=rel_y,
            near_flag=near_flag,
        )
        return self._build_step_return(
            terminated=terminated,
            truncated=truncated,
            info=_info,
            v_x=v_x,
            v_y=v_y,
            out_bound=out_bound,
            time_out=time_out,
            collide=collide,
        )

    def _rand_in_half_circle(self, origin, r, _half_flag):
        d = sqrt(np.random.uniform(0, r ** 2))
        if _half_flag == 1:
            theta = np.random.uniform(0, pi)
        else:
            theta = np.random.uniform(pi, 2 * pi)
        return origin + np.array([d * cos(theta), d * sin(theta)])

    def _rand_in_circle(self, origin, r):
        d = sqrt(np.random.uniform(0, r ** 2))
        theta = np.random.uniform(0, 2 * pi)
        return origin + np.array([d * cos(theta), d * sin(theta)])

    def _is_in_circles(self, point):
        for circle in self.circles:
            center = np.array(circle["center"])
            #############################################
            radius = self.max_detect_dis + 2
            #############################################
            if np.linalg.norm(point - center) < radius:
                return True
        return False
    
    def half_generate_point_outside_circles(self, origin, r, _half_flag):
        while True:
            point = self._rand_in_half_circle(origin, r, _half_flag)
            if not self._is_in_circles(point):
                return point

    def generate_point_outside_circles(self, origin, r):
        while True:
            point = self._rand_in_circle(origin, r)
            if not self._is_in_circles(point):
                return point

    # Sampling helpers
    def generate_point_in_quadrant(self, center, quadrant, r_range=(24, 28), boundary_margin=16.0):
        cx, cy = center
        min_r, max_r = r_range

        while True:
            r = random.uniform(min_r, max_r)
            theta = random.uniform(0, 2*np.pi)
            x = cx + r * np.cos(theta)
            y = cy + r * np.sin(theta)

            # Quadrant filter
            if quadrant == 1 and not (x > cx and y > cy):
                continue
            if quadrant == 2 and not (x < cx and y > cy):
                continue
            if quadrant == 3 and not (x < cx and y < cy):
                continue
            if quadrant == 4 and not (x > cx and y < cy):
                continue

            # Boundary filter
            if not (boundary_margin <= x <= self.x_range - boundary_margin and
                    boundary_margin <= y <= self.y_range - boundary_margin):
                continue

            return np.array([x, y])


    def generate_start_and_target_pair(self, boundary_margin=16.0, min_angle_deg=90, max_tries=1000):
        """
        Sample a start-target pair around one obstacle with a wide crossing angle.
        """
        center = random.choice(self.circles)["center"]
        cx, cy = center

        for _ in range(max_tries):
            if random.choice([True, False]):
                start_pos = self.generate_point_in_quadrant(center, 1, boundary_margin=boundary_margin)
                target_pos = self.generate_point_in_quadrant(center, 3, boundary_margin=boundary_margin)
            else:
                start_pos = self.generate_point_in_quadrant(center, 4, boundary_margin=boundary_margin)
                target_pos = self.generate_point_in_quadrant(center, 2, boundary_margin=boundary_margin)

            v1 = start_pos - np.array([cx, cy])
            v2 = target_pos - np.array([cx, cy])
            dot = np.dot(v1, v2)
            norm = np.linalg.norm(v1) * np.linalg.norm(v2)
            if norm == 0:
                continue
            cos_theta = np.clip(dot / norm, -1.0, 1.0)
            angle = np.degrees(np.arccos(cos_theta))

            if angle >= min_angle_deg:
                return start_pos, target_pos
        raise RuntimeError(f"Failed to generate valid start/target after {max_tries} tries")

    # Reset helpers
    def _reset_episode_trackers(self, _verbose, _Re, _u_inf):
        self.safe_range_flag = False
        self.frame_id = 0
        self.verbose = _verbose
        self.re = int(_Re)
        if _u_inf is not None:
            self.u_inf = float(_u_inf)

        self.step_counter = 0
        self.agent_pos_history = []
        self._roll_count = 0
        self._rolls = 0
        self._collision_count = 0
        self._old_dis_2_barricade = self.max_detect_dis
        self.old_direction = 0
        self.old_angle = 1
        self.action = np.array([0, 0, 0], dtype=np.float32)
        self.end_state = "moving"
        self.flow_init = 0

    def _resolve_flow_init(self, _flow_init):
        if not _flow_init:
            if self.flow_num:
                flow_init = self.flow_num
                print(f"Flow Reset Fixed:{flow_init}")
            else:
                flow_init = random.randint(1, 30)
                print(f"Flow Reset Random:{flow_init}")
        else:
            flow_init = _flow_init
            print(f"Flow Reset Input:{flow_init}")
        return flow_init

    def _build_circle_layout(self, centers):
        return [
            {"center": (centers[0], centers[1]), "radius": self.cylinder_radius},
            {"center": (centers[2], centers[3]), "radius": self.cylinder_radius},
            {"center": (centers[4], centers[5]), "radius": self.cylinder_radius},
        ]

    def _load_obstacle_layout(self, flow_init, _add_virtual_cylinders=False, _custom_cylinders=None):
        self.flow_init = flow_init
        obstacle_path = self._get_flow_layout_path(flow_init, ".txt")
        centers = np.loadtxt(obstacle_path)
        self.circles = self._build_circle_layout(centers)

        if not _add_virtual_cylinders:
            return

        use_custom = (
            _custom_cylinders is not None
            and isinstance(_custom_cylinders, (list, tuple))
            and all(isinstance(p, (list, tuple)) and len(p) == 2 for p in _custom_cylinders)
        )

        if use_custom and len(_custom_cylinders) > 0:
            virtual_centers = list(_custom_cylinders)
            print(f"Added custom virtual cylinders at: {virtual_centers}")
        else:
            virtual_centers = [(200, 64), (200, 108), (200, 16)]
            print("Added default virtual cylinders at (200,64), (200,108), (200,16).")

        self.circles.extend(
            [{"center": pos, "radius": self.cylinder_radius} for pos in virtual_centers]
        )

    def _sample_episode_positions(self, _start_position_init=None, _target_position_init=None):
        if _start_position_init is not None and _target_position_init is not None:
            self.start_position = np.array(_start_position_init, dtype=float)
            self.target_position = np.array(_target_position_init, dtype=float)
            print("Start Position Reset Input")
            print("Target Position Reset Input")
        else:
            if not self._is_fixed_target:
                print("Random Target")
                self.target_position = self.generate_point_outside_circles(self.target_default, self.random_range)

            if not self._is_fixed_start:
                print("Random Start")
                self.start_position = self.generate_point_outside_circles(self.start_default, self.random_range)

            if self._is_switch and np.random.rand() < 0.5:
                print("Swapping start and target")
                self.start_position, self.target_position = (
                    self.target_position.copy(),
                    self.start_position.copy(),
                )

            if self._obstacle_mode:
                print("Select start and target near obstacle")
                self.start_position, self.target_position = self.generate_start_and_target_pair()

        self.target_position_lc = self.target_position.copy()
        print("target_pos:", self.target_position)
        print("start_pos:", self.start_position)
        return self.start_position[0], self.start_position[1]

    def _build_reset_payload(self, flow_init, agent_init_x, agent_init_y):
        payload = {
            "v1": 0,
            "v2": 0,
            "v3": 0,
            "init_x": agent_init_x,
            "init_y": agent_init_y,
            "flow_num": float(flow_init),
            "cylinder_diameter": float(self.cylinder_diameter),
            "Re": self.re,
            "u_inf": self.u_inf,
        }
        if self.use_cylinder_specific_init_dirs or self.server_sketch_dir.endswith("_new"):
            payload["flow_reference_diameter"] = float(self.flow_reference_diameter)
            payload["agent_major_axis"] = float(self.agent_major_axis)
        return payload

    def reset(self, _flow_init=None, _start_position_init=None, _target_position_init=None, _verbose=True, _add_virtual_cylinders=False, _custom_cylinders=None, _Re = 500, _u_inf=None, _cylinder_diameter=None, _flow_reference_diameter=None, _agent_major_axis=None):
        self._reset_episode_trackers(_verbose=_verbose, _Re=_Re, _u_inf=_u_inf)
        if _agent_major_axis is not None:
            self._set_agent_geometry(_agent_major_axis)
        if _cylinder_diameter is not None:
            self._set_cylinder_geometry(_cylinder_diameter)
            self._old_dis_2_barricade = self.max_detect_dis
        if _flow_reference_diameter is not None or not hasattr(self, "flow_reference_diameter"):
            self._set_flow_reference_diameter(_flow_reference_diameter)
        flow_init = self._resolve_flow_init(_flow_init)
        self._load_obstacle_layout(
            flow_init=flow_init,
            _add_virtual_cylinders=_add_virtual_cylinders,
            _custom_cylinders=_custom_cylinders,
        )
        agent_init_x, agent_init_y = self._sample_episode_positions(
            _start_position_init=_start_position_init,
            _target_position_init=_target_position_init,
        )
        action_json = self._build_reset_payload(
            flow_init=flow_init,
            agent_init_x=agent_init_x,
            agent_init_y=agent_init_y,
        )
        response = self.proxy.connect.reset(json.dumps(action_json))
        state_1, v_x, v_y = self._decode_server_state(response)
        state_2 = state_1.copy()
        _info = self._build_info_dict(state_1)

        self._update_agent_snapshot(state_1)
        self.prev_agent_pos = self.agent_pos.copy()
        distance_to_target = np.linalg.norm(self.agent_pos - self.target_position)
        obstacle_distance, barricade_state, direction, angle_norm = self._compute_obstacle_features()
        state_border = self._compute_border_state()
        self.state_14 = self._build_low_level_state(state_2)
        self.pre_state_14 = self.state_14.copy()
        encoded_state, rel_x, rel_y, near_flag = self._encode_target_relative_state(
            raw_state=state_1,
            distance_to_target=distance_to_target,
        )

        self.d_2_target = distance_to_target
        self.d_2_target_min = distance_to_target
        self.old_angle = angle_norm
        self.old_direction = direction
        self._old_dis_2_barricade = obstacle_distance
        self.state = self._build_state_observation(
            state_1=encoded_state,
            barricade_state=barricade_state,
            direction=direction,
            angle_norm=angle_norm,
            state_border=state_border,
            rel_x=rel_x,
            rel_y=rel_y,
            near_flag=near_flag,
        )
        self.pre_state = self.state.copy()

        if self.include_flow:
            self.u_flow = v_x
            self.v_flow = v_y
            if self._plot_flow:
                self.agent_pos_history.append(self.agent_pos.copy())
                self._render_frame(_save=True, save_start_target_map=True)
            if self._proccess_flow:
                v_x_grid, v_y_grid = self.get_flow_velocity()
                self.last_flow_x = v_x_grid
                self.last_flow_y = v_y_grid
                flow_input = np.stack([v_x_grid, v_y_grid], axis=0)
                return self.state, _info, flow_input
        return self.state, _info
    

    def parseStep(self, info, _is_flow):
        all_info = json.loads(info)
        state = json.loads(all_info['state'][0])
        state_ls = [state['vel_x'], state['vel_y'], state['vel_angle'], state['pos_x'], state['pos_y'], state['angle'],
                    state['surfacePressures_1'], state['surfacePressures_2'], state['surfacePressures_3'],
                    state['surfacePressures_4'], state['surfacePressures_5'], state['surfacePressures_6'],
                    state['surfacePressures_7'], state['surfacePressures_8']]
        if _is_flow:
            flow_u = all_info.get('flow_u')
            flow_v = all_info.get('flow_v')
            return state_ls, flow_u, flow_v
        return state_ls


    def is_in_circle(self, circles):
        # Hitting obstacle
        for circle in circles:
            center = np.array(circle["center"])
            radius = circle["radius"] 
            a = self.ellipse_a
            b = self.ellipse_b
            distance = np.linalg.norm(self.agent_pos - center)
            if distance <= (a + radius):
                return True
        return False
    


    def is_out_of_bounds(self):
        _delta = 4
        x, y = self.agent_pos
        if not (_delta <= x <= self.x_range - _delta and _delta <= y <= self.y_range - _delta):
            print(f"Out of bounds: Agent_pos ({x:.2f}, {y:.2f})")
            return True
        return False

    
    def is_reach_target(self):
        x_c, y_c = self.agent_pos
        x_o, y_o = self.target_position
        # anticlockwise
        theta = self.angle
        a = self.ellipse_a
        b = self.ellipse_b
        # world coordinate to agent coordinate
        dx = x_o - x_c
        dy = y_o - y_c
        x_prime = dx * np.cos(theta) + dy * np.sin(theta)
        y_prime = -dx * np.sin(theta) + dy * np.cos(theta)
        # r = 12
        r = self.switch_range
        if self._is_test:
            # if (x_prime**2 / a**2 + y_prime**2 / b**2) <= 1:
            #     print(f"Success Steps: {self.step_counter}")
            # dx < a and dy < b
            return (x_prime**2 / a**2 + y_prime**2 / b**2) <= 1
        return dx**2 + dy**2 <= r**2

    def show_info(self, info):
        all_info = json.loads(info)
        state_json_str = all_info['state'][0]
        # state_json_str must be str or dic
        if isinstance(state_json_str, str):
            state_dict = json.loads(state_json_str)
        elif isinstance(state_json_str, dict):
            state_dict = state_json_str
        else:
            raise TypeError(f"Expected string or dict, got {type(state_json_str)}")
        # print labels
        for label in state_dict.keys():
            print(label)

    def terminate(self):
        if self._terminated:
            return
        self._terminated = True

        try:
            if hasattr(self, "fig") and self.fig is not None:
                plt.close(self.fig)
        except Exception:
            pass

        if self.local_port is not None or self.server is None:
            return

        try:
            pid = os.getpgid(self.server.pid)
        except ProcessLookupError:
            pid = None

        try:
            self.server.terminate()
        except ProcessLookupError:
            pass

        if pid is not None:
            try:
                os.killpg(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

    
    def set_traj(self, traj_input):
        self.custom_trajectory = traj_input

    def set_hover(self, hov_input):
        self.hover_points = hov_input

    def close(self):
        self.terminate()
    
    def _render_frame(self, _save=False, save_start_target_map=False):
        """
        Render a frame of the environment, optionally saving it.
        Parameters:
        -----------
        _save : bool
            Whether to save the current frame image.
        save_start_target_map : bool
            Whether to save a static map showing only start and target areas.
        """
        if len(self.agent_pos_history) == 0:
            return

        ax = self.ax
        ax.clear()
        self.plot_env(ax, mode=self.plot_mode)
        plt.draw()
        plt.pause(self.frame_pause)

        # Save full frame
        if _save:
            os.makedirs(self.video_dir, exist_ok=True)
            save_path = os.path.join(self.video_dir, f"frame_{self.frame_id:05d}.png")
            plt.savefig(save_path, bbox_inches='tight', dpi=150)
            print(f"Frame saved to {save_path}")
            self.frame_id += 1

        # Save static start-target map
        if save_start_target_map:
            self.save_start_target_map()

    # Rendering helpers
    def plot_env(self, ax, mode="full"):
        """
        Plot the environment with two modes:
        - mode="full": full visualization (vorticity, agent, start/goal, FOV, obstacles, trajectory, custom traj)
        - mode="simple": simplified version (vorticity, agent, obstacles, trajectory, hover points, reference trajectory)
        
        Parameters
        ----------
        ax : matplotlib.axes.Axes
            Matplotlib axes to plot on
        mode : str
            "full" or "simple" to select visualization style
        """
        # -------------------------------
        # Extract environment variables
        # -------------------------------
        history = getattr(self, "agent_pos_history", [])
        start_default = getattr(self, "start_default", None)
        target_default = getattr(self, "target_default", None)
        random_range = getattr(self, "random_range", 0)
        start_point = history[0] if history else (0,0)
        target = getattr(self, "target_position", None)
        current_target = getattr(self, "target_position_lc", None)
        circles = getattr(self, "circles", [])
        agent_pos = getattr(self, "agent_pos", (0,0))
        agent_angle = getattr(self, "angle", 0)
        x_range = getattr(self, "x_range", 100)
        y_range = getattr(self, "y_range", 100)
        flow_x = getattr(self, "u_flow", np.zeros((y_range, x_range)))
        flow_y = getattr(self, "v_flow", np.zeros((y_range, x_range)))
        
        ax.clear()
        
        # -------------------------------
        # Compute vorticity
        # -------------------------------
        dy, dx = y_range / flow_y.shape[1], x_range / flow_x.shape[0]
        dvdx = np.gradient(flow_y, dx, axis=0)
        dudy = np.gradient(flow_x, dy, axis=1)
        vorticity = dvdx - dudy

        vmin, vmax = -1.0, 1.0
        vorticity_clipped = np.clip(vorticity.T, vmin, vmax)
        cmap = plt.cm.seismic
        norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

        x = np.linspace(0, x_range, flow_x.shape[0])
        y = np.linspace(0, y_range, flow_x.shape[1])
        X, Y = np.meshgrid(x, y)

        im = ax.pcolormesh(X, Y, vorticity_clipped, cmap=cmap, norm=norm, shading='auto', alpha=0.7, zorder=1)

        # Colorbar
        if not hasattr(ax, "_vorticity_colorbar_added"):
            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size="2%", pad=0.2)
            cbar = plt.colorbar(im, cax=cax, orientation='vertical')
            cbar.ax.tick_params(labelsize=10)
            ax._vorticity_colorbar_added = True

        # -------------------------------
        # Obstacles
        # -------------------------------
        for circle in circles:
            ax.add_patch(plt.Circle(circle["center"], circle["radius"], color='black', alpha=0.3, zorder=4))

        # -------------------------------
        # Trajectory history
        # -------------------------------
        if history:
            hx, hy = zip(*history)
            ax.plot(hx, hy, linestyle='-', color='darkgreen', linewidth=2.5, label='Path')

        # -------------------------------
        # Mode-specific plotting
        # -------------------------------
        if mode == "full":
            # Start, goal, current target
            ax.scatter(*start_point, color='darkgreen', label='Start Position', zorder=5)
            if target is not None:
                ax.scatter(*target, color='magenta', label='Target Position', zorder=5)
            if current_target is not None:
                ax.scatter(*current_target, color='darkorange', label='Sub-target Position', zorder=5)
            
            # FOV wedge
            radius = getattr(self, "max_detect_dis", 10)
            fov_angle = np.degrees(getattr(self, "_fov", np.pi/4))
            angle_deg = np.degrees(agent_angle)
            center_angle = (angle_deg + 180) % 360
            start_angle = (center_angle - fov_angle / 2) % 360
            end_angle = (center_angle + fov_angle / 2) % 360
            wedge = Wedge(center=agent_pos, r=radius, theta1=start_angle, theta2=end_angle,
                        facecolor='darkgreen', alpha=0.2)
            ax.add_patch(wedge)
            
            # Custom trajectory
            if hasattr(self, "custom_trajectory") and len(self.custom_trajectory) > 0:
                cx, cy = zip(*self.custom_trajectory)
                ax.plot(cx, cy, linestyle='--', color='orange', linewidth=2.0, label='Predefined Trajectory', zorder=6)

        elif mode == "simple":
            if target is not None:
                ax.scatter(*target, color='magenta', label='Navigation Target', zorder=5)
            # Hover points
            if hasattr(self, "hover_points") and len(self.hover_points) > 0:
                hx, hy = zip(*self.hover_points)
                ax.scatter(hx, hy, color='red', s=40, label='Hover Points', zorder=6)
            
            # Reference trajectory
            if hasattr(self, "custom_trajectory") and len(self.custom_trajectory) > 0:
                cx, cy = zip(*self.custom_trajectory)
                ax.plot(cx, cy, linestyle='--', color='orange', linewidth=2.0, label='Reference Trajectory', zorder=6)
            
            ax.legend(fontsize=20)

        # -------------------------------
        # Agent ellipse
        # -------------------------------
        ellipse_width = 2.0 * getattr(self, "ellipse_a", 4.0)
        ellipse_height = 2.0 * getattr(self, "ellipse_b", ellipse_width / 1.5)
        ellipse = Ellipse(
            xy=agent_pos,
            width=ellipse_width,
            height=ellipse_height,
            angle=np.degrees(agent_angle),
            color='darkgreen',
            alpha=0.7,
            zorder=4,
        )
        ax.add_patch(ellipse)

        # -------------------------------
        # Final plot settings
        # -------------------------------
        scale = 16  # Grid units to physical units
        ax.set_xlim(0, x_range)
        ax.set_ylim(0, y_range)
        ax.set_aspect('equal', adjustable='box')

        # Show physical units on both axes
        xticks = np.arange(0, x_range + 1, 32)
        yticks = np.arange(0, y_range + 1, 32)
        ax.set_xticks(xticks)
        ax.set_yticks(yticks)
        ax.set_xticklabels([f"{x/scale:.0f}" for x in xticks])
        ax.set_yticklabels([f"{y/scale:.0f}" for y in yticks])

        if mode == "full":
            ax.set_title(f"Environment Visualization - Step: {getattr(self, 'step_counter', 0)}")
            ax.legend(fontsize=15)


    def save_start_target_map(self):
        """
        Save static map (flow field + start/target + obstacles) 
        and store flow data + environment metadata safely.
        """
        fig, ax = plt.subplots(figsize=(16, 9))

        x_range = self.x_range
        y_range = self.y_range
        flow_x = self.u_flow
        flow_y = self.v_flow

        # -------------------------------
        # Compute vorticity
        # -------------------------------
        dy, dx = y_range / flow_y.shape[1], x_range / flow_x.shape[0]
        dvdx = np.gradient(flow_y, dx, axis=0)
        dudy = np.gradient(flow_x, dy, axis=1)
        vorticity = dvdx - dudy

        vmin, vmax = -1.0, 1.0
        vorticity_clipped = np.clip(vorticity.T, vmin, vmax)
        cmap = plt.cm.seismic
        norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

        x = np.linspace(0, x_range, flow_x.shape[0])
        y = np.linspace(0, y_range, flow_y.shape[1])
        X, Y = np.meshgrid(x, y)

        im = ax.pcolormesh(
            X, Y, vorticity_clipped,
            cmap=cmap, norm=norm,
            shading='auto', alpha=0.7, zorder=1
        )

        if not hasattr(ax, "_vorticity_colorbar_added"):
            cbar = plt.colorbar(im, ax=ax, fraction=0.05, pad=0.02, extend='both')
            cbar.set_label("Vorticity", fontsize=12)
            cbar.ax.tick_params(labelsize=10)
            ax._vorticity_colorbar_added = True

        # -------------------------------
        # Plot start/target regions
        # -------------------------------
        start_circle = plt.Circle(self.start_default, self.random_range,
                                color='darkgreen', alpha=0.3, zorder=5)
        target_circle = plt.Circle(self.target_default, self.random_range,
                                color='yellow', alpha=0.3, zorder=5)
        ax.add_patch(start_circle)
        ax.add_patch(target_circle)

        ax.text(*self.start_default, "Start Region",
                color='magenta', fontsize=15, ha='center', va='center', weight='bold')
        ax.text(*self.target_default, "Target Region",
                color='magenta', fontsize=15, ha='center', va='center', weight='bold')

        # Plot obstacles
        for circle in self.circles:
            ax.add_patch(plt.Circle(circle["center"], circle["radius"], color='red', alpha=0.3, zorder=4))

        # -------------------------------
        # Axes and limits
        # -------------------------------
        ax.set_xlim(0, self.x_range)
        ax.set_ylim(0, self.y_range)
        ax.set_aspect('equal', adjustable='box')
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.set_xlabel("X-axis", fontsize=12)
        ax.set_ylabel("Y-axis", fontsize=12)

        os.makedirs(self.video_dir, exist_ok=True)

        # Save the static image
        map_path = os.path.join(self.video_dir, "start_target_map.png")
        plt.savefig(map_path, bbox_inches='tight', dpi=150)
        plt.close(fig)
        print(f"Start-Target map saved to {map_path}")

        # Save the flow-field arrays
        flow_data_path = os.path.join(self.video_dir, "flow_field_data.npz")
        np.savez_compressed(
            flow_data_path,
            u_flow=self.u_flow,
            v_flow=self.v_flow,
            x_range=self.x_range,
            y_range=self.y_range,
            x_grid=x,
            y_grid=y
        )
        print(f"Flow field data saved to {flow_data_path}")

        # Save metadata in a JSON-friendly format
        def to_list(v):
            return v.tolist() if isinstance(v, np.ndarray) else v

        meta_data = {
            "start_default": to_list(self.start_default),
            "target_default": to_list(self.target_default),
            "random_range": float(self.random_range),
            "obstacles": [
                {
                    "center": to_list(circle["center"]),
                    "radius": float(circle["radius"])
                }
                for circle in self.circles
            ]
        }

        json_path = os.path.join(self.video_dir, "environment_meta.json")
        with open(json_path, "w") as f:
            json.dump(meta_data, f, indent=4)
        print(f"Environment metadata saved to {json_path}")

    def save_hover_task_setup(self):
        """
        Save a static map for the hover task setup:
        - Display target and 7 start points around it
        - Show a local 24x24 flow field heatmap and quiver
        - Each start point has unique color; all labels shown in right legend
        - Legend and colorbar placed separately, non-overlapping
        """
        fig, ax = plt.subplots(figsize=(10, 8))

        # -------------------------------
        # Flow field data
        # -------------------------------
        flow_x, flow_y = self.u_flow, self.v_flow
        x_range, y_range = self.x_range, self.y_range
        target = np.array(self.target_position)

        speed_field = np.sqrt(flow_x**2 + flow_y**2)
        x = np.linspace(0, x_range, flow_x.shape[0])
        y = np.linspace(0, y_range, flow_y.shape[1])
        X, Y = np.meshgrid(x, y)

        # -------------------------------
        # Crop around the target window
        # -------------------------------
        half_window = 12
        x_min, x_max = target[0] - half_window, target[0] + half_window
        y_min, y_max = target[1] - half_window, target[1] + half_window

        x_mask = (X[0] >= x_min) & (X[0] <= x_max)
        y_mask = (Y[:, 0] >= y_min) & (Y[:, 0] <= y_max)
        X_crop = X[np.ix_(y_mask, x_mask)]
        Y_crop = Y[np.ix_(y_mask, x_mask)]
        Fx_crop = flow_x[np.ix_(x_mask, y_mask)].T
        Fy_crop = flow_y[np.ix_(x_mask, y_mask)].T
        speed_crop = speed_field[np.ix_(x_mask, y_mask)].T

        # -------------------------------
        # Background heatmap
        # -------------------------------
        vmin, vmax = 0.0, 2.5
        cmap = mcolors.LinearSegmentedColormap.from_list("red_white_blue", ["blue", "white", "red"])
        norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
        im = ax.pcolormesh(
            X_crop, Y_crop, np.clip(speed_crop, vmin, vmax),
            cmap=cmap, norm=norm, shading='auto', alpha=0.7, zorder=1
        )

        # -------------------------------
        # Full quiver arrows (no sampling)
        # -------------------------------
        mag = np.sqrt(Fx_crop**2 + Fy_crop**2)
        mag[mag == 0] = 1e-6
        ax.quiver(
            X_crop, Y_crop, Fx_crop / mag, Fy_crop / mag,
            color='black', scale=50, width=0.002, alpha=0.8, zorder=2
        )

        # -------------------------------
        # Target point
        # -------------------------------
        ax.scatter(*target, color='magenta', s=80, zorder=5)

        # -------------------------------
        # Start points (unique colors)
        # -------------------------------
        start_points = [(0, 0)]
        for r in [2, 4, 6]:
            for theta_deg in [0, 45, -45]:
                start_points.append((r, theta_deg))

        colors = plt.cm.tab10(np.linspace(0, 1, len(start_points)))
        handles = []
        for i, (r, theta) in enumerate(start_points):
            x_p = target[0] + r * np.cos(np.radians(theta))
            y_p = target[1] + r * np.sin(np.radians(theta))
            sc = ax.scatter(x_p, y_p, color=colors[i], s=60, zorder=4)
            handles.append(sc)

        # -------------------------------
        # Layout: leave room for legend
        # -------------------------------
        ax.set_position([0.08, 0.1, 0.68, 0.8])  # Leave space on the right for the legend.

        # -------------------------------
        # Colorbar
        # -------------------------------
        cbar_ax = fig.add_axes([0.78, 0.25, 0.02, 0.5])  # Vertical colorbar area.
        cbar = plt.colorbar(im, cax=cbar_ax)
        cbar.set_label("Flow Speed (m/s)", fontsize=10)
        cbar.set_ticks(np.arange(vmin, vmax + 0.5, 0.5))
        cbar.ax.tick_params(labelsize=9)

        # -------------------------------
        # Legend (right of colorbar)
        # -------------------------------
        legend_labels = [f"r={r}, theta={theta} deg" for r, theta in start_points]
        legend_ax = fig.add_axes([0.82, 0.25, 0.16, 0.5])  # Separate legend area.
        legend_ax.axis("off")
        legend_ax.legend(
            handles, legend_labels,
            loc="upper right", frameon=False, fontsize=9
        )

        # -------------------------------
        # Formatting
        # -------------------------------
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlabel("X (m)", fontsize=11)
        ax.set_ylabel("Y (m)", fontsize=11)
        ax.grid(True, linestyle='--', alpha=0.3)

        # -------------------------------
        # Save
        # -------------------------------
        os.makedirs(self.video_dir, exist_ok=True)
        save_path = os.path.join(self.video_dir, "hover_task_setup.png")
        plt.savefig(save_path, bbox_inches='tight', dpi=200)
        plt.close(fig)
        print(f"Hover task setup map saved to {save_path}")


    def save_flow_field_map(self):
        """
        Save a simplified static map of the flow field:
        - Display flow field heatmap + quiver arrows
        - Include obstacles
        - No start or target regions
        """
        fig, ax = plt.subplots(figsize=(16, 9))

        # -------------------------------
        # Flow field (heatmap + quiver)
        # -------------------------------
        flow_x = self.u_flow
        flow_y = self.v_flow
        speed_field = np.sqrt(flow_x**2 + flow_y**2)

        x = np.linspace(0, self.x_range, flow_x.shape[0])
        y = np.linspace(0, self.y_range, flow_y.shape[1])
        X, Y = np.meshgrid(x, y)

        # Fixed color range
        vmin, vmax = 0.0, 2.5
        cmap = mcolors.LinearSegmentedColormap.from_list("red_white_blue", ["blue", "white", "red"])
        norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

        # Clip speed_field
        speed_clipped = np.clip(speed_field.T, vmin, vmax)

        # Heatmap
        im = ax.pcolormesh(
            X, Y, speed_clipped,
            cmap=cmap, norm=norm,
            shading='auto', alpha=0.6, zorder=1
        )

        # Colorbar
        cbar = plt.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
        cbar.set_label("Flow Speed (m/s)", fontsize=12)
        tick_interval = 0.25
        ticks = np.arange(vmin, vmax + tick_interval, tick_interval)
        cbar.set_ticks(ticks)
        cbar.ax.tick_params(labelsize=10)

        # -------------------------------
        # Quiver arrows (sampled for clarity)
        # -------------------------------
        desired_num_arrows_x, desired_num_arrows_y = 32, 12
        sample_rate_x = max(1, flow_x.shape[0] // desired_num_arrows_x)
        sample_rate_y = max(1, flow_y.shape[1] // desired_num_arrows_y)

        x_sample = x[::sample_rate_x]
        y_sample = y[::sample_rate_y]
        X_sample, Y_sample = np.meshgrid(x_sample, y_sample)

        sampled_flow_x = flow_x[::sample_rate_x, ::sample_rate_y]
        sampled_flow_y = flow_y[::sample_rate_x, ::sample_rate_y]
        magnitude = np.sqrt(sampled_flow_x**2 + sampled_flow_y**2)
        magnitude[magnitude == 0] = 1e-6

        ax.quiver(
            X_sample, Y_sample,
            sampled_flow_x / magnitude, sampled_flow_y / magnitude,
            color='black', scale=75, width=0.0015,
            headwidth=2.5, headlength=3, alpha=0.9,
            pivot='middle', zorder=3
        )

        # -------------------------------
        # Plot obstacles (if any)
        # -------------------------------
        if hasattr(self, "circles"):
            for circle in self.circles:
                ax.add_patch(plt.Circle(circle["center"], circle["radius"],
                                        color='red', alpha=0.3, zorder=4))

        # -------------------------------
        # Formatting
        # -------------------------------
        ax.set_xlim(0, self.x_range)
        ax.set_ylim(0, self.y_range)
        ax.set_aspect('equal', adjustable='box')
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.set_xlabel("X-axis", fontsize=12)
        ax.set_ylabel("Y-axis", fontsize=12)

        # -------------------------------
        # Save
        # -------------------------------
        os.makedirs(self.video_dir, exist_ok=True)
        save_path = os.path.join(self.video_dir, "flow_field_map.png")
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        plt.close(fig)
        print(f"Flow field map saved to {save_path}")


BenchmarkNavigationEnv = foil_env
