import numpy as np
from numpy import *
from scipy.linalg import solve_continuous_are


class heading_controller(object):
    def __init__(self, sample_time, factor=None, speed_adaption=.3, max_controll=10):
        self.sample_time = sample_time
        self.speed_adaption = speed_adaption
        self.factor = 1
        self.max_controll = max_controll

        # controller params:
        self.KP = 10
        self.KI = 3
        self.KD = 15
        # self.KP = 5
        # self.KI = 1
        # self.KD = 30


        # initial values:
        self.summed_error = 0

    def calculate_controller_params(self, yaw_time_constant=None, store=True, Q=None, r=None):
        if yaw_time_constant is None:
            try:
                yaw_time_constant = YAW_TIMECONSTANT
            except:
                raise Exception("Yaw time constant is required.")

        A = array([[0, 1, 0], [0, -1. / yaw_time_constant, 0], [-1, 0, 0]])
        B = array([0, 1, 1])

        if Q is None:
            Q = diag([1E-1, 1, 0.3])
            r = ones((1, 1)) * 30

        P = solve_continuous_are(A, B[:, None], Q, r)
        K = sum(B[None, :] * P, axis=1) / r[0, 0]

        if store:
            self.KP = K[0]
            self.KD = K[1]
            self.KI = -K[2]

        return list(K)

    def controll(self, desired_heading, heading, yaw_rate, speed=1, drift_angle=0):
        heading_error = desired_heading - heading

        while heading_error > pi:
            heading_error -= 2 * pi
        while heading_error < -pi:
            heading_error += 2 * pi

        self.summed_error += self.sample_time * (heading_error - drift_angle)

        # if speed < self.speed_adaption:
        #     speed = self.speed_adaption
        # factor2 = -1. / self.factor / speed ** 2
        factor2 = 1

        rudder_angle_acceleration = factor2 * (self.KP * heading_error + self.KI * self.summed_error - self.KD * yaw_rate)

        if abs(rudder_angle_acceleration) > self.max_controll:
            rudder_angle_acceleration = sign(rudder_angle_acceleration) * self.max_controll
            self.summed_error = (rudder_angle_acceleration / factor2 - (self.KP * heading_error - self.KD * yaw_rate)) / self.KI

        return rudder_angle_acceleration

class PointController(object):
    def __init__(
        self,
        sample_time,
        max_acc=15.0,
        max_yaw_acc=5.0,
        limit_mode="component",
        fixed_heading=None,
        heading_mode=None,
    ):
        """
        # English-only repository note.
        # English-only repository note.
        # English-only repository note.
        # English-only repository note.
        # English-only repository note.
        # English-only repository note.
        :param heading_mode:
            # English-only repository note.
            # English-only repository note.
            # English-only repository note.
        """
        self.sample_time = sample_time
        self.max_acc = max_acc
        self.max_yaw_acc = max_yaw_acc
        self.limit_mode = limit_mode
        self.fixed_heading = fixed_heading
        if heading_mode is None:
            heading_mode = "fixed" if fixed_heading is not None else "target_direction"
        self.heading_mode = heading_mode

        self.KP_pos = 2.0
        self.KI_pos = 0.05
        self.KD_pos = 0.8

        self.KP_yaw = 15.0
        self.KI_yaw = 0.1
        self.KD_yaw = 2.0

        self.sum_error_pos = np.zeros(2)
        self.sum_error_yaw = 0.0

    def _wrap_angle(self, angle):
        while angle > np.pi:
            angle -= 2 * np.pi
        while angle < -np.pi:
            angle += 2 * np.pi
        return angle

    def _resolve_desired_heading(self, pos_error, acc_cmd, agent_heading, agent_vel):
        if self.heading_mode == "fixed":
            if self.fixed_heading is None:
                raise ValueError("heading_mode='fixed' requires fixed_heading to be set.")
            return float(self.fixed_heading)

        if self.heading_mode == "target_direction":
            return float(np.arctan2(pos_error[1], pos_error[0]))

        if self.heading_mode == "motion_direction":
            if np.linalg.norm(acc_cmd) > 1e-6:
                return float(np.arctan2(acc_cmd[1], acc_cmd[0]))
            if np.linalg.norm(agent_vel) > 1e-6:
                return float(np.arctan2(agent_vel[1], agent_vel[0]))
            if np.linalg.norm(pos_error) > 1e-6:
                return float(np.arctan2(pos_error[1], pos_error[0]))
            return float(agent_heading)

        raise ValueError(f"Unsupported heading_mode: {self.heading_mode}")

    def _control_from_relative_error(self, pos_error, agent_heading, agent_vel, yaw_rate):
        pos_error = np.asarray(pos_error, dtype=np.float32).reshape(2)
        agent_vel = np.asarray(agent_vel, dtype=np.float32).reshape(2)
        agent_heading = float(agent_heading)
        yaw_rate = float(yaw_rate)

        self.sum_error_pos += pos_error * self.sample_time
        self.sum_error_pos = np.clip(self.sum_error_pos, -5.0, 5.0)

        acc_cmd = (
            self.KP_pos * pos_error
            + self.KI_pos * self.sum_error_pos
            - self.KD_pos * agent_vel
        )

        if self.limit_mode == "component":
            acc_cmd = np.clip(acc_cmd, -self.max_acc, self.max_acc)
        elif self.limit_mode == "norm":
            acc_norm = np.linalg.norm(acc_cmd)
            if acc_norm > self.max_acc:
                acc_cmd = acc_cmd / acc_norm * self.max_acc

        desired_heading = self._resolve_desired_heading(
            pos_error=pos_error,
            acc_cmd=acc_cmd,
            agent_heading=agent_heading,
            agent_vel=agent_vel,
        )

        heading_error = self._wrap_angle(desired_heading - agent_heading)

        self.sum_error_yaw += heading_error * self.sample_time
        self.sum_error_yaw = np.clip(self.sum_error_yaw, -2.0, 2.0)

        yaw_acc_cmd = (
            self.KP_yaw * heading_error
            + self.KI_yaw * self.sum_error_yaw
            - self.KD_yaw * yaw_rate
        )

        yaw_acc_cmd = np.clip(yaw_acc_cmd, -self.max_yaw_acc, self.max_yaw_acc)

        return np.array([acc_cmd[0], acc_cmd[1], yaw_acc_cmd])

    def control(self, target_pos, agent_pos, agent_heading, agent_vel, yaw_rate):
        target_pos = np.asarray(target_pos, dtype=np.float32).reshape(2)
        agent_pos = np.asarray(agent_pos, dtype=np.float32).reshape(2)
        pos_error = target_pos - agent_pos  # [dx, dy]
        return self._control_from_relative_error(
            pos_error=pos_error,
            agent_heading=agent_heading,
            agent_vel=agent_vel,
            yaw_rate=yaw_rate,
        )

    def control_from_low_state(self, low_state):
        """
        Consume the same 6D observation used by the low-level controller:
        [vel_x, vel_y, vel_angle, rel_x, rel_y, angle]
        """
        low_state = np.asarray(low_state, dtype=np.float32).reshape(-1)
        if low_state.shape[0] < 6:
            raise ValueError(
                f"Expected low_state with at least 6 values, got shape {low_state.shape}"
            )

        agent_vel = low_state[0:2]
        yaw_rate = low_state[2]
        pos_error = low_state[3:5]
        agent_heading = low_state[5]

        return self._control_from_relative_error(
            pos_error=pos_error,
            agent_heading=agent_heading,
            agent_vel=agent_vel,
            yaw_rate=yaw_rate,
        )


class LowLevelState6PIDController(object):
    def __init__(
        self,
        sample_time,
        desired_speed=6.0,
        max_acc=15.0,
        max_yaw_acc=5.0,
        limit_mode="component",
        align_heading=False,
        stabilize_heading=True,
        yaw_tracking_mode="heading_reference",
    ):
        """
        Low-level PID that consumes the same 6D observation as the RL low-level policy:
        [vel_x, vel_y, yaw_rate, rel_x_to_target, rel_y_to_target, heading]
        and outputs 3D control [u_cmd, v_cmd, yaw_cmd].
        """
        self.sample_time = float(sample_time)
        self.desired_speed = float(desired_speed)
        self.max_acc = float(max_acc)
        self.max_yaw_acc = float(max_yaw_acc)
        self.limit_mode = limit_mode
        self.align_heading = align_heading
        self.stabilize_heading = stabilize_heading
        self.yaw_tracking_mode = yaw_tracking_mode

        self.KP_vel = 2.2
        self.KI_vel = 0.05
        self.KD_vel = 0.35

        self.KP_yaw = 18.0
        self.KI_yaw = 0.02
        self.KD_yaw = 7.0
        self.max_heading_rate = 0.25
        self.heading_follow_gain = 0.18
        self.heading_error_integral_limit = 1.5
        self.spin_rate_deadband = 0.02
        self.min_speed_for_direction = 1e-3

        self.reset()

    def get_config(self):
        return {
            "desired_speed": float(self.desired_speed),
            "sample_time": float(self.sample_time),
            "max_acc": float(self.max_acc),
            "max_yaw_acc": float(self.max_yaw_acc),
            "limit_mode": self.limit_mode,
            "align_heading": bool(self.align_heading),
            "stabilize_heading": bool(self.stabilize_heading),
            "yaw_tracking_mode": self.yaw_tracking_mode,
            "kp_vel": float(self.KP_vel),
            "ki_vel": float(self.KI_vel),
            "kd_vel": float(self.KD_vel),
            "kp_yaw": float(self.KP_yaw),
            "ki_yaw": float(self.KI_yaw),
            "kd_yaw": float(self.KD_yaw),
            "max_heading_rate": float(self.max_heading_rate),
            "heading_follow_gain": float(self.heading_follow_gain),
            "heading_error_integral_limit": float(self.heading_error_integral_limit),
            "spin_rate_deadband": float(self.spin_rate_deadband),
            "min_speed_for_direction": float(self.min_speed_for_direction),
        }

    def reset(self):
        self.sum_error_vel = np.zeros(2, dtype=np.float32)
        self.prev_vel_error = np.zeros(2, dtype=np.float32)
        self.sum_error_yaw = 0.0
        self.heading_reference = None

    def _wrap_angle(self, angle):
        while angle > np.pi:
            angle -= 2 * np.pi
        while angle < -np.pi:
            angle += 2 * np.pi
        return angle

    def _clip_planar_command(self, planar_cmd):
        planar_cmd = np.asarray(planar_cmd, dtype=np.float32)
        if self.limit_mode == "component":
            return np.clip(planar_cmd, -self.max_acc, self.max_acc)
        if self.limit_mode == "norm":
            planar_norm = np.linalg.norm(planar_cmd)
            if planar_norm > self.max_acc and planar_norm > 1e-8:
                return planar_cmd / planar_norm * self.max_acc
            return planar_cmd
        raise ValueError(f"Unsupported limit_mode: {self.limit_mode}")

    def _resolve_direction_angle(self, desired_direction):
        direction = np.asarray(desired_direction, dtype=np.float32).reshape(-1)
        if direction.size == 1:
            return float(direction[0])
        if direction.size < 2:
            raise ValueError("desired_direction must be an angle or a 2D direction vector.")

        direction_norm = np.linalg.norm(direction[:2])
        if direction_norm < 1e-8:
            raise ValueError("desired_direction vector norm is too small.")
        return float(np.arctan2(direction[1], direction[0]))

    def _world_to_body(self, planar_cmd_world, agent_heading):
        planar_cmd_world = np.asarray(planar_cmd_world, dtype=np.float32).reshape(2)
        cos_h = float(np.cos(agent_heading))
        sin_h = float(np.sin(agent_heading))
        return np.array(
            [
                planar_cmd_world[0] * cos_h + planar_cmd_world[1] * sin_h,
                -planar_cmd_world[0] * sin_h + planar_cmd_world[1] * cos_h,
            ],
            dtype=np.float32,
        )

    def _resolve_velocity_direction(self, agent_heading, agent_vel):
        agent_vel = np.asarray(agent_vel, dtype=np.float32).reshape(2)
        speed = float(np.linalg.norm(agent_vel))
        if speed > self.min_speed_for_direction:
            return float(np.arctan2(agent_vel[1], agent_vel[0]))
        return float(agent_heading)

    def _update_heading_reference(self, agent_heading, direction_angle, target_speed):
        agent_heading = float(agent_heading)
        direction_angle = float(direction_angle)

        if self.heading_reference is None:
            self.heading_reference = agent_heading

        if not self.stabilize_heading:
            if self.align_heading:
                return direction_angle
            return agent_heading

        if self.align_heading and target_speed > 1e-3:
            direction_error = self._wrap_angle(direction_angle - self.heading_reference)
            max_heading_step = self.max_heading_rate * self.sample_time
            heading_step = np.clip(
                self.heading_follow_gain * direction_error,
                -max_heading_step,
                max_heading_step,
            )
            self.heading_reference = self._wrap_angle(self.heading_reference + heading_step)

        return float(self.heading_reference)

    def _control_from_direction(self, desired_direction, agent_heading, agent_vel, yaw_rate, desired_speed=None):
        direction_angle = self._resolve_direction_angle(desired_direction)
        target_speed = self.desired_speed if desired_speed is None else float(desired_speed)
        target_speed = max(0.0, target_speed)

        desired_velocity = target_speed * np.array(
            [np.cos(direction_angle), np.sin(direction_angle)],
            dtype=np.float32,
        )
        agent_vel = np.asarray(agent_vel, dtype=np.float32).reshape(2)
        vel_error = desired_velocity - agent_vel

        self.sum_error_vel += vel_error * self.sample_time
        self.sum_error_vel = np.clip(self.sum_error_vel, -8.0, 8.0)

        vel_error_rate = (vel_error - self.prev_vel_error) / max(self.sample_time, 1e-6)
        self.prev_vel_error = vel_error.copy()

        planar_cmd_world = (
            self.KP_vel * vel_error
            + self.KI_vel * self.sum_error_vel
            + self.KD_vel * vel_error_rate
        )
        planar_cmd = self._world_to_body(planar_cmd_world, agent_heading)
        planar_cmd = self._clip_planar_command(planar_cmd)

        if self.yaw_tracking_mode == "velocity_direction":
            current_direction_angle = self._resolve_velocity_direction(agent_heading, agent_vel)
            heading_error = self._wrap_angle(direction_angle - current_direction_angle)
        elif self.yaw_tracking_mode == "heading_reference":
            desired_heading = self._update_heading_reference(
                agent_heading=agent_heading,
                direction_angle=direction_angle,
                target_speed=target_speed,
            )
            heading_error = self._wrap_angle(desired_heading - float(agent_heading))
        else:
            raise ValueError(f"Unsupported yaw_tracking_mode: {self.yaw_tracking_mode}")

        yaw_rate = float(yaw_rate)
        if abs(yaw_rate) < self.spin_rate_deadband:
            yaw_rate = 0.0

        # Only integrate small heading errors; large errors and strong spin should be damped first.
        if abs(heading_error) < 0.35 and abs(yaw_rate) < 0.6:
            self.sum_error_yaw += heading_error * self.sample_time
            self.sum_error_yaw = float(
                np.clip(
                    self.sum_error_yaw,
                    -self.heading_error_integral_limit,
                    self.heading_error_integral_limit,
                )
            )
        else:
            self.sum_error_yaw *= 0.8

        yaw_acc_cmd = (
            self.KP_yaw * heading_error
            + self.KI_yaw * self.sum_error_yaw
            - self.KD_yaw * yaw_rate
        )
        yaw_acc_cmd = float(np.clip(yaw_acc_cmd, -self.max_yaw_acc, self.max_yaw_acc))

        return np.array([planar_cmd[0], planar_cmd[1], yaw_acc_cmd], dtype=np.float32)

    def control_from_low_state(self, low_state, desired_direction=None, desired_speed=None):
        """
        # English-only repository note.
        [vel_x, vel_y, yaw_rate, rel_x_to_target, rel_y_to_target, heading]
        """
        low_state = np.asarray(low_state, dtype=np.float32).reshape(-1)
        if low_state.size < 6:
            raise ValueError("low_state must contain at least 6 values.")

        agent_vel = low_state[:2]
        yaw_rate = float(low_state[2])
        rel_target = low_state[3:5]
        agent_heading = float(low_state[5])

        distance = float(np.linalg.norm(rel_target))
        if desired_direction is None:
            if distance > 1e-8:
                desired_direction = float(np.arctan2(rel_target[1], rel_target[0]))
            else:
                desired_direction = agent_heading

        if desired_speed is None:
            desired_speed = min(self.desired_speed, distance)

        return self._control_from_direction(
            desired_direction=desired_direction,
            agent_heading=agent_heading,
            agent_vel=agent_vel,
            yaw_rate=yaw_rate,
            desired_speed=desired_speed,
        )


# Backward-compatible alias for earlier code paths.
DirectionPIDController = LowLevelState6PIDController
