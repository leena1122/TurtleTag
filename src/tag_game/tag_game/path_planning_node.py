#!/usr/bin/env python3
"""TurtleTag V7.0: wheel- and boundary-constrained predictive pursuit/evasion planner.

Drop-in replacement for tag_game/path_planning_node.py. Publishes ONLY
nav_msgs/Path on /<bot_name>/plan, in odom coordinates. Each waypoint has
an absolute arrival time and represents the point-offset controller's
controlled point (not the axle center). No Twist or hardware commands here.

Algorithm: deterministic two-stage sampled unicycle trajectories, nominal
closed-loop tracking simulation, hard geometric constraints, bounded opponent
prediction, multi-hypothesis role scoring, terminal arrival-time grid.
The model and margins are not a certified physical safety guarantee.

Development assistance: ChatGPT. Review/adapt before assessed submission.
"""

import math
import time
from dataclasses import dataclass
from itertools import product

import numpy as np

from tag_game.common import can_move
from tag_game.pose_velocity import PoseVelocity
from tag_game.motion_model import (
    V_MAX, W_MAX, WHEEL_MAX, WHEEL_SEPARATION, OFFSET, K1, K2,
    TURN_ANGLE, K_TURN, TAG_RADIUS, OPPONENT_CLEARANCE,
    ARENA_WIDTH, ARENA_LENGTH, START_X, START_Y, START_YAW,
    FOOTPRINT_RADIUS, BOUNDARY_BUFFER, HARD_WALL_MARGIN, TF_TIMEOUT,
    limit_twist, wheel_demand, tracking_command, limited_tracking, ramp_twist, advance_unicycle,
    stopping_reserve, NOMINAL_ACCEL, NOMINAL_ANGULAR_ACCEL, BRAKING_LATENCY,
    INNER_WHEEL_MIN, motor_safe_twist, walls, wall_floor, arc_wall_min, wall_command_ok,
)

# Permit importing the pure planning functions on a laptop without ROS2.
try:
    import rclpy
except ModuleNotFoundError as exc:
    if exc.name != 'rclpy':
        raise
    rclpy = None
    Node = object
if rclpy is not None:
    from rclpy.node import Node
    from rclpy.duration import Duration
    from rclpy.time import Time
    import tf2_ros
    from rclpy.qos import QoSProfile, DurabilityPolicy, qos_profile_sensor_data
    from geometry_msgs.msg import PointStamped, PoseStamped, Twist
    from nav_msgs.msg import Odometry, Path
    from std_msgs.msg import String


# Match the current sense_opponent.py. Arena origin is a physical corner.
ROBOT_START_X = START_X
ROBOT_START_Y = START_Y
ROBOT_START_YAW = START_YAW
PLANNING_RATE = 10.0
SENSOR_TIMEOUT = 0.75


@dataclass(frozen=True)
class PlannerConfig:
    arena_width: float = ARENA_WIDTH
    arena_length: float = ARENA_LENGTH
    # Provisional circular envelope, plus localization/braking/tracking reserve.
    footprint_radius: float = FOOTPRINT_RADIUS
    boundary_buffer: float = BOUNDARY_BUFFER
    hard_wall_margin: float = HARD_WALL_MARGIN
    recovery_enabled: bool = True
    # Match the shared V7 actuator configuration, not motor commands.
    offset: float = OFFSET
    tracking_k1: float = K1
    tracking_k2: float = K2
    actuator_v_max: float = V_MAX
    actuator_w_max: float = W_MAX
    wheel_separation: float = WHEEL_SEPARATION
    wheel_max: float = WHEEL_MAX
    turn_in_place_angle: float = TURN_ANGLE
    k_turn: float = K_TURN
    # Nominal planning envelope (below actuator limits).
    nominal_v_max: float = 0.9 * V_MAX
    nominal_w_max: float = 0.8 * W_MAX
    nominal_accel: float = NOMINAL_ACCEL
    nominal_angular_accel: float = NOMINAL_ANGULAR_ACCEL
    terminal_brake_time: float = 0.50
    braking_latency: float = BRAKING_LATENCY
    inner_wheel_min: float = INNER_WHEEL_MIN
    opponent_speed_max: float = 0.22
    velocity_alpha: float = 0.30
    tag_radius: float = TAG_RADIUS
    # Distance from our center to a measured LiDAR surface, not center-center.
    opponent_clearance: float = OPPONENT_CLEARANCE
    horizon: float = 3.0
    waypoint_dt: float = 0.10
    tracking_dt: float = 0.05
    grid_resolution: float = 0.10
    strategic_horizon: float = 3.5
    max_tracking_error: float = 0.08
    prediction_enabled: bool = True
    strategic_enabled: bool = True

    @property
    def center_margin(self):
        return self.footprint_radius + self.boundary_buffer

    @property
    def reference_margin(self):
        # Any center within offset distance of this reference is inside
        # the center envelope, independent of heading (ideal tracking).
        return self.center_margin + self.offset

    @property
    def half_sep(self):
        return self.wheel_separation / 2.0

    @property
    def stamp_lead(self):
        # A small lead avoids the actuator's zero-feedforward t<=t0 branch
        # on every replan when timers happen to align.
        return min(0.001, 0.25 * self.tracking_dt)

    @property
    def size(self):
        return np.array([self.arena_width, self.arena_length], dtype=float)

    def validate(self):
        for name, value in vars(self).items():
            if isinstance(value, bool) or (name == "inner_wheel_min" and value == 0.):
                continue
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f'{name} must be finite and positive')
        if self.inner_wheel_min >= self.wheel_max/2:
            raise ValueError("inner_wheel_min must be below half wheel_max")
        if self.offset >= self.footprint_radius:
            raise ValueError('offset must be smaller than footprint_radius')
        if not self.footprint_radius <= self.hard_wall_margin <= self.center_margin:
            raise ValueError('hard_wall_margin must lie between footprint and center margins')
        if self.terminal_brake_time >= self.horizon or self.terminal_brake_time < max(self.actuator_v_max/self.nominal_accel, self.actuator_w_max/self.nominal_angular_accel):
            raise ValueError('terminal brake time must allow modeled stopping within horizon')
        if self.center_margin >= min(self.size) / 2.0:
            raise ValueError('Boundary margin leaves no planning area')
        if not 0.0 < self.velocity_alpha <= 1.0:
            raise ValueError('velocity_alpha must be in (0, 1]')
        if self.wheel_max > 0.22 or self.actuator_v_max > 0.22 or self.actuator_w_max > 2.84:
            raise ValueError('configured limits exceed Burger design envelope')
        if self.nominal_v_max > self.actuator_v_max or self.nominal_w_max > self.actuator_w_max:
            raise ValueError('Nominal planning limits must not exceed actuator limits')
        if self.opponent_clearance >= self.tag_radius:
            raise ValueError('opponent_clearance must be below tag_radius; calibrate range definitions')
        if not math.isclose(self.horizon / self.waypoint_dt,
                            round(self.horizon / self.waypoint_dt), abs_tol=1e-8):
            raise ValueError('horizon must be an integer multiple of waypoint_dt')
        if not math.isclose(self.waypoint_dt / self.tracking_dt,
                            round(self.waypoint_dt / self.tracking_dt), abs_tol=1e-8):
            raise ValueError('waypoint_dt must be an integer multiple of tracking_dt')
        if self.horizon < 4.0 * self.waypoint_dt or self.horizon > 6.0:
            raise ValueError('Use at least 4 waypoints and horizon <= 6 s')
        if self.tracking_dt > 0.05 or self.horizon / self.tracking_dt > 200:
            raise ValueError('tracking_dt <= 0.05 s and at most 200 tracking steps required')
        if self.grid_resolution < 0.05:
            raise ValueError('grid_resolution < 0.05 is not supported for real-time use')
        if np.prod(np.ceil(self.size / self.grid_resolution)) > 2500:
            raise ValueError('Strategic grid is too large')


def wrap_angle(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def arena_to_odom(x, y, start_x, start_y, start_yaw):
    """Inverse of Sam's arena transform; accepts scalar or NumPy arrays."""
    dx, dy = x - start_x, y - start_y
    c, s = math.cos(start_yaw), math.sin(start_yaw)
    return c * dx + s * dy, -s * dx + c * dy


def odom_to_arena(x, y, start_x, start_y, start_yaw):
    c, s = math.cos(start_yaw), math.sin(start_yaw)
    return start_x + c * x - s * y, start_y + s * x + c * y


def movement_allowed(state, role):
    return can_move(state, role)


def wall_clearance(points, size):
    """Signed distance to closest wall for points with last dimension 2."""
    return np.minimum(points, size - points).min(axis=-1)


def point_offset(poses, offset):
    return poses[..., :2] + offset * np.stack(
        (np.cos(poses[..., 2]), np.sin(poses[..., 2])), axis=-1)


class OpponentTracker:
    """Timestamp-based velocity estimate from Sam's surface-point detections."""

    def __init__(self, config):
        self.cfg = config
        self.reset()

    def reset(self):
        self.position = None
        self.stamp = None
        self.velocity = np.zeros(2)
        self.updates = 0

    def update(self, position, stamp):
        p = np.asarray(position, dtype=float)
        if (p.shape != (2,) or not np.all(np.isfinite(p))
                or not math.isfinite(stamp)
                or np.any(p < 0.0) or np.any(p > self.cfg.size)):
            self.reset()
            return False
        if self.stamp is not None:
            dt = stamp - self.stamp
            if dt <= 0.0:
                return False  # duplicate/out-of-order cannot refresh estimate
            if dt < 0.015:
                return False
            displacement = p - self.position
            # A large jump is likely a different LiDAR return. Accept the new
            # position, but do not extrapolate a fictitious high velocity.
            if dt > 0.75 or np.linalg.norm(displacement) > 0.12 + 2.0 * self.cfg.opponent_speed_max * dt:
                self.velocity[:] = 0.0
                self.updates = 0
            else:
                raw = displacement / dt
                speed = np.linalg.norm(raw)
                if speed > self.cfg.opponent_speed_max:
                    raw *= self.cfg.opponent_speed_max / speed
                a = self.cfg.velocity_alpha
                self.velocity = (1.0 - a) * self.velocity + a * raw
                self.updates += 1
        self.position = p.copy()
        self.stamp = stamp
        return True

    def estimate(self, now):
        if self.position is None:
            return None
        # Require two valid differences before using a velocity prediction.
        velocity = (self.velocity.copy() if self.updates >= 2
                    and self.cfg.prediction_enabled else np.zeros(2))
        age = max(0.0, min(0.25, now - self.stamp))
        position = np.clip(self.position + age * velocity, 0.0, self.cfg.size)
        return position, velocity


@dataclass
class PlanResult:
    times: np.ndarray
    centers: np.ndarray       # nominal SE(2) trajectory in arena
    references: np.ndarray    # offset-point trajectory to publish
    tracked: np.ndarray       # simulated closed-loop SE(2) in arena
    score: float
    feasible_count: int
    candidate_count: int
    nominal_min_distance: float
    worst_min_distance: float
    predicted_capture_time: float


class PursuitEvasionPlanner:
    """Pure numerical planner. Does not publish or command actuators."""

    def __init__(self, config=None):
        self.cfg = config or PlannerConfig()
        self.cfg.validate()
        c = self.cfg
        self.times = np.linspace(0.0, c.horizon,
                                 int(round(c.horizon / c.waypoint_dt)) + 1)
        self.model_times = np.linspace(0.0, c.horizon,
                                       int(round(c.horizon / c.tracking_dt)) + 1)
        self.substeps = int(round(c.waypoint_dt / c.tracking_dt))
        # 15 distinct feasible primitives: 5 stationary/pivot commands, plus
        # 5 curvature-aware arcs at each of 2 forward speeds. Unlike sampling
        # an independent v/w rectangle then clipping, this retains arc diversity.
        fractions = np.array([-1.,-.5,0.,.5,1.])
        rows = [(0., float(w)) for w in fractions*c.nominal_w_max]
        for v in (0.55*c.nominal_v_max,c.nominal_v_max):
            v = min(v,c.wheel_max)
            w_bound = max(0.,min(c.nominal_w_max,(c.wheel_max-v)/c.half_sep,
                                (v-c.inner_wheel_min)/c.half_sep))
            rows.extend((v,float(w)) for w in fractions*w_bound)
        primitives = np.array(rows,dtype=float)
        primitives[:,0], primitives[:,1] = motor_safe_twist(
            primitives[:,0],primitives[:,1],c.nominal_v_max,c.nominal_w_max,
            c.half_sep,c.wheel_max,c.inner_wheel_min)
        # At unusually low speed settings identical primitives add no value.
        primitives = np.unique(primitives,axis=0)
        n = len(primitives)
        stages = np.array(list(product(range(n), range(n))), dtype=int)
        self.first = np.tile(primitives[stages[:, 0]], (2, 1))
        self.second = np.tile(primitives[stages[:, 1]], (2, 1))
        self.switch_step = np.repeat(
            [max(1, round(len(self.times[1:]) / 3)),
             min(len(self.times[1:]) - 1, round(2 * len(self.times[1:]) / 3))],
            n * n)
        # Grid for strategic scoring, not a command or collision map.
        m = c.center_margin
        gx = np.linspace(m, c.arena_width - m,
                         max(2, int(math.ceil((c.arena_width - 2*m) / c.grid_resolution)) + 1))
        gy = np.linspace(m, c.arena_length - m,
                         max(2, int(math.ceil((c.arena_length - 2*m) / c.grid_resolution)) + 1))
        self.grid = np.stack(np.meshgrid(gx, gy), axis=-1).reshape(-1, 2)
        self.last_rejection = ''
        self.escape_goal = None
        self.escape_role = None
        self.previous_pose = None
        self.previous_controls = None

    def reset_strategy(self):
        self.escape_goal = None
        self.escape_role = None
        self.previous_pose = None
        self.previous_controls = None

    def _rollout(self, pose, measured_v, measured_w, return_controls=False, opponent=None, velocity=None, route_goal=None, warm_shift=1):
        c = self.cfg
        # Add heading-feedback candidates, including both tangent directions,
        # inward/corner diagonals, and pursuit/escape-relative bearings.
        headings = np.linspace(-np.pi,np.pi,16,endpoint=False)
        if opponent is not None:
            d = opponent-pose[:2]
            intercept = np.clip(opponent+velocity*1.2,0.,c.size)-pose[:2]
            headings = np.r_[headings, np.arctan2(d[1],d[0]),
                             np.arctan2(-d[1],-d[0]), np.arctan2(intercept[1],intercept[0])]
        if route_goal is not None:
            d = route_goal-pose[:2]
            headings = np.r_[headings,np.arctan2(d[1],d[0])]
        guided = len(headings)
        first = np.vstack((self.first,np.zeros((guided,2))))
        second = np.vstack((self.second,np.zeros((guided,2))))
        switch = np.r_[self.switch_step,np.zeros(guided)]
        # Warm-start from the previous selected nominal controls, shifted in time.
        warm = self.previous_controls
        if warm is not None:
            first = np.vstack((np.zeros((1,2)),first))
            second = np.vstack((np.zeros((1,2)),second))
            switch = np.r_[0,switch]
        n = len(first)
        centers = np.empty((n, len(self.times), 3))
        centers[:, 0, :] = pose
        # Actual feasible motion can initially exceed the deliberately lower
        # nominal limits. Preserve it, then ramp toward the nominal envelope.
        v = np.full(n, max(0., measured_v))
        w = np.full(n, measured_w)
        v, w = limit_twist(v, w, c.actuator_v_max, c.actuator_w_max, c.half_sep, c.wheel_max)
        controls = np.empty((n, len(self.times), 2))
        controls[:,0,0], controls[:,0,1] = v, w
        smooth = np.zeros(n)
        effort = np.zeros(n)
        for k in range(len(self.times) - 1):
            u = np.where((k < switch)[:, None], first, second)
            error = wrap_angle(headings-centers[-guided:,k,2])
            # At 180 degrees always choose a deterministic turn direction.
            error = np.where(np.abs(np.abs(error)-np.pi)<1e-8,np.pi,error)
            # Curved movement for moderate errors, pivot only for large errors.
            u[-guided:,0] = c.nominal_v_max*np.clip(np.cos(error),0.,1.)**1.5
            u[-guided:,1] = np.clip(3.0*error,-c.nominal_w_max,c.nominal_w_max)
            u[-guided:,0],u[-guided:,1] = motor_safe_twist(
                u[-guided:,0],u[-guided:,1],c.nominal_v_max,c.nominal_w_max,
                c.half_sep,c.wheel_max,c.inner_wheel_min)
            if warm is not None:
                u[0] = warm[min(k+1+warm_shift,len(warm)-1)]
            if k >= len(self.times)-1-int(math.ceil(c.terminal_brake_time/c.waypoint_dt-1e-9)):
                u = np.zeros_like(u)
            new_v, new_w = ramp_twist(v, w, u[:,0], u[:,1], c.nominal_accel,
                                      c.nominal_angular_accel, c.waypoint_dt)
            controls[:,k+1,0], controls[:,k+1,1] = new_v, new_w
            smooth += np.abs(new_v-v)/c.nominal_v_max + np.abs(new_w-w)/c.nominal_w_max
            effort += np.abs(new_w)/c.nominal_w_max
            centers[:, k+1] = advance_unicycle(centers[:, k],
                                                0.5*(v+new_v), 0.5*(w+new_w), c.waypoint_dt)
            v, w = new_v, new_w
        result = (centers, smooth, effort / (len(self.times)-1))
        return (*result, controls) if return_controls else result

    def _simulate_tracking(self, pose, references, frame_yaw=0.0, return_controls=False, initial_cmd=(0.,0.)):
        """Simulate the shared V7 actuator with the same pivot and wheel limits.

        Timer phase, delay, slip and physical acceleration remain approximations.
        """
        c = self.cfg
        n = len(references)
        states = np.empty((n, len(self.model_times), 3))
        states[:, 0] = pose
        min_v = np.zeros(n)
        commands = np.empty((n, len(self.model_times)-1, 2))
        max_error = np.zeros(n)
        # The actual controller applies its Cartesian gains in odom. Rotate
        # the gain matrix into arena coordinates (important if k1 != k2).
        ca, sa = math.cos(frame_yaw), math.sin(frame_yaw)
        rot = np.array([[ca, -sa], [sa, ca]])
        gain = rot @ np.diag([c.tracking_k1, c.tracking_k2]) @ rot.T
        pv,pw = initial_cmd
        for j in range(len(self.model_times)-1):
            k = j // self.substeps
            frac = ((j % self.substeps)*c.tracking_dt + c.stamp_lead)/c.waypoint_dt
            delta = references[:, k+1] - references[:, k]
            desired = references[:, k] + frac * delta
            ff = delta / c.waypoint_dt
            actual = point_offset(states[:, j], c.offset)
            error = desired - actual
            max_error = np.maximum(max_error, np.linalg.norm(error, axis=1))
            v, w = limited_tracking(states[:,j], desired, ff, gain, c.offset,
                                    c.actuator_v_max, c.actuator_w_max, c.half_sep,
                                    c.wheel_max, c.turn_in_place_angle, c.k_turn, c.inner_wheel_min,
                                    pv,pw,c.nominal_accel,c.nominal_angular_accel,c.tracking_dt)
            pv,pw=v,w
            commands[:,j,0], commands[:,j,1] = v, w
            min_v = np.minimum(min_v, v)
            states[:, j+1] = advance_unicycle(states[:, j], v, w, c.tracking_dt)
        max_error = np.maximum(max_error, np.linalg.norm(
            references[:, -1] - point_offset(states[:, -1], c.offset), axis=1))
        result = (states, min_v, max_error)
        return (*result, commands) if return_controls else result

    def _opponent_hypotheses(self, position, velocity, centers, role, hold):
        """H0 nominal, H1 stop, H2/H3 +/-45 deg, H4 reactive, H5 reverse.

        Opponent heading is unobserved. Reactive adversary is an idealized
        speed-bounded omni-directional stress scenario, not an exact model.
        """
        c = self.cfg
        n, steps = centers.shape[:2]
        if hold or not c.prediction_enabled:
            return np.broadcast_to(position, (n, 1, steps, 2))
        cs = math.sqrt(0.5)
        vx, vy = velocity
        vectors = np.array([velocity, [0., 0.], [cs*(vx-vy), cs*(vx+vy)],
                            [cs*(vx+vy), cs*(-vx+vy)]])
        common = np.clip(position[None, None, :] + vectors[:, None, :] *
                         self.model_times[None, :, None], 0.0, c.size)
        preds = np.empty((n, 6, steps, 2))
        preds[:, :4] = common
        preds[:, 4, 0] = position
        preds[:, 5] = np.clip(position-self.model_times[:,None]*velocity,0.,c.size)
        for k in range(steps-1):
            current = preds[:, 4, k]
            delta = centers[:, k+1, :2] - current
            # Opponent pursues an evader and flees a pursuer.
            if role == 'pursuer':
                delta = -delta
            norms = np.linalg.norm(delta, axis=1, keepdims=True)
            if role == 'evader':
                step = delta * np.minimum(1.0, c.opponent_speed_max*c.tracking_dt / np.maximum(norms, 1e-9))
            else:
                step = delta / np.maximum(norms, 1e-9) * c.opponent_speed_max*c.tracking_dt
            preds[:, 4, k+1] = np.clip(current + step, 0.0, c.size)
        return preds

    def _strategic_cost(self, end, opponents, velocity, role):
        """Approximate terminal time-to-reach grid; lower cost is better.

        Grid destinations are NOT appended to the published trajectory.
        Arrival times ignore acceleration, and opponent time is optimistic
        (omni-directional). This is a heuristic, not a reachability proof.
        """
        c = self.cfg
        if not c.strategic_enabled:
            return np.zeros(len(end))
        delta = self.grid[None, :, :] - end[:, None, :2]
        distance = np.linalg.norm(delta, axis=-1)
        heading = np.abs(wrap_angle(np.arctan2(delta[..., 1], delta[..., 0]) - end[:, None, 2]))
        own_time = distance / c.nominal_v_max + heading / c.nominal_w_max
        opp_dist = np.linalg.norm(self.grid[None, None, :, :] - opponents[:, :, None, :], axis=-1)
        if role == 'evader':
            # Opponent only needs to get within tag radius of the grid cell.
            opp_time = np.maximum(0.0, opp_dist - c.tag_radius).min(axis=1) / c.opponent_speed_max
            advantage = opp_time - own_time
            reachable = (own_time <= c.strategic_horizon) & (distance >= 0.15)
            best = np.max(np.where(reachable, advantage, -10.0), axis=1)
            safe_fraction = np.sum(reachable & (advantage > 0.0), axis=1) / np.maximum(1, reachable.sum(axis=1))
            return -np.clip(best, -3.0, 3.0)/3.0 - safe_fraction
        # Pursuit: favor cutoff cells near the nominal predicted route.
        nominal = opponents[:, 0, :]
        future = np.clip(nominal + velocity, 0.0, c.size)
        route_distance = np.linalg.norm(self.grid[None, :, :] - future[:, None, :], axis=-1)
        capture_distance = np.maximum(0.0, distance - 0.75*c.tag_radius)
        own_to_tag = capture_distance/c.nominal_v_max + np.where(capture_distance > 0, heading/c.nominal_w_max, 0.0)
        opp_time = opp_dist[:, 0] / c.opponent_speed_max
        plausible = (opp_time <= c.strategic_horizon) & (route_distance <= 0.55)
        value = own_to_tag - opp_time + 0.8*route_distance/c.opponent_speed_max
        best = np.min(np.where(plausible, value, 10.0), axis=1)
        return np.clip(best, -3.0, 5.0)/5.0

    def _corner_escape_cost(self, pose, opponent, velocity, tracked):
        """Choose a reachable lateral escape cell when close to two walls.

        A terminal separation-only objective can reward camping in a corner.
        This extra strategic term favors early progress toward a cell that
        opens at least one wall clearance while preserving nominal separation.
        The cell is a scoring target, not a waypoint appended to the plan.
        """
        c = self.cfg
        if not c.strategic_enabled:
            return np.zeros(len(tracked))
        near = np.minimum(pose[:2], c.size-pose[:2])
        strength = np.prod(np.clip((c.center_margin+0.48-near)/0.25, 0., 1.))
        if strength < 1e-6:
            return np.zeros(len(tracked))
        delta = self.grid-pose[:2]
        length = np.linalg.norm(delta,axis=1)
        angle = np.abs(wrap_angle(np.arctan2(delta[:,1],delta[:,0])-pose[2]))
        travel = length/c.nominal_v_max + angle/c.nominal_w_max
        # Must open a route along at least one wall, not deeper into a corner.
        grid_clear = np.minimum(self.grid,c.size-self.grid)
        improvement = np.max(grid_clear-near,axis=1)
        future = np.clip(opponent+velocity*1.0,0.,c.size)
        d = np.linalg.norm(self.grid-future,axis=1)
        mid = pose[:2]+0.5*delta
        mid_d = np.linalg.norm(mid-np.clip(opponent+0.5*velocity,0.,c.size),axis=1)
        ok = ((length>=0.22)&(length<=0.68)&(improvement>=0.18)
              &(travel<=c.strategic_horizon+1.5)
              &(np.minimum(d,mid_d)>=min(c.opponent_clearance,np.linalg.norm(pose[:2]-opponent))))
        if not np.any(ok):
            return np.zeros(len(tracked))
        utility = 1.6*np.minimum(d,mid_d)+0.45*improvement+0.25*grid_clear.min(axis=1)-0.07*travel
        goal = self.grid[int(np.argmax(np.where(ok,utility,-np.inf)))]
        early_index = min(len(self.model_times)-1, int(round(1.0/c.tracking_dt)))
        terminal = np.linalg.norm(tracked[:,-1,:2]-goal,axis=1)
        early = np.linalg.norm(tracked[:,early_index,:2]-goal,axis=1)
        to_goal = goal-tracked[:,1:early_index+1,:2]
        head_error = np.abs(wrap_angle(np.arctan2(to_goal[...,1],to_goal[...,0])-tracked[:,1:early_index+1,2])).mean(axis=1)/math.pi
        return strength*(3.0*terminal+1.6*early+0.9*head_error)

    def _boundary_route(self, pose, opponent, velocity, role):
        """Persistent, role-aware route target near walls, never a motor command.

        Select a route through the interior/tangent grid, rather than clipping
        the flee vector to the wall. Preserve the choice while turning unless
        it is reached, becomes substantially worse, or the role/pose changes.
        The selected path must still pass every rollout constraint.
        """
        c = self.cfg
        if (self.escape_role != role or (self.previous_pose is not None and
                np.linalg.norm(pose[:2]-self.previous_pose)>0.30)):
            self.reset_strategy()
        self.escape_role = role
        self.previous_pose = pose[:2].copy()
        if wall_clearance(pose[:2],c.size)>c.center_margin+0.17:
            self.escape_goal = None
            return None
        # Pursuit uses a clipped *scoring target*, never clipped waypoints.
        if role == 'pursuer':
            target = np.clip(opponent+0.5*velocity,c.hard_wall_margin,c.size-c.hard_wall_margin)
            if np.linalg.norm(target-pose[:2])<0.08:
                return None
            return target
        delta = self.grid-pose[:2]
        length = np.linalg.norm(delta,axis=1)
        angle = np.abs(wrap_angle(np.arctan2(delta[:,1],delta[:,0])-pose[2]))
        travel = length/c.nominal_v_max + angle/c.nominal_w_max
        future = np.clip(opponent+velocity*min(1.0,c.horizon),0.,c.size)
        sep = np.linalg.norm(self.grid-future,axis=1)
        middle = np.linalg.norm(pose[:2]+0.5*delta-opponent,axis=1)
        clear = wall_clearance(self.grid,c.size)
        # Reward reachable tangent/interior routes and fast heading alignment.
        utility = (1.6*np.minimum(sep,middle) + 0.35*sep + 0.65*clear
                   - 0.14*travel - 0.30*angle)
        ok = ((length>=0.22)&(length<=0.65)&(middle>=min(c.opponent_clearance,
              np.linalg.norm(pose[:2]-opponent))-0.01))
        if not np.any(ok):
            self.escape_goal = None
            return None
        idx = int(np.argmax(np.where(ok,utility,-np.inf)))
        if self.escape_goal is not None:
            old = int(np.argmin(np.linalg.norm(self.grid-self.escape_goal,axis=1)))
            if (length[old]>=0.10 and length[old]<=0.75 and
                    middle[old]>=min(c.opponent_clearance,np.linalg.norm(pose[:2]-opponent))-0.01
                    and utility[old]>=utility[idx]-0.45):
                return self.escape_goal
        self.escape_goal = self.grid[idx].copy()
        return self.escape_goal

    def _route_cost(self, pose, goal, tracked, role):
        if goal is None:
            return np.zeros(len(tracked))
        c = self.cfg
        early = min(len(self.model_times)-1,int(round(0.75/c.tracking_dt)))
        end = np.linalg.norm(tracked[:,-1,:2]-goal,axis=1)
        soon = np.linalg.norm(tracked[:,early,:2]-goal,axis=1)
        to_goal = goal-tracked[:,1:early+1,:2]
        err = np.abs(wrap_angle(np.arctan2(to_goal[...,1],to_goal[...,0])-
                                tracked[:,1:early+1,2])).mean(axis=1)/np.pi
        if role == 'pursuer':
            return 0.9*end+0.3*soon+0.35*err
        # Reward initial forward progress as well as terminal progress.
        return 4.0*end+2.4*soon+1.8*err

    def plan(self, pose, opponent_position, opponent_velocity, role,
             measured_v=0.0, measured_w=0.0, hold=False, frame_yaw=0.0, measured_opponent=None, initial_cmd=None, warm_shift=1):
        """Choose a timed path, or return None if no feasible candidate."""
        c = self.cfg
        self.last_rejection = ''
        pose = np.asarray(pose, dtype=float)
        opponent = np.asarray(opponent_position, dtype=float)
        velocity = np.asarray(opponent_velocity, dtype=float)
        measured = opponent if measured_opponent is None else np.asarray(measured_opponent,dtype=float)
        if (pose.shape != (3,) or opponent.shape != (2,) or velocity.shape != (2,)
                or measured.shape != (2,) or not np.all(np.isfinite(measured))
                or np.any(measured<0.) or np.any(measured>c.size)
                or role not in ('pursuer', 'evader')
                or not np.all(np.isfinite(np.r_[pose, opponent, velocity, measured_v, measured_w, frame_yaw]))
                or np.any(opponent < 0.0) or np.any(opponent > c.size)):
            self.last_rejection = 'invalid planner inputs'
            return None
        if min(np.linalg.norm(opponent-pose[:2]),np.linalg.norm(measured-pose[:2])) < 1e-6:
            self.last_rejection = 'coincident opponent and robot estimates'
            return None
        # A center inside the hard footprint reserve can attempt inward recovery.
        # Check each wall separately; a pivot can change the offset point without
        # translating the axle. The offset-point reference may enter the soft inset
        # only in recovery, with the tracked center still checked independently.
        center0 = wall_clearance(pose[:2], c.size)
        if center0 < c.footprint_radius - 1e-9:
            self.last_rejection = 'center outside footprint envelope; stop and recalibrate'
            return None
        recovery = center0 < c.center_margin + 0.06
        if recovery and not c.recovery_enabled:
            self.last_rejection = 'outside conservative inset; recovery disabled'
            return None
        if measured_v < -0.02:
            self.last_rejection = 'reverse motion detected; wait for stop'
            return None
        if (measured_v > c.actuator_v_max + 0.03 or abs(measured_w) > c.actuator_w_max + 0.2
                or wheel_demand(measured_v, measured_w, c.half_sep) > c.wheel_max + 0.03):
            self.last_rejection = 'measured velocity exceeds configured model limits'
            return None
        speed = np.linalg.norm(velocity)
        if speed > c.opponent_speed_max:
            velocity = velocity * c.opponent_speed_max/speed
        if hold or not c.prediction_enabled:
            velocity = np.zeros(2)

        # 1. Generate physically feasible nominal center trajectories.
        route = self._boundary_route(pose,opponent,velocity,role)
        initial_cmd = (measured_v,measured_w) if initial_cmd is None else initial_cmd
        centers, smooth, effort, nominal_u = self._rollout(pose, measured_v, measured_w, True, opponent, velocity,route,warm_shift)
        total = len(centers)
        refs = point_offset(centers, c.offset)

        # A fixed physical floor and directional swept-arc reserve replace
        # V5's isotropic braking reserve and strict offset-point inset.
        floor = wall_floor(pose,c.size,c.hard_wall_margin,c.footprint_radius)
        # Nominal rollout uses the midpoint constant twist over each interval.
        uv = 0.5*(nominal_u[:,:-1]+nominal_u[:,1:])
        nominal_ok = wall_command_ok(centers[:,:-1],uv[...,0],uv[...,1],
                     c.waypoint_dt,c.nominal_accel,c.braking_latency,c.size,
                     np.maximum(floor,wall_floor(centers[:,:-1],c.size,c.hard_wall_margin,c.footprint_radius)))
        # References are controlled points, not axle centers. They need only
        # lie inside the arena; the independently checked axle disk is decisive.
        ref_ok = np.all(walls(refs,c.size)>=-1e-9,axis=(1,2))
        keep = ref_ok & np.all(nominal_ok,axis=1)
        if not np.any(keep):
            self.last_rejection = 'no nominal trajectory fits inside the arena inset'
            return None
        centers, refs, smooth, effort, nominal_u = (a[keep] for a in (centers,refs,smooth,effort,nominal_u))

        # 2. Simulate the exact shared actuator, not merely the nominal curve.
        tracked, min_v, error, commands = self._simulate_tracking(pose, refs, frame_yaw, True, initial_cmd)
        # Validate every executed arc, including a directional stopping extension.
        # All accepted commands also pass the live actuator's wall guard in
        # the ideal model (live guard may be stricter after disturbances).
        tracked_ok = wall_command_ok(tracked[:,:-1],commands[...,0],commands[...,1],
                          c.tracking_dt,c.nominal_accel,c.braking_latency,c.size,
                          np.maximum(floor,wall_floor(tracked[:,:-1],c.size,c.hard_wall_margin,c.footprint_radius)))
        keep = (np.all(tracked_ok,axis=1) & (min_v >= -1e-9)
                & (error <= c.max_tracking_error))
        if not np.any(keep):
            self.last_rejection = 'no candidate passes modeled tracking/boundary checks'
            return None
        centers, refs, smooth, effort, tracked, nominal_u, commands = (
            a[keep] for a in (centers, refs, smooth, effort, tracked, nominal_u, commands))

        # 3. Predict opponent under multiple plausible motion hypotheses.
        predictions = self._opponent_hypotheses(opponent, velocity, tracked, role, hold)
        distances = np.linalg.norm(tracked[:, None, :, :2] - predictions, axis=-1)
        # The observed opponent surface is a hard voluntary-approach floor.
        # A moving opponent can violate *predicted* clearance even when we
        # stand still; in that case select a least-risk separating maneuver
        # instead of freezing on an impossible forecast. Do not relax walls.
        d0 = np.linalg.norm(measured-pose[:2])
        proximity_floor = min(d0,c.opponent_clearance)
        observed = np.linalg.norm(tracked[...,:2]-measured,axis=-1)
        static_ok = observed.min(axis=1)>=proximity_floor-1e-6
        # Prefer plans satisfying nominal future clearance; for evasive
        # motion near walls keep the static-safe alternatives and score risk.
        nominal_ok = distances[:,0,:].min(axis=1)>=proximity_floor-1e-6
        if role == 'pursuer' and np.any(static_ok & nominal_ok):
            keep = static_ok & nominal_ok
        else:
            keep = static_ok
        if not np.any(keep):
            self.last_rejection = 'no candidate preserves observed opponent clearance'
            return None
        centers, refs, smooth, effort, tracked, predictions, distances, nominal_u, commands = (
            a[keep] for a in (centers, refs, smooth, effort, tracked, predictions, distances, nominal_u, commands))

        # Receding-horizon anti-procrastination: a plan that waits at the
        # start then drives in its second stage can be reselected forever.
        # Prefer candidates with immediate useful movement when one is safe.
        # Do not force motion when there is no safe alternative, or when a
        # pursuer is already in tagging range.
        k_start = min(self.substeps,len(self.model_times)-1)
        step_translation = np.linalg.norm(tracked[:,k_start,:2]-pose[:2],axis=1)
        step_rotation = np.abs(wrap_angle(tracked[:,k_start,2]-pose[2]))
        immediate = step_translation + c.offset*step_rotation > 0.0015
        travel = np.linalg.norm(tracked[:,-1,:2]-pose[:2],axis=1)
        useful = immediate & (travel > 0.025)
        if route is not None and role == 'evader':
            delta = route-pose[:2]
            heading_error = abs(float(wrap_angle(np.arctan2(delta[1],delta[0])-pose[2])))
            # Once aligned with a safe committed route, do not repeatedly
            # choose a tiny pivot instead of actually driving along it.
            aligned_drive = (step_translation > 0.0015) & (travel > 0.025) & (
                np.linalg.norm(tracked[:,-1,:2]-route,axis=1) < np.linalg.norm(delta)-0.025)
            if heading_error < 0.35 and np.any(aligned_drive):
                useful = aligned_drive
        if (role == 'evader' or d0 >= c.tag_radius) and np.any(useful):
            centers, refs, smooth, effort, tracked, predictions, distances, nominal_u, commands = (
                a[useful] for a in (centers, refs, smooth, effort, tracked, predictions, distances, nominal_u, commands))

        # 4. Score actual modeled motion rather than nominal waypoint motion.
        d = distances[:, :, 1:]  # current separation is identical for all candidates
        min_d = d.min(axis=-1)
        terminal_d = d[..., -1]
        avg_d = d.mean(axis=-1)
        captured = d < c.tag_radius  # same strict inequality as game_node
        first_capture = np.where(captured.any(axis=-1),
                                 self.model_times[1:][captured.argmax(axis=-1)], c.horizon + c.tracking_dt)
        clearance = wall_clearance(tracked[:, 1:, :2], c.size)
        wall_cost = np.maximum(0.0, (c.center_margin + 0.25 - clearance)/0.25).mean(axis=1)
        xy_clear = np.minimum(tracked[:, 1:, :2], c.size-tracked[:, 1:, :2])
        corner_risk = np.prod(np.maximum(0.0, (c.center_margin+0.40-xy_clear)/0.40), axis=-1)
        corner_cost = corner_risk.mean(axis=1) + 0.8*corner_risk[:, -1]
        # Near a wall, orient away from the boundary before it becomes a trap.
        # Inward alignment matters even when translation is temporarily zero.
        directions = np.stack((np.cos(tracked[:,1:,2]), np.sin(tracked[:,1:,2])),axis=-1)
        outward = np.sign(tracked[:,1:,:2]-0.5*c.size)*directions
        wall_weight = np.maximum(0.0, (c.center_margin+0.45-xy_clear)/0.45)
        facing_wall = (np.maximum(0.0,outward)*wall_weight).sum(axis=-1)
        orientation_risk = facing_wall.mean(axis=1) + 0.5*facing_wall[:, -1]
        # Worst-hypothesis proximity penalty remains soft because an actively
        # chasing opponent can violate clearance even while Tyler is stopped.
        collision_risk = np.maximum(0.0, (c.opponent_clearance-d)/c.opponent_clearance).mean(axis=-1).max(axis=1)
        progress = np.linalg.norm(tracked[:, -1, :2]-pose[:2], axis=1)/max(0.01, c.nominal_v_max*c.horizon)
        if role == 'pursuer':
            score = (1.8*terminal_d[:, 0] + 0.7*terminal_d.mean(axis=1)
                     + 0.45*terminal_d.max(axis=1) + 0.7*avg_d.mean(axis=1)
                     + 0.45*min_d.mean(axis=1) + 0.55*first_capture.mean(axis=1)/c.horizon
                     + 0.65*first_capture[:,0]/c.horizon
                     + 0.25*wall_cost + 0.15*corner_cost
                     + 1.4*collision_risk + 0.012*smooth + 0.025*effort - 0.025*progress)
        else:
            danger = np.maximum(0.0, (c.tag_radius+0.10-d)/c.tag_radius).mean(axis=-1).max(axis=1)
            # During HOLD the opponent is stationary and tags are disabled.
            # If already in tag radius, exposure and separation still guide escape.
            survival = 0.0 if hold or d0 < c.tag_radius else -0.9*first_capture.min(axis=1)/c.horizon
            score = (survival - 1.7*terminal_d.min(axis=1) - 0.7*terminal_d.mean(axis=1)
                     - 0.9*avg_d.min(axis=1) - 0.55*min_d.min(axis=1)
                     + 1.8*danger + 1.7*collision_risk + 0.70*wall_cost + 1.0*corner_cost
                     + 0.9*orientation_risk + (0.35 if route is not None else 1.0)*self._corner_escape_cost(pose,opponent,velocity,tracked)
                     + 0.012*smooth + 0.025*effort - 0.025*progress)
        # Reward useful near-term movement rather than speed promised late in horizon.
        n_early = min(commands.shape[1], max(1,round(0.6/c.tracking_dt)))
        early_v = commands[:,:n_early,0].mean(axis=1)/c.actuator_v_max
        early_w = np.abs(commands[:,:n_early,1]).mean(axis=1)/c.actuator_w_max
        # Soft cost on near-stationary inner wheel, never a discontinuous mode switch.
        inner = np.abs(commands[...,0]-c.half_sep*np.abs(commands[...,1]))
        tight = ((commands[...,0]>0.035)&(inner<c.inner_wheel_min)).mean(axis=1)
        score += -0.30*early_v + 0.035*early_w + 0.08*tight
        if self.previous_controls is not None:
            old=self.previous_controls
            idx=np.minimum(np.arange(nominal_u.shape[1])+warm_shift,len(old)-1)
            compare=min(7,len(idx))
            diff=nominal_u[:,:compare]-old[idx[:compare]]
            score += 0.13*np.mean(np.abs(diff[...,0])/c.actuator_v_max +
                                  0.5*np.abs(diff[...,1])/c.actuator_w_max,axis=1)
        score += self._route_cost(pose,route,tracked,role)
        if recovery:
            # Favor opening wall clearance and inward heading. Still obey the
            # nominal opponent floor; stop if there is no feasible escape.
            deficit = np.maximum(0., c.center_margin-walls(tracked[:,-1,:2],c.size)).sum(axis=1)
            # Do not require the offset point to move inward: a valid pivot
            # may sweep it laterally. Penalize being stranded facing a wall.
            # Preserve pursuit progress; evader prioritizes escape mobility.
            score += (3.0 if role == 'pursuer' else 4.0)*deficit + 1.0*orientation_risk
            # Encourage tangential/inward travel rather than stationary
            # turning cycles. Scaled by proximity to the physical boundary.
            score -= (0.12 if role == 'pursuer' else 0.30)*progress
        # Expensive arrival-time grid on the strongest 96 candidates; all
        # candidates already passed the same safety and primary role scoring.
        # This deterministic beam is an approximation, not global optimality.
        shortlist = np.argsort(score,kind='stable')[:96]
        strategic = self._strategic_cost(tracked[shortlist,-1],predictions[shortlist,:,-1],velocity,role)
        score[shortlist] += (0.18 if role == 'pursuer' else 0.30)*strategic
        i = int(shortlist[np.argmin(score[shortlist])])
        self.previous_controls = nominal_u[i].copy()
        return PlanResult(self.times.copy(), centers[i], refs[i], tracked[i], float(score[i]),
                          len(score), total, float(distances[i, 0].min()),
                          float(distances[i].min()), float(first_capture[i, 0]))


# ---------------------------------------------------------------------------
# ROS2 wrapper: preserve the latest tested communication structure.
# ---------------------------------------------------------------------------

class PathPlanningNode(Node):
    def __init__(self):
        if rclpy is None:
            raise RuntimeError('ROS2 is required to run PathPlanningNode')
        super().__init__('path_planning_node')
        self.declare_parameter('bot_name', 'tyler')
        self.declare_parameter('odom_frame', 'odom')
        self.declare_parameter('base_frame', 'base_footprint')
        self.declare_parameter('tf_timeout', TF_TIMEOUT)
        self.declare_parameter('robot_start_x', ROBOT_START_X)
        self.declare_parameter('robot_start_y', ROBOT_START_Y)
        self.declare_parameter('robot_start_yaw', ROBOT_START_YAW)
        self.declare_parameter('planning_rate', PLANNING_RATE)
        self.declare_parameter('sensor_timeout', SENSOR_TIMEOUT)
        self.declare_parameter('max_planning_time', 0.12)
        defaults = PlannerConfig()
        for name, value in vars(defaults).items():
            self.declare_parameter(name, value)
        g = self.get_parameter
        self.bot = g('bot_name').value
        self.odom_frame = g('odom_frame').value
        self.base_frame = g('base_frame').value
        self.tf_timeout = g('tf_timeout').value
        if not math.isfinite(self.tf_timeout) or self.tf_timeout <= 0.:
            raise ValueError('tf_timeout must be positive')
        self.start_x = g('robot_start_x').value
        self.start_y = g('robot_start_y').value
        self.start_yaw = g('robot_start_yaw').value
        self.planning_rate = g('planning_rate').value
        self.sensor_timeout = g('sensor_timeout').value
        self.max_planning_time = g('max_planning_time').value
        self.cfg = PlannerConfig(**{name: g(name).value for name in vars(defaults)})
        self.planner = PursuitEvasionPlanner(self.cfg)
        self.tracker = OpponentTracker(self.cfg)
        if (not all(math.isfinite(v) for v in (self.start_x, self.start_y, self.start_yaw,
                    self.planning_rate, self.sensor_timeout, self.max_planning_time))
                or min(self.planning_rate, self.sensor_timeout, self.max_planning_time) <= 0.0
                or not (0.0 <= self.start_x <= self.cfg.arena_width
                        and 0.0 <= self.start_y <= self.cfg.arena_length)):
            raise ValueError('Invalid arena calibration or timing parameters')
        self.robot_pose = None  # arena x,y,yaw
        self.opponent_position = None
        self.last_pose_time = None
        self.last_opponent_time = None
        self.pose_stamp = None
        self.opponent_stamp = None
        self.velocity_estimator = PoseVelocity()
        self.applied_cmd = None
        self.applied_time = None
        self.last_plan_time = None
        self.measured_v = 0.0
        self.measured_w = 0.0
        self.game_state = 'IDLE'
        self.role = 'idle'
        self.last_game_change = None

        game_qos = QoSProfile(depth=1)
        game_qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
        self.create_subscription(Twist, f'/{self.bot}/applied_cmd', self.command_callback, 10)
        self.create_subscription(Odometry, 'odom', self.pose_callback, qos_profile_sensor_data)
        self.create_subscription(PointStamped, 'opponent_position', self.opponent_callback, 10)
        self.create_subscription(String, '/game/state', self.game_state_callback, game_qos)
        self.create_subscription(String, f'/{self.bot}/role', self.role_callback, game_qos)
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.path_pub = self.create_publisher(Path, f'/{self.bot}/plan', 10)
        self.create_timer(1.0 / self.planning_rate, self.planning_callback)
        self.get_logger().info(f'TurtleTag V7.0 planner for {self.bot}; arena '
                               f'{self.cfg.arena_width:.2f} x {self.cfg.arena_length:.2f} m, '
                               f'center inset={self.cfg.center_margin:.2f} m, '
                               f'footprint={self.cfg.footprint_radius:.2f} m; recovery enabled. '
                               'Verify physical calibration before movement.')

    @staticmethod
    def stamp_seconds(msg_stamp, receipt):
        stamp = float(msg_stamp.sec) + float(msg_stamp.nanosec)*1e-9
        # Zero stamps occur in synthetic CLI messages. Use receipt time then.
        return receipt if stamp == 0.0 else stamp

    def pose_callback(self, msg):
        if msg.header.frame_id != self.odom_frame:
            self.robot_pose = None
            return
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        if (not all(math.isfinite(a) for a in (p.x,p.y,q.x,q.y,q.z,q.w))
                or q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w < 1e-8):
            self.robot_pose = None
            return
        receipt = self.get_clock().now().nanoseconds*1e-9
        stamp = self.stamp_seconds(msg.header.stamp, receipt)
        if not -0.10 <= receipt-stamp <= self.sensor_timeout:
            self.robot_pose = None
            return
        if self.pose_stamp is not None and stamp <= self.pose_stamp:
            if receipt >= self.pose_stamp:  # duplicate/out-of-order
                return
            self.robot_pose = None  # clock reset: wait for fresh next message
            self.pose_stamp = None
            return
        yaw = math.atan2(2.0*(q.w*q.z+q.x*q.y), 1.0-2.0*(q.y*q.y+q.z*q.z))
        x, y = odom_to_arena(p.x,p.y,self.start_x,self.start_y,self.start_yaw)
        self.robot_pose = np.array([x, y, float(wrap_angle(yaw+self.start_yaw))])
        twist = self.velocity_estimator.update(stamp,p.x,p.y,yaw)
        if twist is None:
            self.robot_pose = None
            return
        self.measured_v, self.measured_w = twist
        self.last_pose_time, self.pose_stamp = receipt, stamp

    def command_callback(self,msg):
        v,w=msg.linear.x,msg.angular.z
        if all(map(math.isfinite,(v,w))):
            self.applied_cmd=(v,w)
            self.applied_time=self.get_clock().now().nanoseconds*1e-9

    def opponent_callback(self, msg):
        if msg.header.frame_id != 'arena':
            self.opponent_position = None
            self.tracker.reset()
            return
        receipt = self.get_clock().now().nanoseconds*1e-9
        stamp = self.stamp_seconds(msg.header.stamp, receipt)
        if not -0.10 <= receipt-stamp <= self.sensor_timeout:
            self.opponent_position = None
            self.tracker.reset()
            return
        if self.tracker.stamp is not None and receipt < self.tracker.stamp - 0.10:
            self.tracker.reset()
        if self.tracker.update([msg.point.x, msg.point.y], stamp):
            self.opponent_position = self.tracker.position.copy()
            self.last_opponent_time, self.opponent_stamp = receipt, stamp
        elif self.tracker.position is None:
            self.opponent_position = None

    def game_state_callback(self, msg):
        if self.game_state != msg.data:
            continuing=movement_allowed(self.game_state,self.role) and movement_allowed(msg.data,self.role)
            self.game_state = msg.data
            if not continuing:
                self.planner.reset_strategy()
                self.last_game_change = self.get_clock().now().nanoseconds*1e-9
                self.empty_path()

    def role_callback(self, msg):
        if self.role != msg.data:
            self.role = msg.data
            self.planner.reset_strategy()
            self.last_game_change = self.get_clock().now().nanoseconds*1e-9
            self.empty_path()

    def create_waypoint(self, x, y, yaw, stamp):
        waypoint = PoseStamped()
        waypoint.header.frame_id = self.odom_frame
        waypoint.header.stamp = stamp
        waypoint.pose.position.x = float(x)
        waypoint.pose.position.y = float(y)
        waypoint.pose.position.z = 0.0
        waypoint.pose.orientation.z = math.sin(yaw/2.0)
        waypoint.pose.orientation.w = math.cos(yaw/2.0)
        return waypoint

    def empty_path(self):
        path = Path()
        path.header.frame_id = self.odom_frame
        path.header.stamp = self.get_clock().now().to_msg()
        self.path_pub.publish(path)

    def sensors_fresh(self, now):
        if self.robot_pose is None or self.opponent_position is None:
            return False
        if not all(v is not None for v in (self.last_pose_time, self.last_opponent_time,
                                           self.pose_stamp, self.opponent_stamp)):
            return False
        return (0.0 <= now-self.last_pose_time <= self.sensor_timeout
                and 0.0 <= now-self.last_opponent_time <= self.sensor_timeout
                and -0.10 <= now-self.pose_stamp <= self.sensor_timeout
                and -0.10 <= now-self.opponent_stamp <= self.sensor_timeout)

    def current_tf_pose(self, now):
        """Same base pose source as actuator; reject stale transforms."""
        try:
            tf = self.tf_buffer.lookup_transform(self.odom_frame, self.base_frame, Time())
        except tf2_ros.TransformException:
            return None
        stamp = tf.header.stamp.sec + tf.header.stamp.nanosec*1e-9
        if not -0.10 <= now-stamp <= self.tf_timeout:
            return None
        p, q = tf.transform.translation, tf.transform.rotation
        if not all(map(math.isfinite, (p.x,p.y,q.x,q.y,q.z,q.w))):
            return None
        if q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w < 1e-8:
            return None
        yaw = math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
        x,y = odom_to_arena(p.x,p.y,self.start_x,self.start_y,self.start_yaw)
        return np.array([x,y,float(wrap_angle(yaw+self.start_yaw))])

    def planning_callback(self):
        now = self.get_clock().now().nanoseconds*1e-9
        if (not movement_allowed(self.game_state, self.role)
                or self.count_publishers('/game/state') == 0
                or self.count_publishers(f'/{self.bot}/role') == 0):
            self.empty_path()
            return
        # Separate latched role and state messages can arrive a tick apart.
        if self.last_game_change is not None and now-self.last_game_change < 0.10:
            self.empty_path()
            return
        if not self.sensors_fresh(now):
            self.planner.reset_strategy()
            self.empty_path()
            pose_age = float('inf') if self.last_pose_time is None else now-self.last_pose_time
            opponent_age = float('inf') if self.last_opponent_time is None else now-self.last_opponent_time
            self.get_logger().warn(f'STALE/INVALID DATA: pose_age={pose_age:.3f}s, '
                                   f'opponent_age={opponent_age:.3f}s', throttle_duration_sec=0.5)
            return
        estimate = self.tracker.estimate(now)
        if estimate is None:
            self.empty_path()
            return
        opponent, velocity = estimate
        hold = self.game_state in ('HOLD','SEPARATING')
        if hold:
            opponent = self.opponent_position.copy()
        pose = self.current_tf_pose(now)
        if pose is None:
            self.empty_path()
            self.get_logger().warn('Waiting for fresh odom to base TF.', throttle_duration_sec=2.0)
            return
        start = time.perf_counter()
        result = self.planner.plan(pose, opponent, velocity, self.role,
                                   self.measured_v, self.measured_w, hold, self.start_yaw,
                                   measured_opponent=self.opponent_position,
                                   initial_cmd=self.applied_cmd if self.applied_time is not None and 0<=now-self.applied_time<0.25 else (self.measured_v,self.measured_w),
                                   warm_shift=max(1,round((now-self.last_plan_time)/self.cfg.waypoint_dt)) if self.last_plan_time is not None else 1)
        elapsed = time.perf_counter() - start
        publish_time = self.get_clock().now()
        if (elapsed > self.max_planning_time
                or not self.sensors_fresh(publish_time.nanoseconds*1e-9)
                or self.current_tf_pose(publish_time.nanoseconds*1e-9) is None):
            self.empty_path()
            self.get_logger().warn(f'Planning deadline or sensor/TF freshness failed ({elapsed*1000:.0f} ms); stopping.', throttle_duration_sec=0.5)
            return
        if result is None:
            self.empty_path()
            self.get_logger().warn(self.planner.last_rejection, throttle_duration_sec=2.0)
            return
        # Plan in arena; publish in odom. The planned points are the controlled
        # points of the point-offset law, with nominal center heading as
        # descriptive orientation (the actuator uses x,y,t).
        path = Path()
        path.header.frame_id = self.odom_frame
        path.header.stamp = publish_time.to_msg()
        xs, ys = arena_to_odom(result.references[:,0], result.references[:,1],
                              self.start_x,self.start_y,self.start_yaw)
        yaws = wrap_angle(result.centers[:,2]-self.start_yaw)
        lead_ns = min(publish_time.nanoseconds, int(round(self.cfg.stamp_lead*1e9)))
        trajectory_start = publish_time - Duration(nanoseconds=lead_ns)
        path.poses = [self.create_waypoint(x,y,yaw,
                     (trajectory_start+Duration(nanoseconds=int(round(t*1e9)))).to_msg())
                     for x,y,yaw,t in zip(xs,ys,yaws,result.times)]
        self.path_pub.publish(path)
        self.last_plan_time=now
        self.get_logger().info(f'{self.role}: {result.feasible_count}/{result.candidate_count} feasible, '
                               f'{elapsed*1000:.1f} ms, nominal min range '
                               f'{result.nominal_min_distance:.2f} m, '
                               f'route={None if self.planner.escape_goal is None else np.round(self.planner.escape_goal,2)}', throttle_duration_sec=2.0)


def main(args=None):
    if rclpy is None:
        raise RuntimeError('Run inside the ROS2 environment')
    rclpy.init(args=args)
    node = None
    try:
        node = PathPlanningNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            if rclpy.ok():
                node.empty_path()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
