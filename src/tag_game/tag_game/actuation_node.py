#!/usr/bin/env python3
"""
actuation_node.py -- the driver for one TurtleBot in Robot Tag.

This node turns the planner's path into wheel commands. It only moves when the
game allows this bot to move, tracks the path with a point-offset controller,
and publishes a zero velocity whenever anything looks wrong (stale plan, no pose,
invalid tracking input).

Interfaces
----------
Subscribes:
  <bot>/role  (std_msgs/String)        "pursuer" | "evader" | "idle"  (latched, from game_node)
  game/state  (std_msgs/String)        IDLE | HOLD | PLAYING | TAG | GAME_OVER | ERROR  (latched)
  <bot>/plan  (nav_msgs/Path)          timestamped waypoints in the odom frame, from the planner

TF:actuation_node 's out-of-bounds check has unintended behavior, can you modify it  
  odom -> base_footprint               robot pose (x, y, yaw)

Publishes:
  cmd_vel        (geometry_msgs/Twist)  linear.x = v, angular.z = omega

Split of work: the planner decides WHERE (game gate, goal, standoff); this node
decides HOW (tracking, forward-only driving, speed limits). As a last line of
defence it also stops on a stale/empty plan, missing pose or wrong frame.
Moves only with a valid role in PLAYING, or as evader in HOLD (common.can_move).
Drives forward only; turns in place when the goal is behind.
Speed limits: |v| <= v_max, |omega| <= w_max, and the faster wheel <= wheel_max.
Arena guard: stops whenever the plan leaves the arena, whatever planner made it
(see path_stays_in_arena and the arena_* parameters).
Every other case publishes a zero Twist.

"""

import bisect
import math

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy
from rclpy.time import Time
from std_msgs.msg import String
from geometry_msgs.msg import Twist
from nav_msgs.msg import Path
import tf2_ros

from tag_game.common import can_move, yaw_from_quaternion


# ---------------------------------------------------------------------------
# math helpers (no ROS) so can be unit-tested on laptop.
# ---------------------------------------------------------------------------

def heading_error(x, y, theta, xd, yd):
    """
    Bearing from the robot's heading to the goal, and distance to the goal.

    Returns (bearing, dist); bearing is wrapped to [-pi, pi], 0 = straight ahead.
    """
    dx, dy = xd - x, yd - y
    bearing = math.atan2(dy, dx) - theta
    bearing = math.atan2(math.sin(bearing), math.cos(bearing))
    return bearing, math.hypot(dx, dy)


def point_offset_control(x, y, theta, xd, yd, xd_dot, yd_dot, k1, k2, offset):
    """
    Point-offset tracking law (Lab 8, eq. 21).

    Returns (v, omega).
    """
    c, s = math.cos(theta), math.sin(theta)

    # controlled point `offset` ahead of the wheel axle
    a = x + offset * c
    b = y + offset * s

    # desired velocity of point: feedforward + proportional correction
    ux = xd_dot + k1 * (xd - a)
    uy = yd_dot + k2 * (yd - b)

    # invert decoupling matrix A(theta)
    v = c * ux + s * uy
    omega = (-s * ux + c * uy) / offset
    return v, omega


def clamp_twist(v, omega, v_max, w_max, half_sep=None, wheel_max=None):
    """
    Scale v and omega down by the SAME factor (so the arc's curvature is kept) until
    |v| <= v_max, |omega| <= w_max and, if half_sep and wheel_max are given, the
    faster wheel |v| + |omega| * half_sep <= wheel_max.

    The wheel limit is what couples v and omega: both v_max and w_max can be
    respected while one wheel is still asked for far more than it can do.

    Returns (v, omega).
    """
    scale = 1.0

    if abs(v) > v_max:
        scale = min(scale, v_max / abs(v))
    if abs(omega) > w_max:
        scale = min(scale, w_max / abs(omega))
    if half_sep is not None and wheel_max is not None:
        fastest = (abs(v) + abs(omega) * half_sep) * scale
        if fastest > wheel_max:
            scale *= wheel_max / fastest
    return v * scale, omega * scale


def sample_plan(times, xs, ys, t):
    """
    Interpolate a timestamped path at time t (seconds).

    times, xs, ys: equal-length lists, times increasing.
    Returns (xd, yd, xd_dot, yd_dot). Before the start, hold the first point;
    after the end, hold the last point with zero velocity.
    """
    if not times:
        raise ValueError("empty plan")

    if len(times) == 1 or t <= times[0]:
        return xs[0], ys[0], 0.0, 0.0
    if t >= times[-1]:
        return xs[-1], ys[-1], 0.0, 0.0

    # index i such that times[i-1] <= t < times[i]
    i = bisect.bisect_right(times, t)
    t0, t1 = times[i - 1], times[i]
    dt = t1 - t0
    if dt <= 0.0:  # duplicate timestamps: no velocity info, just hold the later point
        return xs[i], ys[i], 0.0, 0.0

    frac = (t - t0) / dt
    xd = xs[i - 1] + frac * (xs[i] - xs[i - 1])
    yd = ys[i - 1] + frac * (ys[i] - ys[i - 1])
    xd_dot = (xs[i] - xs[i - 1]) / dt
    yd_dot = (ys[i] - ys[i - 1]) / dt
    return xd, yd, xd_dot, yd_dot


def odom_to_arena(x, y, start_x, start_y, start_yaw):
    """Transform a point from odom coordinates into arena coordinates."""
    c = math.cos(start_yaw)
    s = math.sin(start_yaw)
    return start_x + c * x - s * y, start_y + s * x + c * y


def wall_distance(arena_x, arena_y, width, height):
    """Distance from an arena-frame point to the nearest wall (negative = outside)."""
    return min(arena_x, width - arena_x, arena_y, height - arena_y)


def path_stays_in_arena(xs, ys, width, height, margin,
                        start_x, start_y, start_yaw, tol=0.01):
    """
    Check a plan (odom-frame waypoints) against the arena, whatever made the plan.

    Every waypoint must stay at least `margin` from the walls. A plan that STARTS
    closer to a wall than that (the robot is already near it) may not get any closer
    than it starts, so the robot can still slide along the wall or move away from
    it; otherwise it could never leave the margin zone. The arena is a rectangle
    (convex), so checking the waypoints also covers the straight lines between them.

    Returns (ok, worst, limit): the closest approach to a wall and the limit used (m).
    """
    dists = [
        wall_distance(*odom_to_arena(x, y, start_x, start_y, start_yaw), width, height)
        for x, y in zip(xs, ys)
    ]
    limit = min(margin, dists[0]) - tol
    worst = min(dists)
    return worst >= limit, worst, limit


# ---------------------------------------------------------------------------
# node
# ---------------------------------------------------------------------------

class ActuationNode(Node):
    def __init__(self):
        super().__init__("actuation_node")

        # parameters
        self.declare_parameter("bot_name", "tyler")
        self.declare_parameter("control_hz", 20.0)
        self.declare_parameter("k1", 1.0)
        self.declare_parameter("k2", 1.0)
        self.declare_parameter("l", 0.08)              # point offset, meters
        self.declare_parameter("v_max", 0.20)  # global cap
        self.declare_parameter("pursuer_speed", 0.16)
        self.declare_parameter("evader_speed", 0.22)
        self.declare_parameter("w_max", 2.0)
        self.declare_parameter("wheel_separation", 0.16)  # m between the wheels (Burger)
        self.declare_parameter("wheel_max", 0.22)         # m/s per wheel (Burger hardware cap)
        self.declare_parameter("plan_timeout", 0.5)    # s before a plan counts as stale
        self.declare_parameter("turn_in_place_angle", 1.0)  # rad (~57 deg); goal further off
        self.declare_parameter("k_turn", 2.0)               # -> rotate in place, omega = k*err
        self.declare_parameter("odom_frame", "odom")
        self.declare_parameter("base_frame", "base_footprint")
        # arena guard: stop if the plan leaves the arena. Keep these identical to
        # sense_opponent.py and the planner (the start pose places odom in the arena).
        self.declare_parameter("arena_guard", False) # THIS SHIT SUCKS KEEP IT FALSE
        self.declare_parameter("arena_width", 1.5)      # m
        self.declare_parameter("arena_height", 2.0)     # m
        self.declare_parameter("arena_margin", 0.0)    # m; plan must stay this far from every wall
        self.declare_parameter("robot_start_x", 0.0)
        self.declare_parameter("robot_start_y", 0.0)
        self.declare_parameter("robot_start_yaw", 0.0)

        g = self.get_parameter
        self.bot = g("bot_name").value
        self.control_hz = g("control_hz").value
        self.k1 = g("k1").value
        self.k2 = g("k2").value
        self.offset = g("l").value
        self.v_max = g("v_max").value
        self.pursuer_speed = g("pursuer_speed").value
        self.evader_speed = g("evader_speed").value
        self.w_max = g("w_max").value
        self.half_sep = g("wheel_separation").value / 2.0
        self.wheel_max = g("wheel_max").value
        if not all(math.isfinite(x) and x > 0.0 for x in (
                self.v_max, self.pursuer_speed, self.evader_speed,
                self.w_max, self.half_sep, self.wheel_max)):
            raise ValueError("Speed and wheel parameters must be finite and positive")
        self.plan_timeout = g("plan_timeout").value
        self.turn_in_place_angle = g("turn_in_place_angle").value
        self.k_turn = g("k_turn").value
        self.odom_frame = g("odom_frame").value
        self.base_frame = g("base_frame").value
        self.arena_guard = g("arena_guard").value
        self.arena_width = g("arena_width").value
        self.arena_height = g("arena_height").value
        self.arena_margin = g("arena_margin").value
        self.start_x = g("robot_start_x").value
        self.start_y = g("robot_start_y").value
        self.start_yaw = g("robot_start_yaw").value

        # must match game_node's latched QoS or a late start never sees role/state
        latched = QoSProfile(depth=1)
        latched.durability = DurabilityPolicy.TRANSIENT_LOCAL

        # publishers
        # cmd_vel is the robot hardware topic (plain name from bringup)
        self.pub_cmd = self.create_publisher(Twist, "cmd_vel", 10)

        # subscribers (callbacks only store the latest message)
        self.create_subscription(String, f"{self.bot}/role", self.on_role, latched)
        self.create_subscription(String, "game/state", self.on_state, latched)
        self.create_subscription(Path, f"{self.bot}/plan", self.on_plan, 10)
        # TF
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # runtime state
        self.role = "idle"
        self.state = "IDLE"
        self.plan = None
        self.plan_rx_time = None
        self.create_timer(1.0 / float(self.control_hz), self.tick)
        self.get_logger().info(f"actuation_node up for {self.bot}.")

    # callbacks
    def on_role(self, msg):
        if msg.data != self.role:
            self.get_logger().warn(
                f"ROLE CHANGE: {self.role} -> {msg.data}"
            )
            self.plan = None
            self.plan_rx_time = None
        self.role = msg.data

    def on_state(self, msg):
        if msg.data != self.state:
            self.get_logger().warn(
                f"STATE CHANGE: {self.state} -> {msg.data}"
            )
            self.plan = None
            self.plan_rx_time = None
        self.state = msg.data

    def on_plan(self, msg):
        self.plan = msg
        self.plan_rx_time = self.get_clock().now()

        self.get_logger().info(
            f"PATH RX: {len(msg.poses)} poses | "
            f"State: {self.state} | Role: {self.role}",
            throttle_duration_sec=0.5
        )

    # checks
    def should_move(self):
        """True only if PLAYING (pursuer/evader), or HOLD and we are the evader."""
        return can_move(self.state, self.role)

    def plan_is_fresh(self):
        """True if a plan exists and arrived within plan_timeout seconds."""
        if self.plan is None or not self.plan.poses or self.plan_rx_time is None:
            return False
        age = (self.get_clock().now() - self.plan_rx_time).nanoseconds * 1e-9
        if not 0.0 <= age <= self.plan_timeout:
            self.get_logger().warn(
                f"plan is stale ({age:.2f} s old); stopping.", throttle_duration_sec=2.0
            )
            return False
        return True

    def get_pose(self):
        """
        Look up odom -> base_footprint.

        Returns (x, y, theta), or None if the transform isn't available.
        """
        try:
            tf = self.tf_buffer.lookup_transform(self.odom_frame, self.base_frame, Time())
        except tf2_ros.TransformException as e:
            self.get_logger().warn(
                f"no transform {self.odom_frame} -> {self.base_frame}: {e}",
                throttle_duration_sec=2.0,
            )
            return None

        t = tf.transform.translation
        q = tf.transform.rotation
        return t.x, t.y, yaw_from_quaternion(q.x, q.y, q.z, q.w)

    # output
    def publish_cmd(self, v, omega):
        msg = Twist()
        msg.linear.x = float(v)
        msg.angular.z = float(omega)
        self.pub_cmd.publish(msg)

    def stop(self):
        self.publish_cmd(0.0, 0.0)

    def role_speed(self):
        cap = self.pursuer_speed if self.role == "pursuer" else self.evader_speed
        return min(self.v_max, cap, self.wheel_max)

    # control loop
    def tick(self):
        # 1. game gate + fresh plan

        if not self.should_move():
            self.get_logger().warn(
                f"STOP: state={self.state}, role={self.role}",
                throttle_duration_sec=0.5
            )
            self.stop()
            return

        if not self.plan_is_fresh():
            if self.plan is None:
                reason = "No path received"
            elif not self.plan.poses:
                reason = "Empty path received"
            else:
                age = (
                    self.get_clock().now() - self.plan_rx_time
                ).nanoseconds * 1e-9
                reason = f"Stale path: {age:.3f}s"

            self.get_logger().warn(
                f"STOP: {reason}",
                throttle_duration_sec=0.5
            )
            self.stop()
            return

        # the plan must be in the frame we look the pose up in
        plan_frame = self.plan.header.frame_id
        if plan_frame != self.odom_frame:
            self.get_logger().warn(
                f"plan is in '{plan_frame}', expected '{self.odom_frame}'; stopping.",
                throttle_duration_sec=2.0,
            )
            self.stop()
            return

        # 2. current pose
        pose = self.get_pose()
        if pose is None:
            self.stop()
            return
        x, y, theta = pose

        # 3. target point (and its velocity) on the plan at the current time
        times = [Time.from_msg(p.header.stamp).nanoseconds * 1e-9 for p in self.plan.poses]
        xs = [p.pose.position.x for p in self.plan.poses]
        ys = [p.pose.position.y for p in self.plan.poses]

        # arena guard: last line of defence against a plan that leaves the arena,
        # whatever planner produced it
        if self.arena_guard:
            ok, worst, limit = path_stays_in_arena(
                xs, ys, self.arena_width, self.arena_height, self.arena_margin,
                self.start_x, self.start_y, self.start_yaw,
            )
            if not ok:
                self.get_logger().warn(
                    f"STOP: plan leaves the arena (comes within {worst * 100:.0f} cm "
                    f"of a wall, limit {limit * 100:.0f} cm)",
                    throttle_duration_sec=0.5,
                )
                self.stop()
                return

        timed = len(times) > 1 and all(t1 > t0 for t0, t1 in zip(times, times[1:]))
        if timed:
            now = self.get_clock().now().nanoseconds * 1e-9
            xd, yd, xd_dot, yd_dot = sample_plan(times, xs, ys, now)
        else:
            # no usable timestamps: treat the last pose as a goal point, no feedforward
            xd, yd, xd_dot, yd_dot = xs[-1], ys[-1], 0.0, 0.0

        # 4. forward-only driving: goal far off to the side or behind -> turn in place,
        #    otherwise the tracking law (never reversing; there is no rear sensing)
        bearing, dist = heading_error(x, y, theta, xd, yd)

        # Only turn in place when the goal is far enough away for its bearing to mean
        # something. On top of the robot, the bearing is atan2(0, 0) - theta, so without
        # this guard a robot sitting on its goal (a pursuer inside STANDOFF) would spin
        # to face odom +x whenever its heading is beyond turn_in_place_angle.
        if dist > 0.05 and abs(bearing) > self.turn_in_place_angle:
            v = 0.0
            omega = max(-self.w_max, min(self.w_max, self.k_turn * bearing))
        else:
            v, omega = point_offset_control(
                x, y, theta, xd, yd, xd_dot, yd_dot, self.k1, self.k2, self.offset
            )
            v = max(v, 0.0)

        if not all(map(math.isfinite, (v, omega))):
            self.stop()
            return

        # 5. speed limits
        v, omega = clamp_twist(
            v, omega, self.role_speed(), self.w_max, self.half_sep, self.wheel_max
        )

        self.get_logger().info(
            f"CONTROL: v={v:.3f}, omega={omega:.3f} | "
            f"Robot=({x:.3f}, {y:.3f}, {theta:.3f}) | "
            f"Goal=({xd:.3f}, {yd:.3f})",
            throttle_duration_sec=0.5
        )

        # 6. send it
        self.publish_cmd(v, omega)


def main(args=None):
    rclpy.init(args=args)
    node = ActuationNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.stop()  # best effort; hardware watchdog is still required
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()