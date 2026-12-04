#!/usr/bin/env python3
"""
actuation_node.py -- the driver for one TurtleBot in Robot Tag.

This node turns the planner's path into wheel commands. It only moves when the
game allows this bot to move, tracks the path with a point-offset controller,
and publishes a zero velocity whenever anything looks wrong (stale plan, no pose,
obstacle too close).

Interfaces
----------
Subscribes:
  <bot>/role  (std_msgs/String)        "pursuer" | "evader" | "idle"  (latched, from game_node)
  game/state  (std_msgs/String)        IDLE | HOLD | PLAYING | TAG | GAME_OVER | ERROR  (latched)
  <bot>/plan  (nav_msgs/Path)          timestamped waypoints in the odom frame, from the planner
  scan        (sensor_msgs/LaserScan)  lidar, used only as a collision guard

TF:
  odom -> base_footprint               robot pose (x, y, yaw)

Publishes:
  cmd_vel        (geometry_msgs/Twist)  linear.x = v, angular.z = omega

Moves only when state == PLAYING, or state == HOLD and role == "evader".
Every other case publishes a zero Twist.

Interface design and this description were drafted with help from Claude
(Anthropic, Claude Opus 5.5).

"""

import bisect
import math

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from std_msgs.msg import String
from geometry_msgs.msg import Twist
from nav_msgs.msg import Path
from sensor_msgs.msg import LaserScan
import tf2_ros


# ---------------------------------------------------------------------------
# math helpers (no ROS) so can be unit-tested on laptop.
# ---------------------------------------------------------------------------

def yaw_from_quaternion(x, y, z, w):
    """Return yaw (rad) from a quaternion."""
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def point_offset_control(x, y, theta, xd, yd, xd_dot, yd_dot, k1, k2, offset):
    """
    Point-offset tracking law (Lab 8, eq. 21).

    Returns (v, omega).
    """
    c, s = math.cos(theta), math.sin(theta)

    # controlled point `offset` ahead of the wheel axself.scanle
    a = x + offset * c
    b = y + offset * s

    # desired velocity of point: feedforward + proportional correction
    ux = xd_dot + k1 * (xd - a)
    uy = yd_dot + k2 * (yd - b)

    # invert decoupling matrix A(theta)
    v = c * ux + s * uy
    omega = (-s * ux + c * uy) / offset
    return v, omega


def clamp_twist(v, omega, v_max, w_max):
    """
    Scale v and omega down by the SAME factor so |v| <= v_max and |omega| <= w_max.

    Returns (v, omega).
    """
    scale = 1.0
    if abs(v) > v_max:
        scale = min(scale, v_max / abs(v))
    if abs(omega) > w_max:
        scale = min(scale, w_max / abs(omega))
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
        self.declare_parameter("v_max", 0.2)           # m/s (burger cap ~0.22)
        self.declare_parameter("w_max", 2.0)           # rad/s (burger cap ~2.84)
        self.declare_parameter("plan_timeout", 0.5)    # s before a plan counts as stale
        self.declare_parameter("stop_dist", 0.05)      # m, lidar guard; must be > scan.range_min
        self.declare_parameter("guard_half_angle", 0.52)  # rad (~30 deg) each side of front
        self.declare_parameter("odom_frame", "odom")
        self.declare_parameter("base_frame", "base_footprint")

        g = self.get_parameter
        self.bot = g("bot_name").value
        self.control_hz = g("control_hz").value
        self.k1 = g("k1").value
        self.k2 = g("k2").value
        self.offset = g("l").value
        self.v_max = g("v_max").value
        self.w_max = g("w_max").value
        self.plan_timeout = g("plan_timeout").value
        self.stop_dist = g("stop_dist").value
        self.guard_half_angle = g("guard_half_angle").value
        self.odom_frame = g("odom_frame").value
        self.base_frame = g("base_frame").value

        # must match game_node's latched QoS or a late start never sees role/state
        latched = QoSProfile(depth=1)
        latched.durability = DurabilityPolicy.TRANSIENT_LOCAL

        # publishers
        # cmd_vel / scan are the robot's own topics (plain names from bringup, not namespaced)
        self.pub_cmd = self.create_publisher(Twist, "cmd_vel", 10)

        # subscribers (callbacks only store the latest message)
        self.create_subscription(String, f"{self.bot}/role", self.on_role, latched)
        self.create_subscription(String, "game/state", self.on_state, latched)
        self.create_subscription(Path, f"{self.bot}/plan", self.on_plan, 10)
        # sensor-data QoS (best effort) receives from both reliable and best-effort publishers
        self.create_subscription(
            LaserScan, "scan", self.on_scan, qos_profile_sensor_data
        )

        # TF
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # runtime state
        self.role = "idle"
        self.state = "IDLE"
        self.plan = None
        self.plan_rx_time = None
        self.scan = None

        self.create_timer(1.0 / float(self.control_hz), self.tick)
        self.get_logger().info(f"actuation_node up for {self.bot}.")

    # callbacks
    def on_role(self, msg):
        self.role = msg.data

    def on_state(self, msg):
        self.state = msg.data

    def on_plan(self, msg):
        self.plan = msg
        self.plan_rx_time = self.get_clock().now()

    def on_scan(self, msg):
        self.scan = msg

    # checks
    def should_move(self):
        """True only if PLAYING, or HOLD and we are the evader."""
        if self.state == "PLAYING":
            return True
        return self.state == "HOLD" and self.role == "evader"

    def plan_is_fresh(self):
        """True if a plan exists and arrived within plan_timeout seconds."""
        if self.plan is None or not self.plan.poses or self.plan_rx_time is None:
            return False
        age = (self.get_clock().now() - self.plan_rx_time).nanoseconds * 1e-9
        if age > self.plan_timeout:
            self.get_logger().warn(
                f"plan is stale ({age:.2f} s old); stopping.", throttle_duration_sec=2.0
            )
            return False
        return True

    def obstacle_ahead(self):
        """
        True if any valid lidar range within +/- guard_half_angle of the front is < stop_dist.

        Fails safe: with no scan yet, report an obstacle so we never drive forward blind.
        """
        scan = self.scan
        if scan is None:
            self.get_logger().warn(
                "no scan on 'scan' yet; blocking forward motion "
                "(check the topic name and its QoS).",
                throttle_duration_sec=2.0,
            )
            return True

        if self.stop_dist <= scan.range_min:
            # readings this close are discarded as invalid, so the guard could never fire
            self.get_logger().warn(
                f"stop_dist ({self.stop_dist} m) <= lidar range_min ({scan.range_min} m); "
                f"raise stop_dist or the collision guard does nothing.",
                throttle_duration_sec=10.0,
            )

        for i, r in enumerate(scan.ranges):
            # skip inf / nan / out-of-range (the LDS reports 0.0 for "no return")
            if not math.isfinite(r) or r < scan.range_min or r > scan.range_max:
                continue
            angle = scan.angle_min + i * scan.angle_increment
            angle = math.atan2(math.sin(angle), math.cos(angle))  # wrap to [-pi, pi], 0 = front
            if abs(angle) <= self.guard_half_angle and r < self.stop_dist:
                return True
        return False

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

    # control loop
    def tick(self):
        # 1. game gate + fresh plan
        if not self.should_move() or not self.plan_is_fresh():
            self.stop()
            return

        # the plan must be in the frame we look the pose up in
        plan_frame = self.plan.header.frame_id
        if plan_frame and plan_frame != self.odom_frame:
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
        timed = len(times) > 1 and all(t1 > t0 for t0, t1 in zip(times, times[1:]))
        if timed:
            now = self.get_clock().now().nanoseconds * 1e-9
            xd, yd, xd_dot, yd_dot = sample_plan(times, xs, ys, now)
        else:
            # no usable timestamps: treat the last pose as a goal point, no feedforward
            xd, yd, xd_dot, yd_dot = xs[-1], ys[-1], 0.0, 0.0

        # 4. tracking law
        v, omega = point_offset_control(
            x, y, theta, xd, yd, xd_dot, yd_dot, self.k1, self.k2, self.offset
        )

        # 5. speed limits
        v, omega = clamp_twist(v, omega, self.v_max, self.w_max)

        # 6. collision guard (only blocks forward motion; turning is still allowed)
        if v > 0.0 and self.obstacle_ahead():
            v = 0.0

        # 7. send it
        self.publish_cmd(v, omega)


def main(args=None):
    rclpy.init(args=args)
    node = ActuationNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()  # never leave the robot driving on the last command
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
