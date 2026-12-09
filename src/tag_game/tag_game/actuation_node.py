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
On a real game end (GAME_OVER after play) it spins SPIN_TURNS turns, in sync with the
human bot (spin drafted with Claude).
Speed limits: |v| <= v_max, |omega| <= w_max, and the faster wheel <= wheel_max.
Arena guard: stops whenever the plan leaves the arena, whatever planner made it
(see path_stays_in_arena and the arena_* parameters).
Every other case publishes a zero Twist.

"""

import bisect
import math
import json
from collections import deque
import numpy as np

import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from std_msgs.msg import String
from geometry_msgs.msg import Twist
from nav_msgs.msg import Path, Odometry
from sensor_msgs.msg import LaserScan
import tf2_ros

from tag_game.common import (can_move, yaw_from_quaternion,
                             SPIN_SPEED, SPIN_SEC, GAME_STATES)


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
# Reset-only helpers ported from V7. Normal tracking is unchanged.
# ---------------------------------------------------------------------------

def wrap(a):
    return math.atan2(math.sin(a),math.cos(a))


class PoseVelocity:
    def __init__(self, window=0.16):
        self.window=window
        self.samples=deque()

    def update(self,t,x,y,yaw):
        if not all(map(math.isfinite,(t,x,y,yaw))):
            self.samples.clear(); return None
        if self.samples:
            t0,x0,y0,a0=self.samples[-1]
            dt=t-t0
            if dt<=0: return None
            # Reject a teleport/reset, do not interpret it as motion.
            if dt>0.45 or math.hypot(x-x0,y-y0)>0.025+0.45*dt or abs(wrap(yaw-a0))>0.12+4.5*dt:
                self.samples.clear()
            elif dt<0.008:
                return None
        self.samples.append((t,x,y,yaw))
        while len(self.samples)>2 and t-self.samples[1][0]>=self.window:
            self.samples.popleft()
        if len(self.samples)<2 or t-self.samples[0][0]<0.08: return None
        a=np.asarray(self.samples)
        dt=np.diff(a[:,0]); da=np.arctan2(np.sin(np.diff(a[:,3])),np.cos(np.diff(a[:,3])))
        mid=a[:-1,3]+da/2
        forward=np.diff(a[:,1])*np.cos(mid)+np.diff(a[:,2])*np.sin(mid)
        v=float(forward.sum()/dt.sum()); w=float(da.sum()/dt.sum())
        if abs(v)>0.45 or abs(w)>4.5: return None
        return v,w

def advance_unicycle(poses, v, w, dt):
    """Exact constant-twist integration (including straight and pivot motion)."""
    poses = np.asarray(poses, dtype=float)
    mid_angle = poses[..., 2] + 0.5*w*dt
    travel = v*dt*np.sinc(w*dt/(2*np.pi))
    out = poses.copy()
    out[...,0] += travel*np.cos(mid_angle)
    out[...,1] += travel*np.sin(mid_angle)
    yaw = poses[...,2]+w*dt
    out[...,2] = np.arctan2(np.sin(yaw),np.cos(yaw))
    return out

def scan_arc_safe(points,v,w,footprint,dt,latency,accel):
    """Conservative sampled swept disk in current base coordinates.

    Points must be fresh and transformed to base. Includes conservative
    interpolation padding; does not detect objects missing from lidar plane.
    """
    points=np.asarray(points,dtype=float)
    if points.ndim!=2 or points.shape[1]!=2 or not len(points) or not np.all(np.isfinite(points)):
        return False
    reserve=footprint+0.025
    dur=dt+latency+abs(v)/(2*accel)
    ts=np.linspace(0,dur, max(2,int(math.ceil(dur/0.025))+1))
    poses=advance_unicycle(np.zeros((len(ts),3)),v,w,ts)
    d=np.linalg.norm(points[None,:,:]-poses[:,None,:2],axis=-1)
    padding=abs(v)*(ts[1]-ts[0])/2
    return bool(np.all(d>=reserve+padding))

class ReturnHome:
    """V7 turn-drive-turn reset controller, without tag-spin behavior."""
    def __init__(self, goal):
        self.goal = np.asarray(goal, dtype=float)
        if self.goal.shape != (3,) or not np.all(np.isfinite(self.goal)):
            raise ValueError("invalid reset goal")
        self.settled = 0
        self.braked = False

    def step(self, pose, twist):
        x, y, a = pose
        mv, mw = twist
        quiet = abs(mv) < 0.025 and abs(mw) < 0.12
        if not self.braked:
            if not quiet:
                return 0., 0., 'running'
            self.braked = True
        dx, dy = self.goal[:2] - np.array([x, y])
        dist = math.hypot(dx, dy)
        if dist > 0.025:
            self.settled = 0
            err = wrap(math.atan2(dy, dx) - a)
            v = min(0.08, max(0.025, 0.65*dist))*max(0., math.cos(err))**3
            if abs(err) > 0.65:
                v = 0.
            return v, max(-0.85, min(0.85, 2.*err)), 'running'
        err = wrap(self.goal[2] - a)
        if abs(err) > 0.07:
            self.settled = 0
            return 0., math.copysign(min(0.65, max(0.16, 1.8*abs(err))), err), 'running'
        self.settled = self.settled + 1 if quiet else 0
        return 0., 0., 'done' if self.settled >= 3 else 'running'


def reset_wall_distances(pose, size):
    x, y = pose[:2]
    return np.array([x, y, size[0]-x, size[1]-y], dtype=float)


def reset_wall_floor(pose, home, size, radius):
    """Virtual game boundary, not a physical wall. Allow a calibrated home
    near a virtual edge (including odom zero at a corner); do not reduce the
    raw-LiDAR physical footprint. Recover inward if already close to an edge.
    """
    current = reset_wall_distances(pose, size)
    target = reset_wall_distances(home, size)
    if np.min(target) < -1e-8 or np.min(current) < -0.03:
        return None
    return np.minimum(np.minimum(radius, np.maximum(target, 0.)), current)


def reset_wall_safe(pose, v, w, dt, latency, accel, size, floor):
    """Check the swept center including braking. V7-style per-wall floor."""
    duration = dt + latency + abs(v)/(2*accel)
    # Exact extrema of a constant-twist arc occur at endpoints or when
    # heading is a multiple of pi/2. Avoid sampling padding at t=0, which
    # otherwise rejects even an inward recovery from an active boundary.
    times = [0., duration]
    if abs(w) > 1e-9:
        lo, hi = sorted((pose[2], pose[2]+w*duration))
        for k in range(math.ceil(lo/(math.pi/2)), math.floor(hi/(math.pi/2))+1):
            t = (k*math.pi/2-pose[2])/w
            if 0. < t < duration:
                times.append(t)
    states = advance_unicycle(np.broadcast_to(pose, (len(times), 3)), v, w, np.asarray(times))
    return bool(np.all(np.array([reset_wall_distances(p, size) for p in states]) >= floor-1e-8))


def reset_safe_command(v, w, safe):
    """V7-style curvature-preserving backoff, then a safe pivot if needed.
    Never return a command which has not passed both guards.
    """
    if safe(v, w):
        return v, w
    lo, hi = 0., 1.
    for _ in range(12):
        mid = (lo+hi)/2
        if safe(v*mid, w*mid):
            lo = mid
        else:
            hi = mid
    if abs(v*lo) >= 0.01 and safe(v*lo, w*lo):
        return v*lo, w*lo
    if abs(w) >= 0.05 and safe(0., w):
        return 0., w
    return 0., 0.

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
        self.declare_parameter("evader_speed", 0.2)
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

        self.declare_parameter("reset_footprint_radius", 0.15)
        self.declare_parameter("reset_scan_timeout", 0.35)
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

        self.reset_footprint = g("reset_footprint_radius").value
        self.scan_timeout = g("reset_scan_timeout").value
        if not all(math.isfinite(x) and x > 0 for x in (
                self.reset_footprint, self.scan_timeout, self.control_hz)):
            raise ValueError("Invalid reset guard configuration")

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
        self.pub_result = self.create_publisher(String, f"{self.bot}/maneuver_result", 10)
        self.create_subscription(String, f"{self.bot}/maneuver", self.on_maneuver, latched)
        self.create_subscription(Odometry, "odom", self.on_reset_odom, qos_profile_sensor_data)
        self.create_subscription(LaserScan, "scan", self.on_scan, qos_profile_sensor_data)
        # TF
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # runtime state
        self.role = "idle"
        self.state = "IDLE"
        self.plan = None
        self.plan_rx_time = None
        self.reset_request = {}
        self.request_time = None
        self.reset_id = None
        self.reset_action = None
        self.completed_ids = set()
        self.reset_estimator = PoseVelocity()
        self.reset_pose = None
        self.reset_twist = None
        self.reset_pose_time = None
        self.reset_pose_stamp = None
        self.reset_settle_since = None
        self.reset_previous_cmd = (0., 0.)
        self.scan = None
        self.spin_until = None      # end-of-game spin deadline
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
            if self.state == "RESETTING":
                self.clear_reset()
                self.stop()
            # real game end (time up): celebration spin, in sync with the
            # human bot (human_teleop uses the same SPIN_* from common.py). Only on
            # a transition out of a game state, so a late start never spins.
            if msg.data == "GAME_OVER" and self.state in GAME_STATES:
                self.spin_until = self.get_clock().now() + Duration(seconds=SPIN_SEC)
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

    # Reset-specific callbacks and control; no second cmd_vel publisher.
    def on_reset_odom(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        now = self.get_clock().now()
        stamp = Time.from_msg(msg.header.stamp).nanoseconds * 1e-9
        if (msg.header.frame_id != self.odom_frame
                or not -0.10 <= now.nanoseconds*1e-9-stamp <= 0.30
                or not all(map(math.isfinite, (p.x, p.y, q.x, q.y, q.z, q.w)))
                or q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w < 1e-8):
            self.reset_pose = None
            self.reset_twist = None
            self.reset_estimator = PoseVelocity()
            return
        yaw = yaw_from_quaternion(q.x, q.y, q.z, q.w)
        self.reset_pose = (p.x, p.y, yaw)
        self.reset_twist = self.reset_estimator.update(stamp, p.x, p.y, yaw)
        self.reset_pose_time = now
        self.reset_pose_stamp = stamp

    def on_scan(self, msg):
        self.scan = msg

    def scan_points(self, pose):
        scan=self.scan
        if scan is None: return None
        stamp=Time.from_msg(scan.header.stamp)
        age=(self.get_clock().now().nanoseconds-stamp.nanoseconds)*1e-9
        if not -0.10<=age<=self.scan_timeout: return None
        r=np.asarray(scan.ranges,dtype=float)
        if not len(r) or not math.isfinite(scan.angle_increment): return None
        valid=np.isfinite(r)&(r>=scan.range_min)&(r<=scan.range_max)
        if not np.any(valid): return None
        angles=scan.angle_min+np.arange(len(r))*scan.angle_increment
        xy=np.stack((r[valid]*np.cos(angles[valid]),r[valid]*np.sin(angles[valid])),axis=1)
        try:
            # Transform the scan at its acquisition time to odom, then to the
            # current base pose; do not assume scan and base origins coincide.
            tf=self.tf_buffer.lookup_transform(self.odom_frame,scan.header.frame_id,stamp)
            t,q=tf.transform.translation,tf.transform.rotation
            yaw=yaw_from_quaternion(q.x,q.y,q.z,q.w)
            cs,sn=math.cos(yaw),math.sin(yaw)
            world=xy@np.array([[cs,sn],[-sn,cs]])+np.array([t.x,t.y])
            cs,sn=math.cos(pose[2]),math.sin(pose[2])
            return (world-np.array(pose[:2]))@np.array([[cs,-sn],[sn,cs]])
        except tf2_ros.TransformException:
            # A newly arrived scan may be slightly newer than the latest TF.
            # Use latest transform only if its time differs by at most 0.15 s.
            try:
                tf=self.tf_buffer.lookup_transform(self.odom_frame,scan.header.frame_id,Time())
                if abs(tf.header.stamp.sec+tf.header.stamp.nanosec*1e-9-stamp.nanoseconds*1e-9)>0.15: return None
                t,q=tf.transform.translation,tf.transform.rotation
                yaw=yaw_from_quaternion(q.x,q.y,q.z,q.w)
                cs,sn=math.cos(yaw),math.sin(yaw)
                world=xy@np.array([[cs,sn],[-sn,cs]])+np.array([t.x,t.y])
                cs,sn=math.cos(pose[2]),math.sin(pose[2])
                return (world-np.array(pose[:2]))@np.array([[cs,-sn],[sn,cs]])
            except tf2_ros.TransformException: return None

    def clear_reset(self):
        if self.reset_id is not None:
            self.completed_ids.add(self.reset_id)
        self.reset_id = None
        self.reset_action = None
        self.reset_settle_since = None
        self.reset_previous_cmd = (0., 0.)

    def on_maneuver(self, msg):
        try:
            req = json.loads(msg.data)
        except (TypeError, ValueError):
            req = {}
        self.reset_request = req if isinstance(req, dict) else {}
        self.request_time = self.get_clock().now()
        if not self.reset_request and self.state == "RESETTING":
            self.clear_reset()
            self.stop()

    def finish_reset(self, status, reason=""):
        self.stop()
        if self.reset_id is not None:
            self.pub_result.publish(String(data=json.dumps({
                "id": self.reset_id, "status": status, "reason": reason})))
        self.clear_reset()

    def reset_tf_pose(self):
        """Same base pose as normal tracking, with reset-only freshness checks."""
        try:
            tf = self.tf_buffer.lookup_transform(self.odom_frame, self.base_frame, Time())
        except tf2_ros.TransformException:
            return None
        age = (self.get_clock().now().nanoseconds-Time.from_msg(tf.header.stamp).nanoseconds)*1e-9
        t, q = tf.transform.translation, tf.transform.rotation
        if (not -0.10 <= age <= 0.30 or
                not all(map(math.isfinite,(t.x,t.y,q.x,q.y,q.z,q.w))) or
                q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w < 1e-8):
            return None
        return (t.x, t.y, yaw_from_quaternion(q.x,q.y,q.z,q.w))

    def reset_stop(self):
        self.reset_previous_cmd = (0., 0.)
        self.stop()

    def reset_tick(self):
        now = self.get_clock().now()
        req = self.reset_request
        token = req.get("id")
        if (self.count_publishers("game/state") == 0
                or self.count_publishers(f"{self.bot}/maneuver") == 0
                or self.request_time is None
                or not 0 <= (now-self.request_time).nanoseconds*1e-9 <= 0.5
                or req.get("kind") != "reset" or not isinstance(token, str)
                or token in self.completed_ids):
            self.reset_stop()
            self.reset_settle_since = None
            return
        if self.reset_id != token:
            self.clear_reset()
            self.reset_stop()
            self.reset_id = token
            try:
                self.reset_action = ReturnHome(req.get("pose"))
                self.get_logger().info(f"RESET target (odom): {tuple(self.reset_action.goal)}")
            except (TypeError, ValueError):
                self.finish_reset("failed", "invalid reset goal")
                return
        if (self.reset_pose is None or self.reset_twist is None
                or self.reset_pose_time is None
                or not 0 <= (now-self.reset_pose_time).nanoseconds*1e-9 <= 0.30):
            self.reset_stop()
            self.reset_settle_since = None
            return
        pose = self.reset_tf_pose()
        if (pose is None or math.hypot(pose[0]-self.reset_pose[0], pose[1]-self.reset_pose[1]) > 0.04
                or abs(wrap(pose[2]-self.reset_pose[2])) > 0.15):
            self.reset_stop()
            self.reset_settle_since = None
            self.get_logger().warn("RESET blocked: stale TF or TF/odom disagreement", throttle_duration_sec=1.0)
            return
        points = self.scan_points(pose)
        if points is None:
            self.reset_stop()
            self.reset_settle_since = None
            self.get_logger().warn("RESET blocked: no fresh scan/TF", throttle_duration_sec=1.0)
            return
        ax, ay = odom_to_arena(*pose[:2], self.start_x, self.start_y, self.start_yaw)
        ap = (ax, ay, pose[2]+self.start_yaw)
        goal = self.reset_action.goal
        hx, hy = odom_to_arena(*goal[:2], self.start_x, self.start_y, self.start_yaw)
        home = (hx, hy, goal[2]+self.start_yaw)
        size = (self.arena_width, self.arena_height)
        radius = self.reset_footprint
        latency, accel = 0.15, 0.65
        floor = reset_wall_floor(ap, home, size, radius)
        if floor is None:
            self.finish_reset("failed", "home/current pose outside virtual arena; check calibration")
            return
        mv, mw = self.reset_twist
        def wall_ok(v, w, dt):
            return reset_wall_safe(ap, v, w, dt, latency, accel, size, floor)
        def lidar_ok(v, w, dt):
            return scan_arc_safe(points, v, w, radius, dt, latency, accel)
        if not wall_ok(mv, mw, 0.) or not lidar_ok(mv, mw, 0.):
            self.reset_stop()
            self.reset_settle_since = None
            self.get_logger().warn(
                f"RESET blocked: current motion wall_ok={wall_ok(mv,mw,0.)} lidar_ok={lidar_ok(mv,mw,0.)}",
                throttle_duration_sec=1.0)
            return
        # Completion requires both pose representations to agree
        # with the explicit target and distinct stationary odometry samples.
        pos_err = math.hypot(goal[0]-pose[0], goal[1]-pose[1])
        yaw_err = abs(wrap(goal[2]-pose[2]))
        odom_err = math.hypot(goal[0]-self.reset_pose[0], goal[1]-self.reset_pose[1])
        odom_yaw_err = abs(wrap(goal[2]-self.reset_pose[2]))
        settled = (pos_err <= 0.025 and yaw_err <= 0.07 and odom_err <= 0.025
                   and odom_yaw_err <= 0.07 and abs(mv)<0.025 and abs(mw)<0.12)
        if settled:
            self.reset_stop()
            if self.reset_settle_since is None:
                self.reset_settle_since = self.reset_pose_stamp
            if self.reset_pose_stamp-self.reset_settle_since >= 0.25:
                self.get_logger().info(f"RESET complete (odom): target={tuple(goal)}, actual={pose}, error={pos_err:.3f} m, yaw_error={yaw_err:.3f} rad")
                self.finish_reset("done")
            return
        self.reset_settle_since = None
        v, w, status = self.reset_action.step(pose, self.reset_twist)
        # Do not trust the maneuver's internal completion counter alone.
        if status == "done":
            self.reset_stop()
            return
        v, w = clamp_twist(v, w, min(self.v_max, 0.08), self.w_max,
                           self.half_sep, self.wheel_max)
        dt = 1./self.control_hz
        if abs(v)+abs(w)<1e-9:
            self.reset_stop()
            return
        # V7 reset-only acceleration limit; zero translation for a pivot.
        pv, pw = self.reset_previous_cmd
        dv, dw = v-pv, w-pw
        scale = max(1., abs(dv)/(0.65*dt), abs(dw)/(4.5*dt))
        v, w = (0. if v == 0. else pv+dv/scale), pw+dw/scale
        safe_v, safe_w = reset_safe_command(v, w, lambda u, r: wall_ok(u,r,dt) and lidar_ok(u,r,dt))
        if abs(v)+abs(w)>1e-6 and abs(safe_v)+abs(safe_w)<1e-6:
            self.reset_stop()
            self.get_logger().warn(
                f"RESET blocked: requested arc wall_ok={wall_ok(v,w,dt)} lidar_ok={lidar_ok(v,w,dt)}; pose={pose}, target={tuple(goal)}, nearest_scan={np.linalg.norm(points,axis=1).min():.3f} m",
                throttle_duration_sec=1.0)
            return
        self.get_logger().info(
            f"RETURN HOME: target={tuple(goal)}, pose={pose}, error={pos_err:.3f} m, yaw_error={yaw_err:.3f}, cmd=({safe_v:.3f},{safe_w:.3f})",
            throttle_duration_sec=0.5)
        self.reset_previous_cmd = (safe_v, safe_w)
        self.publish_cmd(safe_v, safe_w)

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
        if self.state == "RESETTING":
            self.reset_tick()
            return
        # 0. end-of-game spin (then the game gate below stops the robot)
        if (self.state == "GAME_OVER" and self.spin_until is not None
                and self.get_clock().now() < self.spin_until):
            self.publish_cmd(0.0, SPIN_SPEED)
            return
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