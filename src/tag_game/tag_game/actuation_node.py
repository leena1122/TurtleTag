#!/usr/bin/env python3
"""
actuation_node.py -- the driver for one TurtleBot in Robot Tag.

V7: shared predictive-planner controller with wheel-aware saturation.
This node turns the planner's path into velocity commands. It only moves when the
game allows this bot to move, tracks the path with a point-offset controller,
and publishes a zero velocity whenever anything looks wrong (stale plan, no pose,
invalid tracking input).

Interfaces
----------
Subscribes:
  <bot>/role  (std_msgs/String)        "pursuer" | "evader" | "idle"  (latched, from game_node)
  game/state  (std_msgs/String)        IDLE | HOLD | PLAYING | TAG | GAME_OVER | ERROR  (latched)
  <bot>/plan  (nav_msgs/Path)          timestamped waypoints in the odom frame, from the planner

TF:
  odom -> base_footprint               robot pose (x, y, yaw)

Publishes:
  cmd_vel        (geometry_msgs/Twist)  linear.x = v, angular.z = omega

Split of work: the planner decides WHERE (game gate, goal, standoff); this node
decides HOW (tracking, forward-only driving, speed limits). As a last line of
defence it also stops on a stale/empty plan, missing pose or wrong frame.
Moves only with a valid role in PLAYING, or as evader in HOLD (common.can_move).
Drives forward only; turns in place when the goal is behind.
Speed limits: |v| <= v_max, |omega| <= w_max, and the faster wheel <= wheel_max.
Arena guard: validate reference grid and live axle footprint, then limit the
requested swept arc with directional braking reserve. Safe pivots are allowed.
Every other case publishes a zero Twist.

"""

import bisect
import json
import math

import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from std_msgs.msg import String
from geometry_msgs.msg import Twist
from nav_msgs.msg import Path, Odometry
from sensor_msgs.msg import LaserScan
from tag_game.pose_velocity import PoseVelocity
from tag_game.maneuvers import Maneuver, scan_arc_safe
import tf2_ros

from tag_game.common import can_move, yaw_from_quaternion
from tag_game.motion_model import (
    V_MAX, W_MAX, WHEEL_MAX, WHEEL_SEPARATION, OFFSET, K1, K2,
    TURN_ANGLE, K_TURN, CONTROL_HZ, ARENA_WIDTH, ARENA_LENGTH,
    START_X, START_Y, START_YAW, HARD_WALL_MARGIN, TF_TIMEOUT,
    tracking_command, limited_tracking, limit_twist, advance_unicycle, stopping_reserve,
    NOMINAL_ACCEL, NOMINAL_ANGULAR_ACCEL, BRAKING_LATENCY, INNER_WHEEL_MIN, FOOTPRINT_RADIUS, safe_wall_command, wall_command_ok,
)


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
    if half_sep is not None and wheel_max is not None:
        return tuple(map(float, limit_twist(v, omega, v_max, w_max, half_sep, wheel_max)))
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

    if len(times) == 1 or t < times[0]:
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
                        start_x, start_y, start_yaw, tol=1e-8):
    """
    Check a plan (odom-frame waypoints) against the arena, whatever made the plan.

    Every reference waypoint must stay at least `margin` from the walls.
    The rectangle is convex, so this also checks the line segments between
    reference waypoints. The fixed floor cannot ratchet outward on replans.
    References are offset points, not axle centers; the live center has a
    separate hard margin check. This is not a physical collision guarantee.

    Returns (ok, worst, limit): the closest approach to a wall and the limit used (m).
    """
    dists = [
        wall_distance(*odom_to_arena(x, y, start_x, start_y, start_yaw), width, height)
        for x, y in zip(xs, ys)
    ]
    limit = margin - tol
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
        self.declare_parameter("control_hz", CONTROL_HZ)
        self.declare_parameter("k1", K1)
        self.declare_parameter("k2", K2)
        self.declare_parameter("l", OFFSET)              # point offset, meters
        self.declare_parameter("v_max", V_MAX)
        self.declare_parameter("w_max", W_MAX)
        self.declare_parameter("wheel_separation", WHEEL_SEPARATION)  # m between the wheels (Burger)
        self.declare_parameter("wheel_max", WHEEL_MAX)         # m/s per wheel (Burger hardware cap)
        self.declare_parameter("plan_timeout", 0.5)    # s before a plan counts as stale
        self.declare_parameter("turn_in_place_angle", TURN_ANGLE)  # rad (~57 deg); goal further off
        self.declare_parameter("k_turn", K_TURN)               # -> rotate in place, omega = k*err
        self.declare_parameter("odom_frame", "odom")
        self.declare_parameter("base_frame", "base_footprint")
        # arena guard: stop if the plan leaves the arena. Keep these identical to
        # sense_opponent.py and the planner (the start pose places odom in the arena).
        self.declare_parameter("arena_guard", True)
        self.declare_parameter("footprint_radius", FOOTPRINT_RADIUS)
        self.declare_parameter("inner_wheel_min", INNER_WHEEL_MIN)
        self.declare_parameter("hard_wall_margin", HARD_WALL_MARGIN)
        self.declare_parameter("tf_timeout", TF_TIMEOUT)
        self.declare_parameter("nominal_accel", NOMINAL_ACCEL)
        self.declare_parameter("nominal_angular_accel", NOMINAL_ANGULAR_ACCEL)
        self.declare_parameter("scan_timeout", 0.35)
        self.declare_parameter("braking_latency", BRAKING_LATENCY)
        self.declare_parameter("arena_width", ARENA_WIDTH)      # m
        self.declare_parameter("arena_height", ARENA_LENGTH)     # m
        self.declare_parameter("arena_margin", HARD_WALL_MARGIN - OFFSET)    # m; plan must stay this far from every wall
        self.declare_parameter("robot_start_x", START_X)
        self.declare_parameter("robot_start_y", START_Y)
        self.declare_parameter("robot_start_yaw", START_YAW)

        g = self.get_parameter
        self.bot = g("bot_name").value
        self.control_hz = g("control_hz").value
        self.k1 = g("k1").value
        self.k2 = g("k2").value
        self.offset = g("l").value
        self.v_max = g("v_max").value
        self.w_max = g("w_max").value
        self.half_sep = g("wheel_separation").value / 2.0
        self.wheel_max = g("wheel_max").value
        self.plan_timeout = g("plan_timeout").value
        self.turn_in_place_angle = g("turn_in_place_angle").value
        self.k_turn = g("k_turn").value
        self.odom_frame = g("odom_frame").value
        self.base_frame = g("base_frame").value
        self.arena_guard = g("arena_guard").value
        if not self.arena_guard: raise ValueError("V7 requires arena_guard=true")
        self.footprint_radius = g("footprint_radius").value
        self.inner_wheel_min = g("inner_wheel_min").value
        self.arena_width = g("arena_width").value
        self.arena_height = g("arena_height").value
        self.arena_margin = g("arena_margin").value
        self.start_x = g("robot_start_x").value
        self.start_y = g("robot_start_y").value
        self.start_yaw = g("robot_start_yaw").value
        self.hard_wall_margin = g("hard_wall_margin").value
        self.tf_timeout = g("tf_timeout").value
        self.nominal_accel = g("nominal_accel").value
        self.angular_accel = g("nominal_angular_accel").value
        self.scan_timeout = g("scan_timeout").value
        self.braking_latency = g("braking_latency").value
        positive = (self.control_hz, self.k1, self.k2, self.offset, self.v_max,
                    self.w_max, self.half_sep, self.wheel_max, self.plan_timeout,
                    self.turn_in_place_angle, self.k_turn, self.tf_timeout,
                    self.arena_width, self.arena_height, self.hard_wall_margin,
                    self.nominal_accel, self.braking_latency, self.angular_accel, self.scan_timeout)
        if not all(math.isfinite(v) and v > 0.0 for v in positive):
            raise ValueError('invalid actuator parameters')
        if not all(math.isfinite(v) for v in (self.start_x,self.start_y,self.start_yaw,self.arena_margin)):
            raise ValueError('invalid arena calibration')
        if not (0.0 <= self.arena_margin <= self.hard_wall_margin < min(self.arena_width,self.arena_height)/2):
            raise ValueError('invalid arena margins')
        if self.wheel_max > .22 or self.v_max > .22 or self.w_max > 2.84:
            raise ValueError("configured limits exceed Burger design envelope")
        if not 0.0 <= self.inner_wheel_min < self.wheel_max/2 or not self.offset < self.footprint_radius <= self.hard_wall_margin:
            raise ValueError("invalid footprint or inner wheel limit")
        self.gain = np.diag([self.k1, self.k2])

        # must match game_node's latched QoS or a late start never sees role/state
        latched = QoSProfile(depth=1)
        latched.durability = DurabilityPolicy.TRANSIENT_LOCAL

        # publishers
        # cmd_vel is the robot hardware topic (plain name from bringup)
        self.pub_cmd = self.create_publisher(Twist, "cmd_vel", 10)
        self.pub_applied = self.create_publisher(Twist, f"{self.bot}/applied_cmd", 10)
        self.pub_result = self.create_publisher(String, f"{self.bot}/maneuver_result", 10)
        self.create_subscription(String, f"{self.bot}/maneuver", self.on_maneuver, latched)
        self.create_subscription(LaserScan, "scan", self.on_scan, qos_profile_sensor_data)

        # subscribers (callbacks only store the latest message)
        self.create_subscription(String, f"{self.bot}/role", self.on_role, latched)
        self.create_subscription(String, "game/state", self.on_state, latched)
        self.create_subscription(Path, f"{self.bot}/plan", self.on_plan, 10)
        self.create_subscription(Odometry,"odom",self.on_odom,qos_profile_sensor_data)
        # TF
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # runtime state
        self.role = "idle"
        self.state = "IDLE"
        self.plan = None
        self.plan_rx_time = None
        self.measured_twist = None
        self.odom_rx_time = None
        self.velocity_estimator=PoseVelocity()
        self.previous_cmd=(0.,0.)
        self.scan=None
        self.request=None
        self.request_time=None
        self.action_started=False
        self.action=None
        self.action_id=None
        self.completed_ids=set()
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
            # Preserve a valid evader trajectory across separation -> hold -> playing.
            if not (can_move(self.state,self.role) and can_move(msg.data,self.role)):
                self.plan = None
                self.plan_rx_time = None
            if self.state in ('TAG','RESETTING'):
                if self.action_id: self.completed_ids.add(self.action_id)
                self.action=None; self.action_id=None
        self.state = msg.data

    def on_plan(self, msg):
        self.plan = msg
        self.plan_rx_time = self.get_clock().now()

        self.get_logger().info(
            f"PATH RX: {len(msg.poses)} poses | "
            f"State: {self.state} | Role: {self.role}",
            throttle_duration_sec=0.5
        )

    def on_odom(self,msg):
        p,q=msg.pose.pose.position,msg.pose.pose.orientation
        now=self.get_clock().now()
        stamp=Time.from_msg(msg.header.stamp).nanoseconds
        if (msg.header.frame_id!=self.odom_frame or not all(map(math.isfinite,(p.x,p.y,q.x,q.y,q.z,q.w)))
                or q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w<1e-8
                or not -0.10<=(now.nanoseconds-stamp)*1e-9<=self.tf_timeout):
            self.measured_twist=None; return
        self.measured_twist=self.velocity_estimator.update(stamp*1e-9,p.x,p.y,yaw_from_quaternion(q.x,q.y,q.z,q.w))
        self.odom_rx_time=now

    def on_scan(self,msg):
        self.scan=msg

    def scan_points(self):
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
            pose=self.get_pose()
            if pose is None: return None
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
                pose=self.get_pose()
                if pose is None: return None
                cs,sn=math.cos(pose[2]),math.sin(pose[2])
                return (world-np.array(pose[:2]))@np.array([[cs,-sn],[sn,cs]])
            except tf2_ros.TransformException: return None

    def on_maneuver(self,msg):
        try: req=json.loads(msg.data)
        except (ValueError,TypeError): return
        self.request=req if isinstance(req,dict) else None
        self.request_time=self.get_clock().now()

    def finish_action(self,status,reason=''):
        self.stop()
        if self.action_id:
            self.pub_result.publish(String(data=json.dumps({'id':self.action_id,'status':status,'reason':reason})))
            self.completed_ids.add(self.action_id)
        self.action=None; self.action_id=None

    def fresh_twist(self):
        return self.measured_twist is not None and self.odom_rx_time is not None and 0<=(self.get_clock().now()-self.odom_rx_time).nanoseconds*1e-9<=self.tf_timeout

    def guard_command(self,pose,v,w,points):
        if not self.fresh_twist() or points is None: return None
        ax,ay=odom_to_arena(pose[0],pose[1],self.start_x,self.start_y,self.start_yaw)
        ap=(ax,ay,pose[2]+self.start_yaw)
        if wall_distance(ax,ay,self.arena_width,self.arena_height)<self.footprint_radius-1e-9: return None
        mv,mw=self.measured_twist
        if not wall_command_ok(ap,mv,mw,0.,self.nominal_accel,self.braking_latency,(self.arena_width,self.arena_height),self.footprint_radius): return None
        if not scan_arc_safe(points,mv,mw,self.footprint_radius,0.,self.braking_latency,self.nominal_accel): return None
        v,w=safe_wall_command(ap,v,w,1/self.control_hz,self.nominal_accel,self.braking_latency,
             (self.arena_width,self.arena_height),self.hard_wall_margin,self.footprint_radius,self.half_sep,self.inner_wheel_min)
        if not scan_arc_safe(points,v,w,self.footprint_radius,1/self.control_hz,self.braking_latency,self.nominal_accel): return None
        return v,w

    def special_tick(self):
        # All special movement is issued by the same sole cmd_vel publisher.
        if self.count_publishers('game/state')==0 or self.count_publishers(f'{self.bot}/maneuver')==0:
            self.stop(); return
        if self.request_time is None or not 0<=(self.get_clock().now()-self.request_time).nanoseconds*1e-9<=0.5:
            self.stop();return
        req=self.request or {}
        kind='spin' if self.state=='TAG' else 'reset'
        token=req.get('id')
        if not isinstance(token,str) or token in self.completed_ids or req.get('kind')!=kind:
            self.stop(); return
        if self.action_id!=token:
            self.stop(); self.action_id=token
            self.action_started=False
            try: self.action=Maneuver(kind,req.get('pose'))
            except (ValueError,TypeError,AttributeError):
                self.finish_action('failed','invalid maneuver request'); return
        pose=self.get_pose()
        if pose is None or not self.fresh_twist(): self.stop(); return
        # Check before advancing the spin/settle state; blocked movement does
        # not count as completing a maneuver.
        points=self.scan_points()
        if self.guard_command(pose,0.,0.,points) is None:
            self.get_logger().warn('MANEUVER blocked: scan, wall or velocity guard',throttle_duration_sec=1.0)
            self.stop(); return
        v,w,status=self.action.step(pose,self.measured_twist)
        if status!='running':
            self.finish_action(status,'pose tolerance or spin drift'); return
        if abs(v)+abs(w)<1e-10:
            self.stop(); return
        from tag_game.motion_model import ramp_twist
        v,w=limit_twist(v,w,self.v_max,self.w_max,self.half_sep,self.wheel_max)
        v,w=ramp_twist(*self.previous_cmd,v,w,self.nominal_accel,self.angular_accel,1/self.control_hz)
        # Spin is exactly zero linear command; don't let previous translation
        # leak into it. Wait for measured rest in Maneuver.step first.
        if kind=='spin': v=0.
        if self.action.stage=='heading': v=0.
        safe=self.guard_command(pose,float(v),float(w),points)
        if safe is None:
            self.get_logger().warn('MANEUVER blocked: unsafe requested arc',throttle_duration_sec=1.0)
            self.stop(); return
        if self.action.kind=='spin':
            self.get_logger().info(f'TAG SPIN: {math.degrees(self.action.angle):.1f}/360 deg',throttle_duration_sec=0.5)
        else:
            self.get_logger().info(f'RETURN HOME: error={np.linalg.norm(self.action.goal[:2]-np.asarray(pose[:2])):.3f} m',throttle_duration_sec=0.5)
        self.publish_cmd(*safe)
        if not self.action_started and (abs(safe[0])>0.005 or abs(safe[1])>0.05):
            self.action_started=True
            self.pub_result.publish(String(data=json.dumps({'id':self.action_id,'status':'started'})))

    # checks
    def should_move(self):
        """True only if PLAYING (pursuer/evader), or HOLD and we are the evader."""
        return (can_move(self.state, self.role)
                and self.count_publishers('game/state') > 0
                and self.count_publishers(f'{self.bot}/role') > 0)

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
        stamp = Time.from_msg(self.plan.header.stamp).nanoseconds
        stamp_age = (self.get_clock().now().nanoseconds - stamp) * 1e-9
        return -0.10 <= stamp_age <= self.plan_timeout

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

        age = (self.get_clock().now().nanoseconds - Time.from_msg(tf.header.stamp).nanoseconds)*1e-9
        t = tf.transform.translation
        q = tf.transform.rotation
        if (not -0.10 <= age <= self.tf_timeout
                or not all(map(math.isfinite, (t.x,t.y,q.x,q.y,q.z,q.w)))
                or q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w < 1e-8):
            self.get_logger().warn('STOP: stale or invalid TF', throttle_duration_sec=0.5)
            return None
        return t.x, t.y, yaw_from_quaternion(q.x, q.y, q.z, q.w)

    # output
    def publish_cmd(self, v, omega):
        msg = Twist()
        msg.linear.x = float(v)
        msg.angular.z = float(omega)
        self.pub_cmd.publish(msg)
        self.pub_applied.publish(msg)
        self.previous_cmd=(float(v),float(omega))

    def stop(self):
        self.publish_cmd(0.0, 0.0)

    # control loop
    def tick(self):
        if self.state in ("TAG","RESETTING"):
            self.special_tick(); return
        # 1. game gate + fresh plan
        if not self.should_move():
            self.get_logger().info(
                f"WAIT: state={self.state}, role={self.role}",
                throttle_duration_sec=2.0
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

        if (not all(map(math.isfinite, xs+ys+times))
                or any(p.header.frame_id != self.odom_frame for p in self.plan.poses)):
            self.get_logger().warn('STOP: invalid waypoint', throttle_duration_sec=0.5)
            self.stop()
            return

        # References are offset points, not the axle. Reject malformed
        # references outside the grid, but never stop merely because an
        # offset point approaches a wall while the axle can safely pivot.
        if self.arena_guard:
            if (self.measured_twist is None or self.odom_rx_time is None or
                    not 0 <= (self.get_clock().now()-self.odom_rx_time).nanoseconds*1e-9 <= self.tf_timeout):
                self.get_logger().warn('STOP: stale measured twist', throttle_duration_sec=0.5)
                self.stop()
                return
            ax,ay = odom_to_arena(x,y,self.start_x,self.start_y,self.start_yaw)
            if wall_distance(ax,ay,self.arena_width,self.arena_height) < self.footprint_radius-1e-9:
                self.get_logger().warn('STOP: footprint outside grid; recalibrate', throttle_duration_sec=0.5)
                self.stop()
                return
            mv,mw = self.measured_twist
            if not wall_command_ok((ax,ay,theta+self.start_yaw),mv,mw,0.,self.nominal_accel,
                    self.braking_latency,(self.arena_width,self.arena_height),self.footprint_radius):
                self.get_logger().warn('STOP: measured motion risks footprint crossing',throttle_duration_sec=0.5)
                self.stop()
                return
            if any(wall_distance(*odom_to_arena(px,py,self.start_x,self.start_y,self.start_yaw),
                                 self.arena_width,self.arena_height)<-1e-9 for px,py in zip(xs,ys)):
                self.get_logger().warn('STOP: reference outside arena', throttle_duration_sec=0.5)
                self.stop()
                return

        timed = len(times) > 1 and all(t1 > t0 for t0, t1 in zip(times, times[1:]))
        if timed:
            now = self.get_clock().now().nanoseconds * 1e-9
            xd, yd, xd_dot, yd_dot = sample_plan(times, xs, ys, now)
        elif len(times) == 1 or all(t == times[0] for t in times):
            # Preserve the geometric/Bezier pivot fallback with equal stamps.
            xd, yd, xd_dot, yd_dot = xs[-1], ys[-1], 0.0, 0.0
        else:
            self.get_logger().warn('STOP: nonmonotonic waypoint timestamps', throttle_duration_sec=0.5)
            self.stop()
            return

        # 4/5. Identical shared controller and wheel saturation used by V6 rollouts.
        v, omega = map(float, limited_tracking(
            (x,y,theta), (xd,yd), (xd_dot,yd_dot), self.gain, self.offset,
            self.v_max, self.w_max, self.half_sep, self.wheel_max,
            self.turn_in_place_angle, self.k_turn, self.inner_wheel_min,
            *self.previous_cmd,self.nominal_accel,self.angular_accel,1/self.control_hz))
        if not all(map(math.isfinite, (v, omega))):
            self.stop()
            return

        # Final live wall + independent lidar safety interlock. Safety stops
        # bypass rate limiting and immediately reset the previous command.
        safe=self.guard_command(pose,v,omega,self.scan_points())
        if safe is None:
            self.get_logger().warn('STOP: live wall/scan/odometry guard',throttle_duration_sec=0.5)
            self.stop(); return
        v,omega=safe

        self.get_logger().info(
            f"CONTROL: v={v:.3f}, omega={omega:.3f} | "
            f"Robot=({x:.3f}, {y:.3f}, {theta:.3f}) | "
            f"Goal=({xd:.3f}, {yd:.3f})",
            throttle_duration_sec=0.5
        )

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
        if rclpy.ok():
            node.stop()  # best effort; hardware watchdog is still required
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()