#!/usr/bin/env python3
"""TurtleTag V1.0: geometric pursuit/evasion paths in the odom frame.

Both waypoints have the same stamp, selecting the actuation node's
untimed goal-tracking mode. No velocity commands are generated here.
Missing, invalid or stale inputs result in an empty path. No collision or wall checks.

Split of work: this node decides WHERE (game gate, goal, standoff) and publishes
an empty path whenever the robot shouldn't move; actuation_node decides HOW.
Robot pose comes from TF (odom -> base_footprint), the same source actuation uses.
"""

import math

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy
from rclpy.time import Time
from geometry_msgs.msg import PointStamped, PoseStamped
from nav_msgs.msg import Path
from std_msgs.msg import String
import tf2_ros

from tag_game.common import can_move, yaw_from_quaternion


# Match sense_opponent.py for the robot being controlled.
ROBOT_START_X = 1.0     # TEST: robot centred in a 2x2 m arena (was 0.15)
ROBOT_START_Y = 1.0     # TEST: (was 0.15)
ROBOT_START_YAW = 0.0

PATH_LENGTH = 0.5       # meters
STANDOFF = 0.1          # meters; pursuer aims this far short of the opponent
PLANNING_RATE = 10.0   # Hz
SENSOR_TIMEOUT = 1.0   # seconds since opponent message reception (lidar ~5 Hz)


def arena_to_odom(x, y, start_x, start_y, start_yaw):
    """Transform a point from arena coordinates into odom coordinates."""
    dx = x - start_x
    dy = y - start_y
    c = math.cos(start_yaw)
    s = math.sin(start_yaw)
    return c * dx + s * dy, -s * dx + c * dy


def calculate_goal(robot_x, robot_y, opponent_x, opponent_y, role):
    """Return (goal_x, goal_y, goal_yaw), or None if no direction exists."""
    dx = opponent_x - robot_x
    dy = opponent_y - robot_y
    distance = math.hypot(dx, dy)
    if not math.isfinite(distance) or distance < 1e-6:
        return None

    if role == 'pursuer':
        # within STANDOFF the goal is the robot's own position -> hold still
        length = min(PATH_LENGTH, max(0.0, distance - STANDOFF))
    elif role == 'evader':
        dx, dy = -dx, -dy
        length = PATH_LENGTH
    else:
        return None

    goal_x = robot_x + length * dx / distance
    goal_y = robot_y + length * dy / distance
    return goal_x, goal_y, math.atan2(dy, dx)


class PathPlanningNode(Node):
    def __init__(self):
        super().__init__('path_planning_node')

        self.declare_parameter('bot_name', 'tyler')
        self.declare_parameter('odom_frame', 'odom')
        self.declare_parameter('base_frame', 'base_footprint')
        self.declare_parameter('robot_start_x', ROBOT_START_X)
        self.declare_parameter('robot_start_y', ROBOT_START_Y)
        self.declare_parameter('robot_start_yaw', ROBOT_START_YAW)
        self.bot = self.get_parameter('bot_name').value
        self.odom_frame = self.get_parameter('odom_frame').value
        self.base_frame = self.get_parameter('base_frame').value
        self.start_x = self.get_parameter('robot_start_x').value
        self.start_y = self.get_parameter('robot_start_y').value
        self.start_yaw = self.get_parameter('robot_start_yaw').value

        self.opponent_position = None
        self.last_opponent_time = None
        self.game_state = 'IDLE'
        self.role = 'idle'

        game_qos = QoSProfile(depth=1)
        game_qos.durability = DurabilityPolicy.TRANSIENT_LOCAL

        # robot pose from TF, same as actuation_node
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.create_subscription(
            PointStamped, 'opponent_position',
            self.opponent_callback, 10)
        self.create_subscription(
            String, '/game/state', self.game_state_callback, game_qos)
        self.create_subscription(
            String, f'/{self.bot}/role', self.role_callback, game_qos)

        self.path_pub = self.create_publisher(Path, f'/{self.bot}/plan', 10)
        self.create_timer(1.0 / PLANNING_RATE, self.planning_callback)
        self.get_logger().info(f'Path planning node started for {self.bot}')

    def get_pose(self):
        """Look up odom -> base_footprint. Returns (x, y, yaw) or None."""
        try:
            tf = self.tf_buffer.lookup_transform(
                self.odom_frame, self.base_frame, Time())
        except tf2_ros.TransformException as e:
            self.get_logger().warn(
                f'no transform {self.odom_frame} -> {self.base_frame}: {e}',
                throttle_duration_sec=2.0)
            return None
        t = tf.transform.translation
        q = tf.transform.rotation
        return t.x, t.y, yaw_from_quaternion(q.x, q.y, q.z, q.w)

    def opponent_callback(self, msg):
        if msg.header.frame_id != 'arena':
            self.opponent_position = None
            return

        self.opponent_position = arena_to_odom(
            msg.point.x, msg.point.y,
            self.start_x, self.start_y, self.start_yaw)
        self.last_opponent_time = self.get_clock().now()

    def game_state_callback(self, msg):
        self.game_state = msg.data

    def role_callback(self, msg):
        self.role = msg.data

    def create_waypoint(self, x, y, yaw, header):
        waypoint = PoseStamped()
        waypoint.header = header
        waypoint.pose.position.x = float(x)
        waypoint.pose.position.y = float(y)
        waypoint.pose.position.z = 0.0
        waypoint.pose.orientation.z = math.sin(yaw / 2.0)
        waypoint.pose.orientation.w = math.cos(yaw / 2.0)
        return waypoint

    def planning_callback(self):
        now = self.get_clock().now()
        path = Path()
        path.header.stamp = now.to_msg()
        path.header.frame_id = self.odom_frame

        if not can_move(self.game_state, self.role):
            self.path_pub.publish(path)
            return

        robot_pose = self.get_pose()
        if robot_pose is None or self.opponent_position is None:
            self.path_pub.publish(path)
            return

        opponent_age = (now - self.last_opponent_time).nanoseconds * 1e-9
        if not 0.0 <= opponent_age <= SENSOR_TIMEOUT:

            self.get_logger().warn(
                f"STALE DATA: opponent_age={opponent_age:.3f}s",
                throttle_duration_sec=0.5
            )

            self.path_pub.publish(path)
            return

        robot_x, robot_y, robot_yaw = robot_pose
        opponent_x, opponent_y = self.opponent_position
        if not all(math.isfinite(value) for value in (
                robot_x, robot_y, robot_yaw, opponent_x, opponent_y)):
            self.path_pub.publish(path)
            return

        goal = calculate_goal(
            robot_x, robot_y, opponent_x, opponent_y, self.role)
        if goal is None:
            self.path_pub.publish(path)
            return

        # Identical stamps intentionally select untimed goal tracking.
        path.poses = [
            self.create_waypoint(robot_x, robot_y, robot_yaw, path.header),
            self.create_waypoint(*goal, path.header),
        ]
        self.path_pub.publish(path)


def main(args=None):
    rclpy.init(args=args)
    node = PathPlanningNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            path = Path()
            path.header.frame_id = node.odom_frame
            path.header.stamp = node.get_clock().now().to_msg()
            node.path_pub.publish(path)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
