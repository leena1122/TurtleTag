
#!/usr/bin/env python3
"""
path_planning_node.py

Basic pursuit and evasion path planning for TurtleTag.

Pursuer: moves directly toward the opponent.
Evader: moves directly away from the opponent.
"""

import math

import rclpy
from rclpy.node import Node
from rclpy.qos import (
    QoSProfile,
    DurabilityPolicy,
    qos_profile_sensor_data,
)

from geometry_msgs.msg import PointStamped, Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import String


# ---------------------------------------------------------------- #
# Global configuration
# ---------------------------------------------------------------- #

ROBOT_ID = "tyler"

# Initial robot pose in the arena frame.
# Must match the configuration in sense_opponent.py.
ROBOT_START_X = 0.5
ROBOT_START_Y = 0.5
ROBOT_START_YAW = 0.0

# Controller parameters
LINEAR_SPEED = 0.10          # m/s
MAX_ANGULAR_SPEED = 1.0     # rad/s
KP_HEADING = 1.5
HEADING_TOLERANCE = 0.15    # radians

PLANNING_RATE = 10.0        # Hz
SENSOR_TIMEOUT = 1.0       # seconds

# Topics
POSE_TOPIC = "odom"
OPPONENT_TOPIC = "opponent_position"
STATE_TOPIC = "/game/state"
ROLE_TOPIC = f"/{ROBOT_ID}/role"
COMMAND_TOPIC = "planned_cmd_vel"


class PathPlanningNode(Node):

    def __init__(self):
        super().__init__("path_planning_node")

        # Robot and opponent states
        self.robot_pose = None
        self.opponent_position = None

        self.last_pose_time = None
        self.last_opponent_time = None

        # Game information
        self.game_state = "IDLE"
        self.role = "idle"

        # Match the game node's latched QoS
        game_qos = QoSProfile(depth=1)
        game_qos.durability = DurabilityPolicy.TRANSIENT_LOCAL

        # Subscribers
        self.create_subscription(
            Odometry,
            POSE_TOPIC,
            self.pose_callback,
            qos_profile_sensor_data,
        )

        self.create_subscription(
            PointStamped,
            OPPONENT_TOPIC,
            self.opponent_callback,
            10,
        )

        self.create_subscription(
            String,
            STATE_TOPIC,
            self.game_state_callback,
            game_qos,
        )

        self.create_subscription(
            String,
            ROLE_TOPIC,
            self.role_callback,
            game_qos,
        )

        # Publisher
        self.cmd_pub = self.create_publisher(
            Twist,
            COMMAND_TOPIC,
            10,
        )

        # Planning timer
        self.create_timer(
            1.0 / PLANNING_RATE,
            self.planning_callback,
        )

        self.get_logger().info(
            f"Path planning node started for {ROBOT_ID}"
        )

    # ------------------------------------------------------------ #
    # Subscriber callbacks
    # ------------------------------------------------------------ #

    def pose_callback(self, msg):

        p = msg.pose.pose.position
        q = msg.pose.pose.orientation

        # Quaternion to odometry yaw
        yaw_odom = math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z),
        )

        # Odometry frame -> arena frame
        c = math.cos(ROBOT_START_YAW)
        s = math.sin(ROBOT_START_YAW)

        x = ROBOT_START_X + c * p.x - s * p.y
        y = ROBOT_START_Y + s * p.x + c * p.y
        yaw = ROBOT_START_YAW + yaw_odom

        self.robot_pose = (x, y, yaw)
        self.last_pose_time = self.get_clock().now()

    def opponent_callback(self, msg):

        # Sam's sensing node publishes in the arena frame
        if msg.header.frame_id != "arena":
            self.opponent_position = None
            return

        self.opponent_position = (
            msg.point.x,
            msg.point.y,
        )

        self.last_opponent_time = self.get_clock().now()

    def game_state_callback(self, msg):
        self.game_state = msg.data

    def role_callback(self, msg):
        self.role = msg.data

    # ------------------------------------------------------------ #
    # Path planning
    # ------------------------------------------------------------ #

    def planning_callback(self):

        # Default command is to stop
        cmd = Twist()

        # Check whether movement is permitted
        can_move = (
            self.game_state == "PLAYING"
            and self.role in ("pursuer", "evader")
        ) or (
            self.game_state == "HOLD"
            and self.role == "evader"
        )

        if not can_move:
            self.cmd_pub.publish(cmd)
            return

        # Check that sensing information is available
        if self.robot_pose is None or self.opponent_position is None:
            self.cmd_pub.publish(cmd)
            return

        # Check for stale sensor data
        now = self.get_clock().now()

        pose_age = (
            now - self.last_pose_time
        ).nanoseconds * 1e-9

        opponent_age = (
            now - self.last_opponent_time
        ).nanoseconds * 1e-9

        if pose_age > SENSOR_TIMEOUT or opponent_age > SENSOR_TIMEOUT:
            self.cmd_pub.publish(cmd)
            return

        # Get current robot and opponent positions
        robot_x, robot_y, robot_yaw = self.robot_pose
        opponent_x, opponent_y = self.opponent_position

        if not all(math.isfinite(value) for value in (
            robot_x, robot_y, robot_yaw,
            opponent_x, opponent_y,
        )):
            self.cmd_pub.publish(cmd)
            return

        # Direction toward opponent
        dx = opponent_x - robot_x
        dy = opponent_y - robot_y

        # Reverse direction when evading
        if self.role == "evader":
            dx = -dx
            dy = -dy

        # Desired direction is undefined at zero separation
        if math.hypot(dx, dy) < 1e-6:
            self.cmd_pub.publish(cmd)
            return

        # Calculate desired heading
        desired_yaw = math.atan2(dy, dx)

        # Calculate heading error and wrap to [-pi, pi]
        heading_error = desired_yaw - robot_yaw

        heading_error = math.atan2(
            math.sin(heading_error),
            math.cos(heading_error),
        )

        # Proportional angular velocity control
        angular_speed = KP_HEADING * heading_error

        # Limit angular velocity
        cmd.angular.z = max(
            -MAX_ANGULAR_SPEED,
            min(MAX_ANGULAR_SPEED, angular_speed),
        )

        # Drive forward only when facing the desired direction
        if abs(heading_error) <= HEADING_TOLERANCE:
            cmd.linear.x = LINEAR_SPEED
        else:
            cmd.linear.x = 0.0

        # Publish planned movement
        self.cmd_pub.publish(cmd)


def main(args=None):

    rclpy.init(args=args)
    node = PathPlanningNode()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        if rclpy.ok():
            node.cmd_pub.publish(Twist())

        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
