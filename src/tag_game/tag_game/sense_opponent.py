#!/usr/bin/env python3
"""
opponent_detector.py

Senses opponent from lidar data using the following steps:

  1. Take in raw lidar data (sensor_msgs/LaserScan).
  2. Discard every point that falls outside the game arena, using this robot's
     live pose so the filter moves as the robot moves.
  3. Publish the median of the remaining points as the opponent's position.

  To use just make sure parameters are set so the "game arena" is where you want
  it to be, and NOTHING besides opponent turtlebot is inside.

  Additional functionality to improve results can be added once tested.

Frames
------
Arena frame: origin at one corner of the arena, +x along the arena width,
+y along the arena height, units in meters.

The pose topic is assumed to come from another node and to report this robot's
pose in its own odometry frame (i.e. at the spot where the robot
was placed).
    -> Probably can have SLAM running or whatever just to make sure we know
       where turtlebot is relative to starting position at all times :)
ROBOT_START parameters can be changed to change where robot starts in arena frame
"""

import math

import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float32

# --------------------------------------------------------------------------- #
# Global configuration
# --------------------------------------------------------------------------- #

# Arena size (meters). Arena spans x in [0, ARENA_WIDTH], y in [0, ARENA_HEIGHT].
ARENA_WIDTH = 2.0     # TEST: 2x2 m arena centred on the robot (was 4.0, then 1.0)
ARENA_LENGTH = 2.0    # TEST: (was 4.0, then 1.0)

# Where this TurtleBot is placed relative to the arena boundaries (arena frame),
# i.e. its pose at the moment its odometry reads (0, 0, 0).
ROBOT_START_X = 0.0      # meters from the x = 0 boundary  (TEST: was 0.5, then 0.15)
ROBOT_START_Y = 0.0      # meters from the y = 0 boundary  (TEST: was 0.5, then 0.15)
# ^ must match ROBOT_START_X/Y in path_planning_node.py (or its robot_start_x/y params)
ROBOT_START_YAW = 0.0    # radians, heading relative to the arena +x axis

# Each arena boundary is pulled inward by this much before filtering. Without
# it, the lidar returns from the arena walls themselves sit right on the
# boundary and would be kept (or flicker in and out) because of noise/drift.
WALL_MARGIN = 0.00

# Topics
SCAN_TOPIC = 'scan'
POSE_TOPIC = 'odom'
OPPONENT_TOPIC = 'opponent_position'

ARENA_FRAME_ID = 'arena'


class OpponentDetector(Node):
    def __init__(self):
        super().__init__('opponent_detector')

        # Arena and start pose. Defaults are the constants above; the launch
        # file overrides them so every node uses the same numbers.
        # self.declare_parameter('arena_width', ARENA_WIDTH)
        # self.declare_parameter('arena_height', ARENA_LENGTH)
        # self.declare_parameter('robot_start_x', ROBOT_START_X)
        # self.declare_parameter('robot_start_y', ROBOT_START_Y)
        # self.declare_parameter('robot_start_yaw', ROBOT_START_YAW)
        # self.declare_parameter('wall_margin', WALL_MARGIN)
        # g = self.get_parameter
        # self.width = g('arena_width').value
        # self.length = g('arena_height').value
        # self.start_x = g('robot_start_x').value
        # self.start_y = g('robot_start_y').value
        # self.start_yaw = g('robot_start_yaw').value
        # self.wall_margin = g('wall_margin').value

        # Init _pose
        self._pose = None
        self._pose_rx_time = None
        # Create subscribers/publishers
        self.create_subscription(
            Odometry, POSE_TOPIC, self._pose_callback, qos_profile_sensor_data)
        self.create_subscription(
            LaserScan, SCAN_TOPIC, self._scan_callback, qos_profile_sensor_data)
        self._publisher = self.create_publisher(PointStamped, OPPONENT_TOPIC, 10)
        self.range_publisher = self.create_publisher(Float32, "range_to_opponent", 10)

    # ------------------------------------------------------------------ #
    # Own pose -> arena frame
    # ------------------------------------------------------------------ #
    def _pose_callback(self, msg: Odometry):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw_odom = math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z))

        c, s = math.cos(ROBOT_START_YAW), math.sin(ROBOT_START_YAW)
        x = ROBOT_START_X + c * p.x - s * p.y
        y = ROBOT_START_Y + s * p.x + c * p.y
        self._pose = (x, y, ROBOT_START_YAW + yaw_odom)
        self._pose_rx_time = self.get_clock().now()

    # ------------------------------------------------------------------ #
    # Lidar -> opponent position
    # ------------------------------------------------------------------ #
    def _scan_callback(self, scan: LaserScan):
        ## Clean up Lidar Data
        # ranges: distance measurements of lidar data
        # angles: angles of measurements relative to heading
        ranges = np.asarray(scan.ranges, dtype=np.float64)
        angles = scan.angle_min + np.arange(ranges.size) * scan.angle_increment
        valid = (np.isfinite(ranges)
                 & (ranges >= scan.range_min)
                 & (ranges <= scan.range_max))
        ranges = ranges[valid]
        angles = angles[valid]

        if ranges.size == 0:
            return  # no usable scan; downstream freshness watchdog stops motion

        # Opponent detection requires current odometry.
        if self._pose is None or self._pose_rx_time is None:
            return
        age = (self.get_clock().now() - self._pose_rx_time).nanoseconds * 1e-9
        if not 0.0 <= age <= 0.5 or not all(map(math.isfinite, self._pose)):
            return
        robot_x, robot_y, robot_yaw = self._pose

        # Robot frame -> arena frame
        world_angles = robot_yaw + angles
        xs = robot_x + ranges * np.cos(world_angles)
        ys = robot_y + ranges * np.sin(world_angles)

        # Keep only points inside the boundaries
        inside = ((xs >= WALL_MARGIN) & (xs <= ARENA_WIDTH - WALL_MARGIN)
                  & (ys >= WALL_MARGIN) & (ys <= ARENA_LENGTH - WALL_MARGIN))
        xs = xs[inside]
        ys = ys[inside]

        if xs.size == 0:
            self.get_logger().warn(
                'No lidar points inside the arena; not publishing.',
                throttle_duration_sec=5.0)
            return

        # Take median of remaining points
        out = PointStamped()
        out.header.stamp = scan.header.stamp
        out.header.frame_id = ARENA_FRAME_ID
        out.point.x = float(np.median(xs))
        out.point.y = float(np.median(ys))
        out.point.z = 0.0
        self._publisher.publish(out)

        # Publish ranges
        dist = np.hypot(
            out.point.x - robot_x,
            out.point.y - robot_y
        )
        self.range_publisher.publish(Float32(data=float(dist)))


def main(args=None):
    rclpy.init(args=args)
    node = OpponentDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()