#!/usr/bin/env python3
"""
mock_range_publisher.py -- fake sensing so you can test game_node with no hardware.

Publishes a wandering `range_to_opponent` (Float32) that smoothly closes in and
backs off, periodically dipping below the tag radius. Run it next to game_node
and you'll watch the referee tag, beep, swap roles, and cool down -- all on your
laptop, no robots, no lidar.

Later, the real lidar sensing node publishes `range_to_opponent` instead and you
delete this. game_node does not change.
"""

import math

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32


class MockRange(Node):
    def __init__(self):
        super().__init__("mock_range_publisher")
        self.declare_parameter("period_sec", 8.0)   # one close-in / back-off cycle
        self.declare_parameter("min_range", 0.2)     # closest approach (should trip a tag)
        self.declare_parameter("max_range", 2.5)     # farthest
        self.declare_parameter("rate_hz", 20.0)

        self.period = self.get_parameter("period_sec").value
        self.lo = self.get_parameter("min_range").value
        self.hi = self.get_parameter("max_range").value
        rate = self.get_parameter("rate_hz").value

        self.pub = self.create_publisher(Float32, "range_to_opponent", 10)
        self.t0 = self.get_clock().now()
        self.create_timer(1.0 / rate, self.tick)
        self.get_logger().info(
            f"mock range up: oscillating {self.lo}-{self.hi} m every {self.period}s."
        )

    def tick(self):
        t = (self.get_clock().now() - self.t0).nanoseconds * 1e-9
        # raised cosine: smoothly lo -> hi -> lo each period
        frac = 0.5 * (1.0 - math.cos(2.0 * math.pi * t / self.period))
        r = self.lo + (self.hi - self.lo) * frac
        self.pub.publish(Float32(data=float(r)))


def main(args=None):
    rclpy.init(args=args)
    node = MockRange()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()