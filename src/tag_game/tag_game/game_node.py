#!/usr/bin/env python3
"""
game_node.py -- the referee for Robot Tag.

This node is a pure state machine. It takes in a single scalar `range_to_opponent`
(the distance between the two bots) plus manual commands, decides when a tag happens,
swaps roles, and tells the rest of the system what mode to be in.

Interfaces
----------
Subscribes:
  range_to_opponent (std_msgs/Float32)  distance between the two bots, meters
  game/command      (std_msgs/String)   "start" | "stop"

Publishes:
  game/state     (std_msgs/String)  current state (see State enum)
  <bot_a>/role   (std_msgs/String)  "pursuer" | "evader" | "idle"
  <bot_b>/role   (std_msgs/String)  "pursuer" | "evader" | "idle"
  game/tag_event (std_msgs/String)  fires the instant a tag lands
  game/score     (std_msgs/String)  e.g. "tyler:3 tb2:1"

"""

from enum import Enum

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy
from std_msgs.msg import String, Float32


class State(Enum):
    IDLE = "IDLE"            # waiting for "start"
    HOLD = "HOLD"            # pursuer frozen, evader gets a head start, no tagging
    PLAYING = "PLAYING"      # pursuer chases, evader flees; tag checked here
    TAG = "TAG"              # a tag just landed
    GAME_OVER = "GAME_OVER"  # stopped, or a win condition was met
    ERROR = "ERROR"          # a fault (e.g. lost sensing); "start" clears it


class GameNode(Node):
    def __init__(self):
        super().__init__("game_node")

        # parameters
        self.declare_parameter("bot_a", "tyler")
        self.declare_parameter("bot_b", "tb2")
        self.declare_parameter("first_pursuer", "tyler")
        self.declare_parameter("tag_radius", 0.25)         # meters
        self.declare_parameter("hold_sec", 3.0)            # head start after start / each tag
        self.declare_parameter("tick_hz", 20.0)            # state-machine rate
        self.declare_parameter("range_timeout_sec", 1.0)   # watcher on sensing
        self.declare_parameter("tags_to_win", 0)           # 0 = endless

        g = self.get_parameter
        self.bot_a = g("bot_a").value
        self.bot_b = g("bot_b").value
        self.first_pursuer = g("first_pursuer").value
        self.tag_radius = g("tag_radius").value
        self.hold_sec = g("hold_sec").value
        self.tick_hz = g("tick_hz").value
        self.range_timeout_sec = g("range_timeout_sec").value
        self.tags_to_win = g("tags_to_win").value

        if self.first_pursuer not in (self.bot_a, self.bot_b):
            self.get_logger().warn(
                f"first_pursuer '{self.first_pursuer}' is not {self.bot_a}/{self.bot_b}; "
                f"defaulting to {self.bot_a}."
            )
            self.first_pursuer = self.bot_a

        # QoS so a node that starts late still gets current role/state
        latched = QoSProfile(depth=1)
        latched.durability = DurabilityPolicy.TRANSIENT_LOCAL

        # publishers 
        self.pub_state = self.create_publisher(String, "game/state", latched)
        self.pub_role_a = self.create_publisher(String, f"{self.bot_a}/role", latched)
        self.pub_role_b = self.create_publisher(String, f"{self.bot_b}/role", latched)
        self.pub_score = self.create_publisher(String, "game/score", latched)
        self.pub_tag = self.create_publisher(String, "game/tag_event", 10)

        # subscribers
        self.create_subscription(Float32, "range_to_opponent", self.on_range, 10)
        self.create_subscription(String, "game/command", self.on_command, 10)

        # runtime state
        self.state = State.IDLE
        self.state_since = self.now()
        self.latest_range = None 
        self.last_range_time = None
        self.pursuer = self.first_pursuer
        self.score = {self.bot_a: 0, self.bot_b: 0}

        self.publish_state()
        self.publish_roles()
        self.publish_score()

        self.create_timer(1.0 / float(self.tick_hz), self.tick)
        self.get_logger().info(
            f"game_node up. bots={self.bot_a}/{self.bot_b}, "
            f"tag_radius={self.tag_radius} m. Send 'start' on game/command."
        )

    # time helpers
    def now(self):
        return self.get_clock().now()

    def elapsed(self):
        """Seconds since we entered the current state."""
        return (self.now() - self.state_since).nanoseconds * 1e-9

    def the_other(self, bot):
        return self.bot_b if bot == self.bot_a else self.bot_a

    # transitions 
    def set_state(self, new_state, reason=""):
        if new_state == self.state:
            return
        self.get_logger().info(
            f"{self.state.value} -> {new_state.value}" + (f"  ({reason})" if reason else "")
        )
        self.state = new_state
        self.state_since = self.now()
        self.publish_state()
        self.publish_roles()

    # publishing 
    def publish_state(self):
        self.pub_state.publish(String(data=self.state.value))

    def publish_roles(self):
        if self.state in (State.HOLD, State.PLAYING, State.TAG):
            evader = self.the_other(self.pursuer)
            roles = {self.pursuer: "pursuer", evader: "evader"}
        else:
            roles = {self.bot_a: "idle", self.bot_b: "idle"}
        self.pub_role_a.publish(String(data=roles[self.bot_a]))
        self.pub_role_b.publish(String(data=roles[self.bot_b]))

    def publish_score(self):
        self.pub_score.publish(String(
            data=f"{self.bot_a}:{self.score[self.bot_a]} "
                 f"{self.bot_b}:{self.score[self.bot_b]}"
        ))

    # callbacks 
    def on_range(self, msg):
        self.latest_range = msg.data
        self.last_range_time = self.now()

    def on_command(self, msg):
        cmd = msg.data.strip().lower()
        if cmd == "start":
            if self.state in (State.IDLE, State.GAME_OVER, State.ERROR):
                self.score = {self.bot_a: 0, self.bot_b: 0}
                self.pursuer = self.first_pursuer
                self.publish_score()
                self.set_state(State.HOLD, "start")
            else:
                self.get_logger().warn(
                    f"ignoring 'start': a game is already running ({self.state.value}). "
                    f"Send 'stop' first."
                )
        elif cmd == "stop":
            self.set_state(State.GAME_OVER, "stop command")
        else:
            self.get_logger().warn(f"unknown command: '{cmd}' (use 'start' or 'stop')")

    # the state machine 
    def tick(self):
        if self.state == State.HOLD:
            if self.elapsed() >= self.hold_sec:
                self.set_state(State.PLAYING, "hold done")

        elif self.state == State.PLAYING:
            if self.last_range_time is not None:
                stale = (self.now() - self.last_range_time).nanoseconds * 1e-9
                if stale > self.range_timeout_sec:
                    self.set_state(State.ERROR, "lost sensing (range went stale)")
                    return
            if self.latest_range is not None and self.latest_range < self.tag_radius:
                self.do_tag()

        elif self.state == State.TAG:
            self.set_state(State.HOLD, "evader head start")


    def do_tag(self):
        tagger = self.pursuer
        tagged = self.the_other(tagger)
        self.score[tagger] += 1
        self.get_logger().info(
            f"TAG! {tagger} tagged {tagged} at {self.latest_range:.2f} m  "
            f"[{self.bot_a}:{self.score[self.bot_a]} {self.bot_b}:{self.score[self.bot_b]}]"
        )
        self.pub_tag.publish(String(data=f"{tagger} tagged {tagged}"))
        self.publish_score()
        self.set_state(State.TAG, f"{tagger} tagged {tagged}")

        if self.tags_to_win > 0 and self.score[tagger] >= self.tags_to_win:
            self.set_state(State.GAME_OVER, f"{tagger} wins")
            return

        self.pursuer = tagged
        self.publish_roles()


def main(args=None):
    rclpy.init(args=args)
    node = GameNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
