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
  game/command      (std_msgs/String)   "start" | "stop" | "reset"

Publishes:
  game/state     (std_msgs/String)  current state (see State enum)
  <bot_a>/role   (std_msgs/String)  "pursuer" | "evader" | "idle"
  <bot_b>/role   (std_msgs/String)  "pursuer" | "evader" | "idle"
  game/tag_event (std_msgs/String)  fires the instant a tag lands
  game/score     (std_msgs/String)  e.g. "tyler:3 tb2:1"

Calls (fire-and-forget, optional):
  <bot>/sound    (turtlebot3_msgs/srv/Sound)  buzzer, only for the bots in `sound_bots`:
                                              beeps when that bot tags, and when it is tagged

"""

from enum import Enum
import json
import uuid
from tag_game.common import yaw_from_quaternion
import math
from tag_game.motion_model import TAG_RADIUS

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, qos_profile_sensor_data
from nav_msgs.msg import Odometry
from std_msgs.msg import String, Float32

# TurtleBot3 buzzer service. Optional: if turtlebot3_msgs is not installed the game still
# runs, just silently.
try:
    from turtlebot3_msgs.srv import Sound
except ImportError:
    Sound = None


class State(Enum):
    IDLE = "IDLE"            # waiting for "start"
    HOLD = "HOLD"            # pursuer frozen, evader gets a head start, no tagging
    PLAYING = "PLAYING"      # pursuer chases, evader flees; tag checked here
    SEPARATING = "SEPARATING"  # wait for fresh release distance before hold
    RESETTING = "RESETTING"    # guarded return to recorded start pose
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
        self.declare_parameter("tag_radius", TAG_RADIUS)         # meters
        self.declare_parameter("hold_sec", 6.0)            # head start after start / each tag
        self.declare_parameter("tick_hz", 20.0)            # state-machine rate
        self.declare_parameter("range_timeout_sec", 3.0)   # watcher on sensing
        self.declare_parameter("tag_data_timeout", 0.75)
        self.declare_parameter("separation_factor", 1.25)
        self.declare_parameter("separation_confirm_sec", 0.25)
        self.declare_parameter("separation_timeout", 30.0)
        self.declare_parameter("spin_timeout", 18.0)
        self.declare_parameter("reset_timeout", 90.0)
        self.declare_parameter("autonomous_bot", "tyler")
        self.declare_parameter("tags_to_win", 0)           # 0 = endless
        # buzzer on tag. Check the values your robots support with:
        #   ros2 interface show turtlebot3_msgs/srv/Sound
        self.declare_parameter("sound_enabled", True)
        self.declare_parameter("sound_bots", ["tyler"])    # only these bots beep; the other stays silent
        # The TurtleBot3 driver's own service name. Use "{bot}/sound" if each robot's
        # bringup runs in a namespace named after its bot ({bot} -> bot name).
        self.declare_parameter("sound_service", "sound")
        self.declare_parameter("sound_tagger", 1)          # value sent to the tagger's buzzer
        self.declare_parameter("sound_tagged", 0)          # value sent to the tagged bot's buzzer

        g = self.get_parameter
        self.bot_a = g("bot_a").value
        self.bot_b = g("bot_b").value
        self.first_pursuer = g("first_pursuer").value
        self.tag_radius = g("tag_radius").value
        self.hold_sec = g("hold_sec").value
        self.tick_hz = g("tick_hz").value
        self.range_timeout_sec = g("range_timeout_sec").value
        self.tags_to_win = g("tags_to_win").value
        self.tag_data_timeout = g("tag_data_timeout").value
        if not 0 < self.tag_data_timeout <= self.range_timeout_sec or not math.isfinite(self.tag_radius) or self.tag_radius <= 0:
            raise ValueError("invalid tag/range timeout configuration")
        self.separation_factor=g("separation_factor").value
        self.separation_confirm_sec=g("separation_confirm_sec").value
        self.separation_timeout=g("separation_timeout").value
        self.spin_timeout=g("spin_timeout").value
        self.reset_timeout=g("reset_timeout").value
        self.autonomous_bot=g("autonomous_bot").value
        if (self.autonomous_bot not in (self.bot_a,self.bot_b) or self.bot_a==self.bot_b
            or not all(math.isfinite(a) and a>0 for a in (self.hold_sec,self.tick_hz,self.separation_confirm_sec,self.separation_timeout,self.spin_timeout,self.reset_timeout))
            or not math.isfinite(self.separation_factor) or self.separation_factor<=1):
            raise ValueError('invalid V7 game configuration')
        self.sound_enabled = g("sound_enabled").value
        self.sound_bots = list(g("sound_bots").value)
        self.sound_service = g("sound_service").value
        self.sound_tagger = g("sound_tagger").value
        self.sound_tagged = g("sound_tagged").value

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
        self.pub_action = self.create_publisher(String, f"{self.autonomous_bot}/maneuver", latched)
        self.create_subscription(String, f"{self.autonomous_bot}/maneuver_result", self.on_result, 10)
        self.create_subscription(Odometry, "odom", self.on_odom, qos_profile_sensor_data)

        # subscribers
        self.create_subscription(Float32, "range_to_opponent", self.on_range, 10)
        self.create_subscription(String, "game/command", self.on_command, 10)

        # buzzer clients. Calls are fire-and-forget: the game never waits on hardware.
        self.sound_clients = {}
        if self.sound_enabled and Sound is None:
            self.get_logger().warn(
                "turtlebot3_msgs is not installed; tag sounds are disabled."
            )
        elif self.sound_enabled:
            for bot in self.sound_bots:
                if bot not in (self.bot_a, self.bot_b):
                    self.get_logger().warn(
                        f"sound_bots has '{bot}', which is not {self.bot_a}/{self.bot_b}; ignoring."
                    )
                    continue
                self.sound_clients[bot] = self.create_client(
                    Sound, self.sound_service.format(bot=bot)
                )
            names = {
                bot: self.sound_service.format(bot=bot) for bot in self.sound_clients
            }
            self.get_logger().info(f"buzzer services: {names}")
            if len(set(names.values())) < len(names):
                self.get_logger().warn(
                    "more than one bot uses the same sound service, so they would share "
                    "one buzzer; set sound_service to '{bot}/sound' (namespaced robots) "
                    "or list only one bot in sound_bots."
                )

        # runtime state
        self.state = State.IDLE
        self.state_since = self.now()
        self.latest_range = None 
        self.last_range_time = None
        self.pursuer = self.first_pursuer
        self.score = {self.bot_a: 0, self.bot_b: 0}
        self.home_pose = None
        self.latest_pose = None
        self.pose_time = None
        self.action_id = None
        self.action_payload=None
        self.action_started=False
        self.tag_sounds=None
        self.separation_since = None
        self.post_tag = False
        self.pending_winner = None
        self.last_valid_range_time = None
        self.pub_action.publish(String(data="{}"))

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
        if self.state in (State.HOLD, State.PLAYING, State.TAG, State.SEPARATING):
            evader = self.the_other(self.pursuer)
            roles = {self.pursuer: "pursuer", evader: "evader"}
        else:
            roles = {self.bot_a: "idle", self.bot_b: "idle"}
        self.pub_role_a.publish(String(data=roles[self.bot_a]))
        self.pub_role_b.publish(String(data=roles[self.bot_b]))

    def play_sound(self, bot, value):
        """
        Ask `bot`'s buzzer to play sound `value`.

        Never blocks (call_async, not call: a blocking call inside a timer callback
        would deadlock a single-threaded executor) and never raises into the game.
        """
        client = self.sound_clients.get(bot)
        if client is None:
            return
        try:
            if not client.service_is_ready():
                self.get_logger().warn(
                    f"sound service for {bot} is not available; skipping",
                    throttle_duration_sec=5.0,
                )
                return
            request = Sound.Request()
            request.value = int(value)
            client.call_async(request)
        except Exception as e:  # a buzzer problem must never break the game
            self.get_logger().warn(f"could not play sound on {bot}: {e}")

    def publish_score(self):
        self.pub_score.publish(String(
            data=f"{self.bot_a}:{self.score[self.bot_a]} "
                 f"{self.bot_b}:{self.score[self.bot_b]}"
        ))

    # Special maneuvers are acknowledged by the actuator using unique IDs.
    # The referee never writes cmd_vel and does not reset the hardware odom frame.
    def cancel_action(self):
        self.action_id=None
        self.action_payload=None
        self.action_started=False
        self.tag_sounds=None
        self.pub_action.publish(String(data="{}"))

    def begin_action(self,kind,state,pose=None):
        self.action_id=uuid.uuid4().hex
        self.action_started=False
        payload={'id':self.action_id,'kind':kind}
        if pose is not None: payload['pose']=list(pose)
        self.action_payload=json.dumps(payload)
        self.pub_action.publish(String(data=self.action_payload))
        self.set_state(state,kind)

    def on_odom(self,msg):
        if msg.header.frame_id!='odom': return
        p,q=msg.pose.pose.position,msg.pose.pose.orientation
        age=self.now().nanoseconds*1e-9-(msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9)
        if not -0.10<=age<=0.30 or not all(map(math.isfinite,(p.x,p.y,q.x,q.y,q.z,q.w))) or q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w<1e-8:
            self.latest_pose=None; return
        self.latest_pose=(float(p.x),float(p.y),yaw_from_quaternion(q.x,q.y,q.z,q.w))
        self.pose_time=self.now()

    def fresh_pose(self):
        return self.latest_pose is not None and self.pose_time is not None and 0<=(self.now()-self.pose_time).nanoseconds*1e-9<=0.30

    def on_range(self,msg):
        if not math.isfinite(msg.data) or msg.data<0:
            self.latest_range=None
            self.last_range_time=None
            self.separation_since=None
            return
        self.latest_range=float(msg.data)
        self.last_range_time=self.now()
        self.last_valid_range_time=self.last_range_time

    def fresh_range(self):
        return self.latest_range is not None and self.last_range_time is not None and 0<=(self.now()-self.last_range_time).nanoseconds*1e-9<=self.tag_data_timeout

    def fail(self,reason):
        self.cancel_action()
        self.set_state(State.ERROR,reason)

    def on_result(self,msg):
        try: result=json.loads(msg.data)
        except (TypeError,ValueError): return
        if not isinstance(result,dict) or not self.action_id or result.get('id')!=self.action_id: return
        if self.state not in (State.TAG,State.RESETTING): return
        if result.get('status')=='started':
            if self.state==State.TAG and not self.action_started and self.tag_sounds is not None:
                tagger,tagged=self.tag_sounds
                self.play_sound(tagger,self.sound_tagger)
                self.play_sound(tagged,self.sound_tagged)
            self.action_started=True
            return
        if result.get('status')!='done':
            self.fail('maneuver failed: '+str(result.get('reason','unknown'))); return
        self.cancel_action()
        if self.state==State.RESETTING:
            self.score={self.bot_a:0,self.bot_b:0}
            self.pursuer=self.first_pursuer
            self.publish_score()
            self.post_tag=False
            self.set_state(State.IDLE,'return home complete; send start when ready')
        elif self.pending_winner is not None:
            self.set_state(State.GAME_OVER,f'{self.pending_winner} wins')
        else:
            self.separation_since=None
            self.latest_range=None
            self.last_range_time=None
            self.last_valid_range_time=None  # fresh post-spin measurements only
            self.set_state(State.SEPARATING,'spin complete; new evader may move')

    def on_command(self,msg):
        cmd=msg.data.strip().lower()
        if cmd=='stop':
            self.cancel_action()
            self.set_state(State.GAME_OVER,'stop command')
        elif cmd=='reset':
            if self.state==State.RESETTING: return
            if self.home_pose is None:
                self.get_logger().warn('No saved game start pose; reset refused.'); return
            if not self.fresh_pose():
                self.fail('reset needs fresh odometry'); return
            self.cancel_action()
            self.begin_action('reset',State.RESETTING,self.home_pose)
        elif cmd=='start':
            if self.state not in (State.IDLE,State.GAME_OVER,State.ERROR):
                self.get_logger().warn('Game already active; stop first.'); return
            if not self.fresh_pose():
                self.get_logger().warn('Start refused: no fresh odometry to save home.'); return
            self.cancel_action()
            if self.home_pose is None:
                self.home_pose=tuple(self.latest_pose)
                self.get_logger().info(f'Saved home pose (odom): {self.home_pose}')
            else:
                self.get_logger().info(f'Retaining original home pose (odom): {self.home_pose}')
            self.score={self.bot_a:0,self.bot_b:0}
            self.latest_range=None
            self.last_range_time=None
            self.last_valid_range_time=None
            self.pursuer=self.first_pursuer
            self.pending_winner=None
            self.post_tag=False
            self.separation_since=None
            self.publish_score()
            self.set_state(State.HOLD,'start')
        else:
            self.get_logger().warn(f"unknown command: '{cmd}' (start, stop, reset)")

    def tick(self):
        if self.state==State.TAG:
            if self.action_payload: self.pub_action.publish(String(data=self.action_payload))
            if self.elapsed()>self.spin_timeout: self.fail('tag spin timed out')
            return
        if self.state==State.RESETTING:
            if self.action_payload: self.pub_action.publish(String(data=self.action_payload))
            if self.elapsed()>self.reset_timeout: self.fail('return home timed out')
            return
        if self.state not in (State.HOLD,State.PLAYING,State.SEPARATING): return
        stale=(self.now()-self.last_valid_range_time).nanoseconds*1e-9 if self.last_valid_range_time is not None else self.elapsed()
        if stale<0 or stale>self.range_timeout_sec:
            self.fail('lost sensing (range went stale)'); return
        release=self.separation_factor*self.tag_radius
        if self.state==State.SEPARATING:
            if self.elapsed()>self.separation_timeout:
                self.fail('evader did not reach release distance'); return
            if not self.fresh_range() or self.latest_range<release:
                self.separation_since=None; return
            if self.separation_since is None: self.separation_since=self.now()
            if (self.now()-self.separation_since).nanoseconds*1e-9>=self.separation_confirm_sec:
                self.set_state(State.HOLD,f'release distance {release:.3f} m reached; head start begins')
        elif self.state==State.HOLD:
            # After a tag, hold time only counts while separation is maintained.
            if self.post_tag and ((self.fresh_range() and self.latest_range<release) or stale>self.tag_data_timeout):
                self.separation_since=None
                self.set_state(State.SEPARATING,'release distance lost; restart separation'); return
            if self.elapsed()>=self.hold_sec and self.fresh_range():
                self.set_state(State.PLAYING,'hold done')
        elif self.state==State.PLAYING and self.fresh_range() and self.latest_range<self.tag_radius:
            self.do_tag()

    def do_tag(self):
        tagger=self.pursuer
        tagged=self.the_other(tagger)
        self.score[tagger]+=1
        self.get_logger().info(f'TAG! {tagger} tagged {tagged} at {self.latest_range:.2f} m')
        self.pub_tag.publish(String(data=f'{tagger} tagged {tagged}'))
        self.publish_score()
        self.pursuer=tagged
        self.post_tag=True
        self.pending_winner=tagger if self.tags_to_win>0 and self.score[tagger]>=self.tags_to_win else None
        self.tag_sounds=(tagger,tagged)
        self.begin_action('spin',State.TAG)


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