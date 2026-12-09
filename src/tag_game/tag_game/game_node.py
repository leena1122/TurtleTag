#!/usr/bin/env python3
"""
game_node.py -- the referee for Robot Tag.

This node is a state machine. It takes in `range_to_opponent`
(the distance between the two bots) plus manual commands, decides when a tag happens,
swaps roles, and tells the rest of the system what mode to be in.

Interfaces
----------
Subscribes:
  range_to_opponent (std_msgs/Float32)  distance between the two bots, meters
  game/command      (std_msgs/String)   "start" | "stop" | "reset"
  odom              (nav_msgs/Odometry)  saved home pose
  <bot>/maneuver_result (std_msgs/String) reset acknowledgement

Publishes:
  <bot>/maneuver (std_msgs/String)  JSON return-home request
  game/state     (std_msgs/String)  current state (see State enum)
  <bot_a>/role   (std_msgs/String)  "pursuer" | "evader" | "idle"
  <bot_b>/role   (std_msgs/String)  "pursuer" | "evader" | "idle"
  game/tag_event (std_msgs/String)  fires the instant a tag lands
  game/score     (std_msgs/String)  e.g. "tyler:3 tb2:1"

Calls (fire-and-forget, optional):
  <bot>/sound    (turtlebot3_msgs/srv/Sound)  buzzer, only for the bots in `sound_bots`:
                                              beeps when that bot tags, and when it is tagged

Match flow and scoreboard (drafted with Claude):
  "start" (or launch, with auto_start) -> COUNTDOWN (countdown_sec) -> HOLD -> PLAYING ...
  The game clock (game_sec) runs while PLAYING, and during the first HOLD when the AI
  bot is the evader (that is when it starts moving). It pauses for tag timeouts (TAG,
  SEPARATING, the post-tag HOLD). The game always lasts game_sec; time up ends it: GAME_OVER,
  and both robots spin (actuation_node / human_teleop). "stop" is a quiet abort -> IDLE.
  The scoreboard is printed to this node's stdout, i.e. the launch terminal: a status
  line every second, a banner on each tag and a summary at the end.
"""

from enum import Enum
import json
import math
import uuid

from tag_game.common import yaw_from_quaternion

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


# terminal colours for the scoreboard
BOLD, RED, GREEN, YELLOW, RESET = "\033[1m", "\033[91m", "\033[92m", "\033[93m", "\033[0m"


def mmss(seconds):
    seconds = max(0, int(math.ceil(seconds)))
    return f"{seconds // 60}:{seconds % 60:02d}"


class State(Enum):
    IDLE = "IDLE"              # waiting for "start"
    COUNTDOWN = "COUNTDOWN"    # match announced, nobody moves yet
    HOLD = "HOLD"              # pursuer frozen, evader gets a head start, no tagging
    PLAYING = "PLAYING"        # pursuer chases, evader flees; tag checked here
    TAG = "TAG"                # a tag just landed
    SEPARATING = "SEPARATING"  # after a tag: wait until the bots are far enough apart
    RESETTING = "RESETTING"    # return to saved game start pose
    GAME_OVER = "GAME_OVER"    # game clock ran out (robots spin); "stop" -> IDLE
    ERROR = "ERROR"            # a fault (e.g. lost sensing); "start" clears it


class GameNode(Node):
    def __init__(self):
        super().__init__("game_node")

        # parameters
        self.declare_parameter("bot_a", "tyler")
        self.declare_parameter("bot_b", "tb2")
        self.declare_parameter("first_pursuer", "tyler")
        self.declare_parameter("tag_radius", 0.3)         # meters
        self.declare_parameter("hold_sec", 6.0)            # head start after start / each tag
        self.declare_parameter("tag_hold_sec", 1.0)        # evader head start after each tag
        self.declare_parameter("separation_factor", 1.25)  # after a tag, wait until range >= this * tag_radius
        self.declare_parameter("separation_confirm_sec", 0.25)  # ...for this long (ignores one noisy reading)
        self.declare_parameter("tick_hz", 20.0)            # state-machine rate
        self.declare_parameter("range_timeout_sec", 10.0)   # watcher on sensing
        self.declare_parameter("reset_timeout", 90.0)
        self.declare_parameter("autonomous_bot", "tyler")
        self.declare_parameter("game_sec", 120.0)          # game clock, s of play
        self.declare_parameter("countdown_sec", 5.0)       # before each match
        self.declare_parameter("auto_start", True)         # count down as soon as odom is fresh
        self.declare_parameter("name_a", "Tyler")          # scoreboard names
        self.declare_parameter("name_b", "Human")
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
        self.tag_hold_sec = g("tag_hold_sec").value
        self.separation_factor = g("separation_factor").value
        self.separation_confirm_sec = g("separation_confirm_sec").value
        self.tick_hz = g("tick_hz").value
        self.range_timeout_sec = g("range_timeout_sec").value
        self.game_sec = float(g("game_sec").value)
        self.countdown_sec = float(g("countdown_sec").value)
        self.auto_start_pending = bool(g("auto_start").value)
        self.reset_timeout = g("reset_timeout").value
        self.autonomous_bot = g("autonomous_bot").value
        if (self.autonomous_bot not in (self.bot_a, self.bot_b)
                or not math.isfinite(self.reset_timeout) or self.reset_timeout <= 0):
            raise ValueError("Invalid reset configuration")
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

        self.pub_action = self.create_publisher(
            String, f"{self.autonomous_bot}/maneuver", latched)
        self.create_subscription(
            String, f"{self.autonomous_bot}/maneuver_result", self.on_result, 10)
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
        self.after_tag = False      # True: the current HOLD follows a tag (short hold)
        self.apart_since = None     # when the bots were first seen far enough apart

        # match clock + scoreboard
        self.names = {self.bot_a: g("name_a").value, self.bot_b: g("name_b").value}
        self.time_left = self.game_sec
        self.last_tick = None       # for the clock's dt
        self.tags = []              # [(game seconds, tagger, tagged)]
        self.last_print = None      # last status line time
        self.last_count = None      # last countdown number printed

        self.home_pose = None
        self.latest_pose = None
        self.pose_time = None
        self.odom_stamp = None
        self.home_invalid = False
        self.action_id = None
        self.action_payload = None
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
        self.print_status()   # scoreboard line on every in-game transition

    # publishing 
    def publish_state(self):
        self.pub_state.publish(String(data=self.state.value))

    def publish_roles(self):
        if self.state in (State.COUNTDOWN, State.HOLD, State.PLAYING, State.TAG,
                          State.SEPARATING):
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

    # Return-home protocol ported from V7; the actuator alone writes cmd_vel.
    def cancel_action(self):
        self.action_id = None
        self.action_payload = None
        self.pub_action.publish(String(data="{}"))

    def begin_reset(self):
        self.action_id = uuid.uuid4().hex
        self.action_payload = json.dumps({
            "id": self.action_id, "kind": "reset", "pose": list(self.home_pose)
        })
        self.pub_action.publish(String(data=self.action_payload))
        self.set_state(State.RESETTING, "return home")

    def on_odom(self, msg):
        if msg.header.frame_id != "odom":
            self.pose_time = None
            return
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        age = (self.now().nanoseconds * 1e-9
               - (msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9))
        if (not -0.10 <= age <= 0.30
                or not all(map(math.isfinite, (p.x, p.y, q.x, q.y, q.z, q.w)))
                or q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w < 1e-8):
            self.pose_time = None
            return
        pose = (float(p.x), float(p.y), yaw_from_quaternion(q.x, q.y, q.z, q.w))
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec*1e-9
        if self.home_pose is not None and self.latest_pose is not None and self.odom_stamp is not None:
            dt = stamp-self.odom_stamp
            if dt == 0.:
                return
            prev = self.latest_pose
            angle = math.atan2(math.sin(pose[2]-prev[2]), math.cos(pose[2]-prev[2]))
            if (dt < 0. or dt > 1.0 or math.hypot(pose[0]-prev[0],pose[1]-prev[1]) > 0.06+0.5*dt
                    or abs(angle)>0.20+4.5*dt):
                if not self.home_invalid:
                    self.get_logger().warn("RESET home invalidated: odometry jump or gap; recalibrate before resetting")
                self.home_invalid = True
        self.latest_pose = pose
        self.odom_stamp = stamp
        self.pose_time = self.now()

    def fresh_pose(self):
        return (self.latest_pose is not None and self.pose_time is not None
                and 0 <= (self.now() - self.pose_time).nanoseconds * 1e-9 <= 0.30)

    def on_result(self, msg):
        try:
            result = json.loads(msg.data)
        except (TypeError, ValueError):
            return
        if (not isinstance(result, dict) or self.state != State.RESETTING
                or not self.action_id or result.get("id") != self.action_id):
            return
        if result.get("status") == "started":
            return
        self.cancel_action()
        if result.get("status") != "done":
            self.set_state(State.ERROR, "reset failed: " + str(result.get("reason", "unknown")))
            return
        if self.home_invalid or not self.fresh_pose():
            self.set_state(State.ERROR, "reset completion not verified: odometry invalid")
            return
        x, y, yaw = self.latest_pose
        hx, hy, hyaw = self.home_pose
        error = math.hypot(x-hx,y-hy)
        heading = abs(math.atan2(math.sin(yaw-hyaw),math.cos(yaw-hyaw)))
        if error > 0.025 or heading > 0.07:
            self.set_state(State.ERROR, f"reset completion rejected: error={error:.3f} m, yaw_error={heading:.3f} rad")
            return
        self.get_logger().info(f"Verified reset (odom): home={self.home_pose}, actual={self.latest_pose}")
        self.score = {self.bot_a: 0, self.bot_b: 0}
        self.pursuer = self.first_pursuer
        self.after_tag = False
        self.apart_since = None
        self.latest_range = None
        self.last_range_time = None
        self.publish_score()
        self.set_state(State.IDLE, "return home complete; send start when ready")

    # callbacks
    def on_range(self, msg):
        self.latest_range = msg.data
        self.last_range_time = self.now()

    def on_command(self, msg):
        cmd = msg.data.strip().lower()
        if cmd == "start":
            if self.state in (State.IDLE, State.GAME_OVER, State.ERROR):
                self.auto_start_pending = False
                self.start_game()
            else:
                self.get_logger().warn(
                    f"ignoring 'start': a game is already running ({self.state.value}). "
                    f"Send 'stop' first."
                )
        elif cmd == "stop":
            # quiet abort: no summary, no spin (GAME_OVER is kept for real game ends)
            self.cancel_action()
            self.auto_start_pending = False
            self.set_state(State.IDLE, "stop command")
            print(f"\n{BOLD}Match stopped.{RESET} Send 'start' for a new one.", flush=True)
        elif cmd == "reset":
            if self.state == State.RESETTING:
                return
            if self.home_pose is None or self.home_invalid:
                self.get_logger().warn("No valid calibrated home; reset refused. Recalibrate and restart nodes.")
                return
            if not self.fresh_pose():
                self.cancel_action()
                self.set_state(State.ERROR, "reset needs fresh odometry")
                return
            self.cancel_action()
            self.begin_reset()
        else:
            self.get_logger().warn(f"unknown command: '{cmd}' (start, stop, reset)")

    # match flow
    def start_game(self):
        """Set up a new match (formerly the body of 'start') and begin the countdown."""
        if not self.fresh_pose():
            self.get_logger().warn("Start refused: no fresh odometry to validate home.")
            return
        self.cancel_action()
        if self.home_pose is None and not self.home_invalid:
            # The arena calibration defines odom zero as the physical
            # starting mark. Never silently save an arbitrary mid-arena pose.
            if (self.fresh_pose() and math.hypot(*self.latest_pose[:2]) <= 0.05
                    and abs(self.latest_pose[2]) <= 0.15):
                self.home_pose = (0.0, 0.0, 0.0)
                self.get_logger().info(f"Armed calibrated RESET target {self.home_pose}; start odom={self.latest_pose}")
            else:
                self.get_logger().warn(f"RESET not armed: first start must be at calibrated odom zero; actual={self.latest_pose}")
        self.score = {self.bot_a: 0, self.bot_b: 0}
        self.pursuer = self.first_pursuer
        self.after_tag = False
        self.time_left = self.game_sec
        self.tags = []
        self.last_count = None
        self.publish_score()
        self.set_state(State.COUNTDOWN, "start")
        a, b = self.names[self.bot_a], self.names[self.bot_b]
        print(f"\n{BOLD}{'=' * 50}\n  MATCH: {a}  vs  {b}   ({mmss(self.game_sec)})\n"
              f"  {self.names[self.pursuer]} chases first\n{'=' * 50}{RESET}", flush=True)

    def end_game(self, reason):
        """Real game end (time up): GAME_OVER (robots spin) + summary."""
        self.set_state(State.GAME_OVER, reason)
        a, b = self.bot_a, self.bot_b
        sa, sb = self.score[a], self.score[b]
        if sa == sb:
            result = f"{YELLOW}DRAW{RESET}{BOLD}"
        else:
            result = f"{GREEN}WINNER: {self.names[a if sa > sb else b]}{RESET}{BOLD}"
        lines = [f"GAME OVER  ({reason})", result,
                 f"Final: {self.names[a]} {sa} - {sb} {self.names[b]}",
                 f"Played: {mmss(self.game_sec - self.time_left)}",
                 "Tags:" if self.tags else "Tags: none"]
        lines += [f"  {mmss(t)}  {self.names[tagger]} caught {self.names[tagged]}"
                  for t, tagger, tagged in self.tags]
        print(f"\n{BOLD}{'#' * 50}\n" + "\n".join(f"  {s}" for s in lines)
              + f"\n{'#' * 50}{RESET}\n", flush=True)

    def clock_running(self):
        """The game clock runs while PLAYING, and in the first HOLD if the AI evades."""
        if self.state == State.PLAYING:
            return True
        return (self.state == State.HOLD and not self.after_tag
                and self.pursuer != self.autonomous_bot)

    def print_status(self):
        """One scoreboard line: clock, state, names, roles, score."""
        if self.state not in (State.HOLD, State.PLAYING, State.TAG, State.SEPARATING):
            return
        evader = self.the_other(self.pursuer)
        a, b = self.bot_a, self.bot_b
        role = {self.pursuer: "PURSUER", evader: "EVADER"}
        mode = self.state.value if self.clock_running() else f"{self.state.value} (clock paused)"
        print(f"[{mmss(self.time_left)} left] {mode:<26} | "
              f"{self.names[a]} ({role[a]}) {self.score[a]} - {self.score[b]} "
              f"{self.names[b]} ({role[b]})", flush=True)
        self.last_print = self.now()

    def range_age(self):
        if self.last_range_time is None:
            return None
        return (self.now() - self.last_range_time).nanoseconds * 1e-9

    def tick(self):
        now = self.now()
        dt = 0.0 if self.last_tick is None else (now - self.last_tick).nanoseconds * 1e-9
        self.last_tick = now

        # launch -> countdown, as soon as there is odometry to arm home with
        if self.auto_start_pending and self.state == State.IDLE:
            if self.fresh_pose():
                self.auto_start_pending = False
                self.start_game()
            else:
                self.get_logger().warn("auto start: waiting for fresh odometry",
                                       throttle_duration_sec=2.0)
            return

        if self.state == State.COUNTDOWN:
            left = self.countdown_sec - self.elapsed()
            if left <= 0.0:
                print(f"{BOLD}{GREEN}  GO!{RESET}", flush=True)
                self.set_state(State.HOLD, "countdown done")
                return
            count = int(math.ceil(left))
            if count != self.last_count:
                print(f"{BOLD}  Starting in {count}...{RESET}", flush=True)
                self.last_count = count
            return

        if self.clock_running():
            self.time_left -= dt
            if self.time_left <= 0.0:
                self.time_left = 0.0
                self.end_game("time up")
                return
        if self.last_print is None or (now - self.last_print).nanoseconds * 1e-9 >= 1.0:
            self.print_status()

        if self.state == State.RESETTING:
            if self.home_invalid:
                self.cancel_action()
                self.set_state(State.ERROR, "reset cancelled: odometry reference invalid")
                return
            if self.elapsed() > self.reset_timeout:
                self.cancel_action()
                self.set_state(State.ERROR, "return home timed out")
                return
            if self.action_payload:
                self.pub_action.publish(String(data=self.action_payload))
            return
        if self.state == State.HOLD:
            hold = self.tag_hold_sec if self.after_tag else self.hold_sec
            if self.elapsed() >= hold:
                self.set_state(State.PLAYING, "hold done")

        elif self.state == State.PLAYING:
            age = self.range_age()
            if age is not None and age > self.range_timeout_sec:
                self.set_state(State.ERROR, "lost sensing (range went stale)")
                return
            if self.latest_range is not None and self.latest_range < self.tag_radius:
                self.do_tag()

        elif self.state == State.TAG:
            self.apart_since = None
            self.set_state(State.SEPARATING, "wait until far enough apart")

        elif self.state == State.SEPARATING:
            age = self.range_age()
            if age is not None and age > self.range_timeout_sec:
                self.set_state(State.ERROR, "lost sensing (range went stale)")
                return
            release = self.separation_factor * self.tag_radius
            # only trust a reading taken after the tag, and less than 1 s old
            fresh = (age is not None and age <= 1.0
                     and self.last_range_time > self.state_since)
            if fresh and self.latest_range >= release:
                if self.apart_since is None:
                    self.apart_since = self.now()
                apart_for = (self.now() - self.apart_since).nanoseconds * 1e-9
                if apart_for >= self.separation_confirm_sec:
                    self.after_tag = True
                    self.set_state(
                        State.HOLD, f"{self.latest_range:.2f} m apart (>= {release:.2f} m)")
            else:
                self.apart_since = None


    def do_tag(self):
        tagger = self.pursuer
        tagged = self.the_other(tagger)
        self.score[tagger] += 1
        self.get_logger().info(
            f"TAG! {tagger} tagged {tagged} at {self.latest_range:.2f} m  "
            f"[{self.bot_a}:{self.score[self.bot_a]} {self.bot_b}:{self.score[self.bot_b]}]"
        )
        self.pub_tag.publish(String(data=f"{tagger} tagged {tagged}"))
        self.play_sound(tagger, self.sound_tagger)
        self.play_sound(tagged, self.sound_tagged)
        self.publish_score()
        self.tags.append((self.game_sec - self.time_left, tagger, tagged))
        a, b = self.bot_a, self.bot_b
        print(f"\n{BOLD}{RED}{'*' * 50}\n"
              f"  TAG!!!  {self.names[tagger]} caught {self.names[tagged]}!\n"
              f"  Score: {self.names[a]} {self.score[a]} - {self.score[b]} {self.names[b]}"
              f"    ({mmss(self.time_left)} left)\n"
              f"  Roles swap: {self.names[tagged]} now chases {self.names[tagger]}\n"
              f"{'*' * 50}{RESET}\n", flush=True)
        self.set_state(State.TAG, f"{tagger} tagged {tagged}")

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
        if rclpy.ok():
            node.cancel_action()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()