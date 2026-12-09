#!/usr/bin/env python3
"""
human_teleop.py -- hold-to-drive keyboard teleop for the human-driven bot.

Same controls as the team's hold teleop, plus two game-aware features:

  1. Slower when chasing. When the game says this bot is the pursuer, it uses
     pursuer_linear_speed / pursuer_angular_speed instead of the normal speeds.
  2. Optional rule enforcement. During HOLD / SEPARATING / TAG the game says
     who may move. With enforce_rules on, keys are ignored when this bot is
     supposed to stay still (e.g. while Tyler does its tag spin).

Kept separate from the autonomous stack on purpose:
  * It drives the human robot on THIS terminal's ROS_DOMAIN_ID (e.g. 22).
  * It only LISTENS to the game on game_domain_id (e.g. 23, Tyler's domain).
    It never publishes anything there, and Tyler's nodes never see it.
  * It is not part of tag_test.launch.py; run it in its own terminal.

Topics
  publishes  (own domain)   cmd_vel            geometry_msgs/Twist
  subscribes (game domain)  /<bot_name>/role   std_msgs/String  (latched)
  subscribes (game domain)  /game/state        std_msgs/String  (latched)

If the game isn't running (nothing heard yet), it behaves like the normal
teleop at the normal speed.

export ROS_DOMAIN_ID=22
ros2 run tag_game human_teleop --ros-args -p game_domain_id:=23 -p pursuer_linear_speed:=0.08
"""

import os
import select
import sys
import termios
import time
import tty

import rclpy
from rclpy.context import Context
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile

from geometry_msgs.msg import Twist
from std_msgs.msg import String

from tag_game.common import can_move, SPIN_SPEED, SPIN_SEC, GAME_STATES

try:
    from rclpy.signals import SignalHandlerOptions
except ImportError:  # very old rclpy
    SignalHandlerOptions = None

HELP = """
Hold a key to drive the TurtleBot. Let go to stop.
---------------------------------------------------
        q    w    e
        a    s    d
        z    x    c

w/x : forward / backward        a/d : turn left / right in place
q/e : forward while turning     z/c : backward while turning
s or space : stop now

Speed drops automatically while you are the pursuer.
CTRL-C to quit
"""

# key -> (linear direction, angular direction)
BINDINGS = {
    'w': (1, 0), 'x': (-1, 0),
    'a': (0, 1), 'd': (0, -1),
    'q': (1, 1), 'e': (1, -1),
    'z': (-1, -1), 'c': (-1, 1),
}

MAX_LIN_VEL = 0.22  # m/s, burger max
MAX_ANG_VEL = 2.84  # rad/s

# States where the game decides who may move. Outside these (IDLE,
# GAME_OVER, ERROR, RESETTING, or no game heard) driving is free, so you can
# set up, reposition, or get out of Tyler's way during a reset.
RULED_STATES = ('COUNTDOWN', 'HOLD', 'SEPARATING', 'TAG', 'PLAYING')


def drive_limits(state, role, enforce_rules, normal, pursuer):
    """
    Pure rule: what (linear, angular) speeds may the human use right now?

    Returns (linear, angular), or None if the bot must stay still.
    normal / pursuer are (linear, angular) tuples.
    """
    if state not in RULED_STATES:
        return normal          # no game in progress: free drive, normal speed
    if enforce_rules and not can_move(state, role):
        return None
    return pursuer if role == 'pursuer' else normal


class GameListener(Node):
    """Listens to the game on the game domain. Publishes nothing."""

    def __init__(self, context, bot_name):
        super().__init__('human_teleop_game_listener', context=context)
        latched = QoSProfile(depth=1)
        latched.durability = DurabilityPolicy.TRANSIENT_LOCAL  # match game_node
        self.state = None
        self.role = None
        self.spin_until = 0.0   # time.monotonic() deadline of the end-of-game spin
        self.create_subscription(String, '/game/state', self._on_state, latched)
        self.create_subscription(String, f'/{bot_name}/role', self._on_role, latched)

    def _on_state(self, msg):
        # real game end (GAME_OVER straight after play): spin in sync with the AI
        # bot (same SPIN_* as actuation_node). A latched GAME_OVER heard at startup
        # (previous state None) does not spin.
        if msg.data == 'GAME_OVER' and self.state in GAME_STATES:
            self.spin_until = time.monotonic() + SPIN_SEC
        self.state = msg.data

    def _on_role(self, msg):
        self.role = msg.data


# The terminal never tells us when a key is released, only when it's pressed.
# But holding a key makes it auto-repeat, so we treat a key as held as long as
# repeats keep coming in. The first repeat takes longer than the rest (the
# keyboard's repeat delay), which is why there are two timeouts.
class HoldTeleop(Node):

    def __init__(self):
        super().__init__('human_teleop')
        p = self.declare_parameter
        self.normal = (min(p('linear_speed', 0.2).value, MAX_LIN_VEL),
                       min(p('angular_speed', 1.5).value, MAX_ANG_VEL))
        self.pursuer = (min(p('pursuer_linear_speed', 0.16).value, MAX_LIN_VEL),
                        min(p('pursuer_angular_speed', 1.0).value, MAX_ANG_VEL))
        # these have to be longer than the keyboard's repeat delay/rate or it stutters
        self.first_press_timeout = p('first_press_timeout', 0.7).value
        self.repeat_timeout = p('repeat_timeout', 0.15).value
        # game link
        self.bot_name = p('bot_name', 'tb2').value          # game_node's bot_b
        self.game_domain_id = p('game_domain_id', 23).value  # Tyler's domain
        self.enforce_rules = p('enforce_rules', True).value

        self.cmd_pub = self.create_publisher(Twist, 'cmd_vel', 10)
        self.held_key = None
        self.deadline = 0.0
        self.game = None        # GameListener, set in main()
        self.last_status = None
        self.was_spinning = False

    # -- game info ---------------------------------------------------------
    def game_state(self):
        return (self.game.state, self.game.role) if self.game else (None, None)

    def limits(self):
        state, role = self.game_state()
        return drive_limits(state, role, self.enforce_rules, self.normal, self.pursuer)

    # -- keys --------------------------------------------------------------
    def on_key(self, key, now):
        if key in BINDINGS:
            timeout = self.repeat_timeout if key == self.held_key else self.first_press_timeout
            self.held_key = key
            self.deadline = now + timeout
        elif key in (' ', 's'):
            self.held_key = None

    def command(self, limits):
        twist = Twist()
        if self.held_key is not None and limits is not None:
            lin, ang = BINDINGS[self.held_key]
            twist.linear.x = lin * limits[0]
            twist.angular.z = ang * limits[1]
        return twist

    def step(self, key):
        now = time.monotonic()
        # end-of-game spin: ignore keys, spin, then one stop message
        spinning = self.game is not None and now < self.game.spin_until
        if spinning or self.was_spinning:
            self.held_key = None
            twist = Twist()
            if spinning:
                twist.angular.z = SPIN_SPEED
            self.cmd_pub.publish(twist)
            self.was_spinning = spinning
            self.show_status(twist, None if spinning else self.limits())
            return
        was_moving = self.held_key is not None
        limits = self.limits()
        if key:
            self.on_key(key, now)
        if self.held_key is not None and (now > self.deadline or limits is None):
            self.held_key = None   # released, or the game says hold still

        moving = self.held_key is not None
        # only publish while moving (plus one stop message), so we don't fight
        # anything else publishing cmd_vel
        twist = self.command(limits)
        if moving or was_moving:
            self.cmd_pub.publish(twist)
        self.show_status(twist, limits)

    def show_status(self, twist, limits):
        state, role = self.game_state()
        if state is None:
            game = 'game: not heard (free drive)'
        else:
            game = f'game: {state} / you are {role or "?"}'
        if limits is None:
            drive = 'WAIT - stay still'
        else:
            drive = f'linear {twist.linear.x:+.2f} m/s   angular {twist.angular.z:+.2f} rad/s'
        status = f'{game}   |   {drive}'
        if status != self.last_status:
            print(f'\r{status}' + ' ' * 10, end='', flush=True)
            self.last_status = status


def read_key(fd, timeout):
    rlist, _, _ = select.select([fd], [], [], timeout)
    if not rlist:
        return ''
    # read everything waiting so repeats don't pile up, and just use the last key
    data = os.read(fd, 1024).decode(errors='ignore')
    return data[-1] if data else ''


def main():
    rclpy.init()               # own domain: this terminal's ROS_DOMAIN_ID
    node = HoldTeleop()

    # Second, listen-only ROS context on the game's domain.
    game_ctx = Context()
    kwargs = {'context': game_ctx, 'domain_id': int(node.game_domain_id)}
    if SignalHandlerOptions is not None:
        kwargs['signal_handler_options'] = SignalHandlerOptions.NO
    rclpy.init(**kwargs)
    node.game = GameListener(game_ctx, node.bot_name)
    game_exec = SingleThreadedExecutor(context=game_ctx)
    game_exec.add_node(node.game)

    own = os.environ.get('ROS_DOMAIN_ID', '0')
    print(HELP)
    print(f'Driving on domain {own}; listening to the game on domain '
          f'{node.game_domain_id} as "{node.bot_name}".')
    if str(own) == str(node.game_domain_id):
        print('WARNING: teleop and game are on the same domain. '
              'This cmd_vel would reach the autonomous bot too.')
    print(f'Speeds: normal {node.normal[0]:.2f} m/s, pursuer {node.pursuer[0]:.2f} m/s, '
          f'rules {"on" if node.enforce_rules else "off"}\n')

    fd = sys.stdin.fileno()
    settings = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        while rclpy.ok():
            for _ in range(5):  # pick up any new role/state messages
                game_exec.spin_once(timeout_sec=0.0)
            node.step(read_key(fd, 0.05))
    except KeyboardInterrupt:
        pass
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, settings)
        try:
            node.cmd_pub.publish(Twist())
        except Exception:
            pass
        print()

    game_exec.shutdown()
    node.game.destroy_node()
    node.destroy_node()
    for ctx in (game_ctx, None):
        try:
            rclpy.shutdown(context=ctx)
        except Exception:
            pass


if __name__ == '__main__':
    main()