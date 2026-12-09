"""
common.py -- small pure helpers shared by the TurtleTag nodes (no ROS imports).

Keeping one copy of these means the planner and the actuation node can't drift
apart on the game rule or on how yaw is computed.
"""

import math

# End-of-game celebration: both robots spin in place at the same rate for the same
# time, so they stay in sync (actuation_node for the AI bot, human_teleop for the
# human bot). 2.0 rad/s -> each wheel 0.16 m/s, under the Burger's 0.22 m/s.
SPIN_SPEED = 2.0                                  # rad/s
SPIN_TURNS = 2
SPIN_SEC = SPIN_TURNS * 2.0 * math.pi / SPIN_SPEED   # ~6.3 s

# States in which a game is in progress. Entering GAME_OVER from one of these is a
# real game end (time up), which triggers the spin.
GAME_STATES = ("HOLD", "PLAYING", "TAG", "SEPARATING")


def can_move(state, role):
    """
    The game rule: may this bot move right now?

    True for PLAYING with role pursuer or evader, or HOLD with role evader
    (the evader's head start). Everything else is False.
    """
    if state == "PLAYING":
        return role in ("pursuer", "evader")
    return state in ("HOLD", "SEPARATING") and role == "evader"


def yaw_from_quaternion(x, y, z, w):
    """Return yaw (rad) from a quaternion."""
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)
