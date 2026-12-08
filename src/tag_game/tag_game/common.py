"""
common.py -- small pure helpers shared by the TurtleTag nodes (no ROS imports).

Keeping one copy of these means the planner and the actuation node can't drift
apart on the game rule or on how yaw is computed.
"""

import math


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
