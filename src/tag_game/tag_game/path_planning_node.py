#!/usr/bin/env python3
"""TurtleTag V1.1: Bezier pursuit/evasion trajectories in the odom frame.

Every cycle this node picks a goal (calculate_goal), draws a cubic Bezier from
the robot to it, times it with a speed profile and publishes the waypoints with
absolute timestamps. Distinct, increasing stamps select actuation_node's timed
tracking mode (feedforward velocity from the path + proportional correction).

Shape     Leaves along the robot's heading and arrives along the pursue/flee
          direction. The curve is for the axle centre; every waypoint is then
          shifted CONTROLLED_POINT_OFFSET ahead along its heading, because
          actuation_node steers a point that far in front of the axle (and gets
          its turn rate from that point's sideways motion).
Timing    time_parameterise(): a forward pass limits acceleration, a backward
          pass guarantees the robot can stop at the end, and speed is lowered on
          curves (turn-rate AND per-wheel speed limits).
Replan    The path is rebuilt from the robot's real pose every cycle, so each new
          profile starts at the speed the previous one prescribed for "now" (v0).
          Starting from rest every time keeps the robot crawling.
Hold/pivot  If the goal is (almost) reached, behind the robot, or more than
          PIVOT_ANGLE off its heading, a two-waypoint path with IDENTICAL stamps
          is published instead (actuation's untimed mode: turn in place, then
          drive at the goal).

Clip      Whatever the goal, every path is cut where it would come within
          PATH_WALL_MARGIN of an arena wall (clip_path_to_arena). The path then ENDS at
          the last point inside; for the timed Bezier path the speed profile (v = 0 at
          the end) brings the robot to rest there. Set arena_clip:=false to disable.

Evade     The evader does not flee straight away from the opponent (that runs it into a
          wall). safe_region_goal() looks at a grid of cells inside the arena, keeps the
          ones the robot can reach before the opponent (closer to the robot than to the
          opponent), picks the one farthest from the opponent and heads for it: the goal
          is PATH_LENGTH toward that cell, or the cell itself when it is nearer. Cells
          near a corner are scored as if they were up to CORNER_WEIGHT closer to the
          opponent, so the robot only takes a corner when nothing else comes close.
          Set safe_region:=false to flee in a straight line as before.

Missing, invalid or stale inputs result in an empty path. No collision checks.

Split of work: this node decides WHERE (game gate, goal, standoff) and WHEN
(speed profile); actuation_node decides HOW. Robot pose comes from TF
(odom -> base_footprint), the same source actuation uses.
"""

import math

import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy
from rclpy.time import Time
from geometry_msgs.msg import PointStamped, PoseStamped
from nav_msgs.msg import Path
from std_msgs.msg import String
import tf2_ros

from tag_game.common import can_move, yaw_from_quaternion


# Match sense_opponent.py for the robot being controlled.
ROBOT_START_X = 0.0     # TEST: robot centred in a 2x2 m arena (was 0.15)
ROBOT_START_Y = 0.0     # TEST: (was 0.15)
ROBOT_START_YAW = 0.0

# Game arena, in the arena frame (origin at a corner, x along the width, y along the
# height). Keep identical to actuation_node's arena_width/arena_height and
# sense_opponent.py (override: arena_width, arena_height).
ARENA_WIDTH = 2.0       # m
ARENA_HEIGHT = 1.5      # m
PATH_WALL_MARGIN = 0.03 # m; paths are cut where they come closer than this to a wall
                        # (robot radius ~9 cm + a little).

GOAL_WALL_CLEARANCE = 0.04  # m; the evader only heads for cells at least this far inside
                        # every wall (keep above PATH_WALL_MARGIN; bigger = safer but slower to flee)
SAFE_CELL_SPACING = 0.05    # m; resolution of the safe-region search grid
CORNER_WEIGHT = 0.8     # m; penalty for a cell sitting IN a corner (0 turns the weighting off)
CORNER_RADIUS = 0.6     # m; the penalty fades out linearly to 0 this far from a corner

# Anti-jitter for the evader's cell choice (see safe_region_goal). 0 turns each off.
CELL_STICKINESS = 0.15  # m; keep last cycle's cell unless a new one scores this much higher
TURN_WEIGHT = 0.05      # m per rad of turn needed to face a cell; near-ties go to the side
                        # the robot already faces

PATH_LENGTH = 0.5       # meters
STANDOFF = 0.1          # meters; pursuer aims this far short of the opponent
PLANNING_RATE = 10.0    # Hz
SENSOR_TIMEOUT = 10.0    # seconds since opponent message reception (lidar ~5 Hz)

## Lab 8 constraints
V_CRUISE = 0.20          # global cap; match actuation_node v_max
PURSUER_SPEED = 0.16    # m/s, role-specific cap
EVADER_SPEED = 0.22     # m/s, role-specific cap (still bounded by global cap)
V_MIN = 0.04            # floor, or a polyline corner stops the clock dead
A_MAX = 5.0
MAX_ANGULAR = 2.0
FILLET_RADIUS = 0.30    # upper bound; each corner is sized from its own angle
MIN_FILLET = 0.03       # below this a fillet is a degenerate micro-arc
WAYPOINT_SPACING = 0.02

# --- added ---
CONTROLLED_POINT_OFFSET = 0.08  # m. MUST equal actuation_node's `l`.
PIVOT_ANGLE = 1.3       # rad. Keep >= actuation's turn_in_place_angle (1.0) + 0.2, so the
                        # Bezier takes over before actuation stops pivoting (no speed glitch).
MIN_TRAJ_LENGTH = 0.01  # m; axle goal closer than this -> hold
HALF_SEPARATION = 0.08  # m, half the distance between the wheels (Burger)
WHEEL_SPEED_LIMIT = 0.22     # independent per-wheel limit; match actuator wheel_max


def wrap_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def arena_to_odom(x, y, start_x, start_y, start_yaw):
    """Transform a point from arena coordinates into odom coordinates."""
    dx = x - start_x
    dy = y - start_y
    c = math.cos(start_yaw)
    s = math.sin(start_yaw)
    return c * dx + s * dy, -s * dx + c * dy


def odom_to_arena(x, y, start_x, start_y, start_yaw):
    """Transform a point from odom coordinates into arena coordinates."""
    c = math.cos(start_yaw)
    s = math.sin(start_yaw)
    return start_x + c * x - s * y, start_y + s * x + c * y


def clip_path_to_arena(waypoints, offset, width, height, start_x, start_y, start_yaw,
                       margin=PATH_WALL_MARGIN):
    """Cut a path where it leaves the arena, so it ends at the last point inside.

    waypoints: [(x, y, theta)] in the odom frame. Each waypoint is tested at the point
    actuation tracks, `offset` ahead of it (use offset=0 for plain points). Everything
    from the first waypoint that comes closer than the limit to a wall is dropped.
    Dropping (rather than copying the last inside point over them) avoids zero-length
    segments, which the speed profile cannot use; time_parameterise then ends the path
    at rest on the last point.

    The limit is `margin`, except a path that STARTS closer to a wall than that may
    not get any closer than it starts, so a robot near a wall can still slide along it
    or leave (otherwise it would be stuck inside the margin zone forever).

    Returns (waypoints, was_clipped). Always keeps at least the first waypoint.
    """
    def wall_distance(w):
        x, y, theta = w
        ax, ay = odom_to_arena(x + offset * math.cos(theta), y + offset * math.sin(theta),
                               start_x, start_y, start_yaw)
        return min(ax, width - ax, ay, height - ay)

    limit = min(margin, wall_distance(waypoints[0])) - 1e-3
    for i, w in enumerate(waypoints):
        if wall_distance(w) < limit:
            return waypoints[:i], True
    return waypoints, False


def safe_region_goal(robot, opponent, width, height, clearance,
                     max_length=PATH_LENGTH, spacing=SAFE_CELL_SPACING,
                     corner_weight=CORNER_WEIGHT, corner_radius=CORNER_RADIUS,
                     heading=None, turn_weight=0.0,
                     previous_cell=None, stickiness=0.0):
    """Goal for the evader: toward the safest cell it can reach before the opponent.

    robot, opponent: (x, y) in ARENA coordinates. The search grid covers the arena shrunk
    by `clearance` on every side. A cell is SAFE when the robot is closer to it than the
    opponent is (the robot gets there first); among the safe cells the one with the best
    score wins, where score = distance from the opponent - corner penalty - turn penalty.
    The corner penalty is `corner_weight` metres right in a corner of the arena and fades
    linearly to 0 at `corner_radius` from it, so a corner cell must be that much farther
    from the opponent than any other safe cell to be chosen. The goal is `max_length` from
    the robot toward that cell, or the cell itself when it is nearer.

    Anti-jitter (drafted with Claude; lab bag run1 showed the goal flipping ~150 deg
    between two near-equal cells on 1-3 cm of opponent noise):
      heading, turn_weight  heading = robot yaw in the arena frame. Each cell loses
                  turn_weight metres per radian the robot must turn to face it, so a
                  near-tie goes to the side the robot already faces (fewer pivots).
      previous_cell, stickiness  The cell chosen last cycle (arena frame) is kept, if it
                  is still safe, unless the best new cell scores more than `stickiness`
                  metres higher. Both default to 0 = old behaviour.

    Returns (goal_x, goal_y, cell) in arena coordinates: the goal (the robot's own position
    when it is already on the chosen cell) and the chosen cell, to pass back as
    previous_cell next cycle. Returns None when no cell is safe or the arena is smaller
    than the clearance allows.
    """
    span_x = width - 2.0 * clearance
    span_y = height - 2.0 * clearance
    if span_x < 0.0 or span_y < 0.0:
        return None
    nx = max(int(round(span_x / spacing)), 1)
    ny = max(int(round(span_y / spacing)), 1)

    rx, ry = robot
    ox, oy = opponent

    def score_of(cx, cy):
        """Score of one cell, or None if the opponent gets there first."""
        to_robot = math.hypot(cx - rx, cy - ry)
        to_opponent = math.hypot(cx - ox, cy - oy)
        if to_robot >= to_opponent:
            return None
        score = to_opponent
        if corner_weight > 0.0 and corner_radius > 0.0:
            from_corner = math.hypot(min(cx, width - cx), min(cy, height - cy))
            score -= corner_weight * max(0.0, 1.0 - from_corner / corner_radius)
        if heading is not None and turn_weight > 0.0 and to_robot > 1e-6:
            turn = math.atan2(cy - ry, cx - rx) - heading
            score -= turn_weight * abs(math.atan2(math.sin(turn), math.cos(turn)))
        return score

    best = None
    best_score = 0.0
    for i in range(nx + 1):
        cx = clearance + span_x * i / nx
        for j in range(ny + 1):
            cy = clearance + span_y * j / ny
            score = score_of(cx, cy)
            if score is not None and (best is None or score > best_score):
                best_score = score
                best = (cx, cy)
    if best is None:
        return None

    # keep last cycle's cell unless the new best is clearly better
    if previous_cell is not None and stickiness > 0.0:
        previous_score = score_of(*previous_cell)
        if previous_score is not None and best_score <= previous_score + stickiness:
            best = tuple(previous_cell)

    dx, dy = best[0] - rx, best[1] - ry
    distance = math.hypot(dx, dy)
    if distance < 1e-6:
        return rx, ry, best
    length = min(max_length, distance)
    return rx + length * dx / distance, ry + length * dy / distance, best


def calculate_goal(robot_x, robot_y, opponent_x, opponent_y, role, arena=None,
                   robot_yaw=None, turn_weight=0.0, previous_cell=None, stickiness=0.0):
    """Return (goal_x, goal_y, goal_yaw, cell), or None if no direction exists.

    arena = (width, height, clearance, start_x, start_y, start_yaw, corner_weight,
    corner_radius) makes the EVADER head for the safest reachable cell (safe_region_goal) instead of straight away from the
    opponent; None (or no safe cell) keeps the straight-away goal.
    cell is the safe cell chosen (arena frame), or None when no cell was used. Pass it
    back as previous_cell next cycle; robot_yaw (odom frame), turn_weight and stickiness
    are passed on to safe_region_goal (anti-jitter, see there).
    """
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
        if arena is not None:
            (width, height, clearance, start_x, start_y, start_yaw,
             corner_weight, corner_radius) = arena
            robot = odom_to_arena(robot_x, robot_y, start_x, start_y, start_yaw)
            opponent = odom_to_arena(opponent_x, opponent_y, start_x, start_y, start_yaw)
            heading = None if robot_yaw is None else robot_yaw + start_yaw
            target = safe_region_goal(robot, opponent, width, height, clearance,
                                      corner_weight=corner_weight,
                                      corner_radius=corner_radius,
                                      heading=heading, turn_weight=turn_weight,
                                      previous_cell=previous_cell,
                                      stickiness=stickiness)
            if target is not None:
                goal_x, goal_y = arena_to_odom(target[0], target[1],
                                               start_x, start_y, start_yaw)
                step = math.hypot(goal_x - robot_x, goal_y - robot_y)
                # already on the best cell: hold, keeping the straight-away direction
                goal_yaw = (math.atan2(goal_y - robot_y, goal_x - robot_x)
                            if step > 1e-6 else math.atan2(dy, dx))
                return goal_x, goal_y, goal_yaw, target[2]
    else:
        return None

    goal_x = robot_x + length * dx / distance
    goal_y = robot_y + length * dy / distance
    return goal_x, goal_y, math.atan2(dy, dx), None


## Borrowed from lab 8 then modified
def bezier_curve(p0, p1, p2, p3, t):
    """Cubic Bezier interpolation between 4 control points."""
    return (1 - t)**3 * p0 + 3*(1 - t)**2*t*p1 + 3*(1 - t)*t**2*p2 + t**3*p3


def bezier_waypoints(start, yaw, goal, offset=CONTROLLED_POINT_OFFSET):
    """
    Cubic Bezier for the axle centre: leaves `start` along `yaw`, arrives along
    the goal direction. It ends `offset` short of `goal`, so that the controlled
    point (offset ahead of the axle) is on the goal when the robot gets there.

    Returns [(x, y, theta)] resampled by waypoints_from_vertices.
    """
    gx, gy, gyaw = goal
    end = np.array([gx - offset * math.cos(gyaw), gy - offset * math.sin(gyaw)])
    chord = np.linalg.norm(end - start)
    h = chord / 3.0
    p1 = start + h * np.array([math.cos(yaw), math.sin(yaw)])
    p2 = end - h * np.array([math.cos(gyaw), math.sin(gyaw)])
    n = max(int(math.ceil(chord / WAYPOINT_SPACING)), 2)
    vertices = [bezier_curve(start, p1, p2, end, t) for t in np.linspace(0.0, 1.0, n + 1)]
    return waypoints_from_vertices(vertices)



def waypoints_from_vertices(vertices, spacing=WAYPOINT_SPACING):
    """Resample a vertex list into (x, y, theta) waypoints."""
    points = []
    for i in range(len(vertices) - 1):
        a = np.asarray(vertices[i], dtype=float)
        b = np.asarray(vertices[i + 1], dtype=float)
        length = np.linalg.norm(b - a)
        steps = max(int(length / spacing), 1)
        for step in range(steps):
            points.append(a + (b - a) * (step / steps))
    points.append(np.asarray(vertices[-1], dtype=float))

    # Drop near-duplicates. The threshold has to scale with `spacing`: two
    # points a micrometre apart are a resampling artefact, but discrete
    # curvature would read them as a turn over ~zero arc length and report
    # thousands of 1/m, which the velocity profile then crawls through.
    min_gap = 0.25 * spacing
    deduped = [points[0]]
    for p in points[1:]:
        if np.linalg.norm(p - deduped[-1]) > min_gap:
            deduped.append(p)
    if np.linalg.norm(points[-1] - deduped[-1]) > 1e-9:
        deduped.append(points[-1])     # never drop the goal
    points = deduped

    thetas = []
    for i in range(len(points) - 1):
        delta = points[i + 1] - points[i]
        thetas.append(np.arctan2(delta[1], delta[0]))
    thetas.append(thetas[-1] if thetas else 0.0)
    return [(points[i][0], points[i][1], thetas[i]) for i in range(len(points))]


def time_parameterise(waypoints, v0=0.0, v_cruise=V_CRUISE, a_max=A_MAX,
                      w_max=MAX_ANGULAR, v_min=V_MIN,
                      half_sep=HALF_SEPARATION, wheel_max=WHEEL_SPEED_LIMIT):
    """[(x, y, theta)] -> [(t, x, y, theta, v)] at a feasible speed profile.

    v0 is the speed to start at: the speed the previous plan prescribed for
    "now". Plans are rebuilt every cycle, so starting from 0 each time would
    keep the reference speed near zero and the robot would never get going.

    Forward pass caps acceleration out of the start, backward pass guarantees
    we can still stop (and can slow down *before* a tight corner, which a
    pointwise limit cannot see). The trapezoid is emergent, not special-cased.
    """
    points = [np.asarray(w[:2], dtype=float) for w in waypoints]
    n = len(points)
    if n < 2:
        return [(0.0, waypoints[0][0], waypoints[0][1], waypoints[0][2], 0.0)]

    ds = np.array([np.linalg.norm(points[i + 1] - points[i])
                   for i in range(n - 1)])
    kappa = path_curvature(points)

    # Curvature limit. Turn rate is v * kappa (<= w_max), and the faster wheel
    # needs v * (1 + kappa * HALF_SEPARATION) (<= WHEEL_SPEED_LIMIT): both limits
    # matter, because v and omega share the wheels. The floor matters too: a
    # polyline corner has effectively infinite curvature, which would otherwise
    # stop the clock outright.
    k = np.maximum(kappa, 1e-9)
    v_lim = np.where(kappa > 1e-9,
                     np.minimum(w_max / k, wheel_max / (1.0 + k * half_sep)),
                     v_cruise)
    v_lim = np.clip(v_lim, min(v_min, v_cruise), v_cruise)

    v = v_lim.copy()
    v[0] = min(v0, v_lim[0])
    for i in range(1, n):                     # forward: acceleration limit
        v[i] = min(v[i], np.sqrt(v[i - 1]**2 + 2.0 * a_max * ds[i - 1]))
    v[-1] = 0.0
    for i in range(n - 2, -1, -1):            # backward: must be able to stop
        v[i] = min(v[i], np.sqrt(v[i + 1]**2 + 2.0 * a_max * ds[i]))

    t = np.zeros(n)
    for i in range(1, n):
        v_avg = 0.5 * (v[i - 1] + v[i])
        t[i] = t[i - 1] + ds[i - 1] / max(v_avg, 1e-6)

    return [(float(t[i]), float(points[i][0]), float(points[i][1]),
             float(waypoints[i][2]), float(v[i]))
            for i in range(n)]


def path_curvature(points):
    """Discrete curvature at each point, from the turn between neighbours."""
    n = len(points)
    kappa = np.zeros(n)
    for i in range(1, n - 1):
        before = points[i] - points[i - 1]
        after = points[i + 1] - points[i]
        len_b = np.linalg.norm(before)
        len_a = np.linalg.norm(after)
        if len_b < 1e-9 or len_a < 1e-9:
            continue
        # signed turn between consecutive tangents, wrapped to [-pi, pi]
        turn = np.arctan2(after[1], after[0]) - np.arctan2(before[1], before[0])
        turn = (turn + np.pi) % (2.0 * np.pi) - np.pi
        kappa[i] = abs(turn) / (0.5 * (len_b + len_a))
    if n > 2:
        kappa[0], kappa[-1] = kappa[1], kappa[-2]
    return kappa


# fillet_corners / fillet_radius_for round the corners of a polyline path (e.g. one
# with obstacle-avoidance vertices). A two-point start->goal path has no corners, so
# the plan above does not use them; they are kept for later.
def fillet_corners(vertices, spacing=WAYPOINT_SPACING,
                   max_radius=FILLET_RADIUS):
    """Round each corner with a cubic Bezier, sized from the corner angle.

    Sampled at roughly `spacing` so the later resample cannot flatten the arc
    back into a polygon -- the velocity profile reads curvature off these
    points, and a polygon has none along its chords and spikes at its joins.
    """
    if len(vertices) < 3:
        return [np.asarray(v, dtype=float) for v in vertices]

    smoothed = [np.asarray(vertices[0], dtype=float)]
    for i in range(1, len(vertices) - 1):
        previous = np.asarray(vertices[i - 1], dtype=float)
        corner = np.asarray(vertices[i], dtype=float)
        following = np.asarray(vertices[i + 1], dtype=float)

        into = previous - corner
        out_of = following - corner
        into_len = np.linalg.norm(into)
        out_len = np.linalg.norm(out_of)
        if into_len < 1e-9 or out_len < 1e-9:
            smoothed.append(corner)
            continue

        into_u = into / into_len
        out_u = out_of / out_len
        # angle between the legs; the direction change is pi minus that
        cos_legs = float(np.clip(np.dot(into_u, out_u), -1.0, 1.0))
        turn = np.pi - np.arccos(cos_legs)

        wanted = fillet_radius_for(turn)
        # Never eat more than half a leg, or neighbouring fillets collide.
        radius = min(max(wanted, 0.0), max_radius, into_len / 2.0, out_len / 2.0)
        # Short legs would cap the radius down to a micro-arc whose curvature
        # is far worse than the sharp corner it replaces. Leave those alone
        # and let the velocity profile slow down through them instead.
        if radius < MIN_FILLET:
            smoothed.append(corner)
            continue

        p0 = corner + radius * into_u
        p3 = corner + radius * out_u
        n = max(int(np.ceil(2.0 * radius / spacing)), 4)
        for t in np.linspace(0.0, 1.0, n):
            smoothed.append(bezier_curve(p0, corner, corner, p3, t))

    smoothed.append(np.asarray(vertices[-1], dtype=float))
    return smoothed


def fillet_radius_for(turn_angle, v_cruise=V_CRUISE, w_max=MAX_ANGULAR):
    """Smallest fillet that still allows `v_cruise` through the corner.

    The cubic fillet below is not a circular arc; its peak curvature is
    (8/3) * sin(d/2) / (r * cos(d/2)^2) for a direction change d. Holding
    cruise speed needs curvature <= w_max / v_cruise, so invert for r.
    """
    half = 0.5 * abs(turn_angle)
    if half < 1e-6:
        return 0.0
    if half >= 0.5 * np.pi - 1e-6:        # reversal, no radius is enough
        return FILLET_RADIUS
    peak = (8.0 / 3.0) * np.sin(half) / (np.cos(half) ** 2)
    return peak * v_cruise / w_max


class PathPlanningNode(Node):
    def __init__(self):
        super().__init__('path_planning_node')

        self.declare_parameter('bot_name', 'tyler')
        self.declare_parameter('odom_frame', 'odom')
        self.declare_parameter('base_frame', 'base_footprint')
        self.declare_parameter('robot_start_x', ROBOT_START_X)
        self.declare_parameter('robot_start_y', ROBOT_START_Y)
        self.declare_parameter('robot_start_yaw', ROBOT_START_YAW)
        self.declare_parameter('cruise_speed', V_CRUISE)
        self.declare_parameter('pursuer_speed', PURSUER_SPEED)
        self.declare_parameter('evader_speed', EVADER_SPEED)
        self.declare_parameter('w_max', MAX_ANGULAR)
        self.declare_parameter('wheel_separation', 2.0 * HALF_SEPARATION)
        self.declare_parameter('wheel_max', WHEEL_SPEED_LIMIT)
        self.declare_parameter('controlled_point_offset', CONTROLLED_POINT_OFFSET)
        self.declare_parameter('arena_clip', True)
        self.declare_parameter('arena_width', ARENA_WIDTH)
        self.declare_parameter('arena_height', ARENA_HEIGHT)
        self.declare_parameter('path_wall_margin', PATH_WALL_MARGIN)
        self.declare_parameter('safe_region', True)
        self.declare_parameter('goal_wall_clearance', GOAL_WALL_CLEARANCE)
        self.declare_parameter('corner_weight', CORNER_WEIGHT)
        self.declare_parameter('corner_radius', CORNER_RADIUS)
        self.declare_parameter('cell_stickiness', CELL_STICKINESS)
        self.declare_parameter('turn_weight', TURN_WEIGHT)
        self.bot = self.get_parameter('bot_name').value
        self.odom_frame = self.get_parameter('odom_frame').value
        self.base_frame = self.get_parameter('base_frame').value
        self.start_x = self.get_parameter('robot_start_x').value
        self.start_y = self.get_parameter('robot_start_y').value
        self.start_yaw = self.get_parameter('robot_start_yaw').value
        self.cruise_speed = self.get_parameter('cruise_speed').value
        self.pursuer_speed = self.get_parameter('pursuer_speed').value
        self.evader_speed = self.get_parameter('evader_speed').value
        self.w_max = self.get_parameter('w_max').value
        self.half_sep = self.get_parameter('wheel_separation').value / 2.0
        self.wheel_max = self.get_parameter('wheel_max').value
        if not all(math.isfinite(x) and x > 0.0 for x in (
                self.cruise_speed, self.pursuer_speed, self.evader_speed,
                self.w_max, self.half_sep, self.wheel_max)):
            raise ValueError('Speed and wheel parameters must be finite and positive')
        self.offset = self.get_parameter('controlled_point_offset').value
        self.arena_clip = self.get_parameter('arena_clip').value
        self.arena_width = self.get_parameter('arena_width').value
        self.arena_height = self.get_parameter('arena_height').value
        self.path_wall_margin = self.get_parameter('path_wall_margin').value
        self.safe_region = self.get_parameter('safe_region').value
        self.goal_wall_clearance = self.get_parameter('goal_wall_clearance').value
        self.corner_weight = self.get_parameter('corner_weight').value
        self.corner_radius = self.get_parameter('corner_radius').value
        self.cell_stickiness = self.get_parameter('cell_stickiness').value
        self.turn_weight = self.get_parameter('turn_weight').value
        self.safe_cell = None   # evader's chosen cell (arena frame), kept between cycles

        self.opponent_position = None
        self.last_opponent_time = None
        self.game_state = 'IDLE'
        self.role = 'idle'

        # the previous trajectory, so the next one can start at its current speed
        self.prev_t = None
        self.prev_v = None
        self.prev_start = None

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
        if msg.data != self.role:
            self.reset_reference()
            self.safe_cell = None
        self.role = msg.data

    def role_speed(self):
        cap = self.pursuer_speed if self.role == "pursuer" else self.evader_speed
        return min(self.cruise_speed, cap, self.wheel_max)

    def create_waypoint(self, x, y, yaw, stamp):
        # Every waypoint owns its header. ROS 2 Python messages store the object
        # you assign instead of copying it, so sharing one Header between
        # waypoints would give them all the same stamp.
        waypoint = PoseStamped()
        waypoint.header.frame_id = self.odom_frame
        waypoint.header.stamp = stamp
        waypoint.pose.position.x = float(x)
        waypoint.pose.position.y = float(y)
        waypoint.pose.position.z = 0.0
        waypoint.pose.orientation.z = math.sin(yaw / 2.0)
        waypoint.pose.orientation.w = math.cos(yaw / 2.0)
        return waypoint

    # ------------------------------------------------------------------
    # reference-speed bookkeeping (see module docstring)
    # ------------------------------------------------------------------
    def reference_speed(self, now):
        """Speed the previous trajectory prescribes for the current time."""
        if self.prev_t is None:
            return 0.0
        elapsed = (now - self.prev_start).nanoseconds * 1e-9
        return float(np.interp(elapsed, self.prev_t, self.prev_v))

    def reset_reference(self):
        self.prev_t = None
        self.prev_v = None
        self.prev_start = None

    def publish_empty(self, path):
        self.reset_reference()
        self.safe_cell = None
        self.path_pub.publish(path)

    def clip_to_arena(self, waypoints, offset):
        """clip_path_to_arena with this node's arena (no-op if arena_clip is off)."""
        if not self.arena_clip:
            return waypoints, False
        return clip_path_to_arena(
            waypoints, offset, self.arena_width, self.arena_height,
            self.start_x, self.start_y, self.start_yaw, self.path_wall_margin)

    def publish_pivot(self, path, now, robot_pose, goal):
        """Two waypoints with IDENTICAL stamps: actuation's untimed mode (turn in place
        if the goal is far off its heading, then drive at the goal).

        The straight line to the goal is cut where it leaves the arena, so the robot
        drives at most up to the boundary (goal = its own position -> stay put)."""
        robot_x, robot_y, robot_yaw = robot_pose
        goal_x, goal_y, goal_yaw = goal
        line = waypoints_from_vertices([(robot_x, robot_y), (goal_x, goal_y)])
        line, clipped = self.clip_to_arena(line, 0.0)
        if clipped:
            goal_x, goal_y = line[-1][0], line[-1][1]
            self.get_logger().warn(
                "ARENA: goal moved back to the boundary", throttle_duration_sec=1.0)
        self.reset_reference()
        path.poses = [
            self.create_waypoint(robot_x, robot_y, robot_yaw, now.to_msg()),
            self.create_waypoint(goal_x, goal_y, goal_yaw, now.to_msg()),
        ]
        self.path_pub.publish(path)

    # ------------------------------------------------------------------
    def planning_callback(self):
        now = self.get_clock().now()
        path = Path()
        path.header.stamp = now.to_msg()
        path.header.frame_id = self.odom_frame

        if not can_move(self.game_state, self.role):
            self.publish_empty(path)
            return

        robot_pose = self.get_pose()
        if robot_pose is None or self.opponent_position is None:
            self.publish_empty(path)
            return

        opponent_age = (now - self.last_opponent_time).nanoseconds * 1e-9
        if not 0.0 <= opponent_age <= SENSOR_TIMEOUT:

            self.get_logger().warn(
                f"STALE DATA: opponent_age={opponent_age:.3f}s",
                throttle_duration_sec=0.5
            )

            self.publish_empty(path)
            return

        robot_x, robot_y, robot_yaw = robot_pose
        opponent_x, opponent_y = self.opponent_position
        if not all(math.isfinite(value) for value in (
                robot_x, robot_y, robot_yaw, opponent_x, opponent_y)):
            self.publish_empty(path)
            return

        arena = None
        if self.safe_region:
            arena = (self.arena_width, self.arena_height, self.goal_wall_clearance,
                     self.start_x, self.start_y, self.start_yaw,
                     self.corner_weight, self.corner_radius)
        goal = calculate_goal(
            robot_x, robot_y, opponent_x, opponent_y, self.role, arena,
            robot_yaw=robot_yaw, turn_weight=self.turn_weight,
            previous_cell=self.safe_cell, stickiness=self.cell_stickiness)
        if goal is None:
            self.publish_empty(path)
            return
        goal_x, goal_y, goal_yaw, self.safe_cell = goal
        goal = (goal_x, goal_y, goal_yaw)

        # The curve is for the axle centre, which ends `offset` behind the goal.
        end_x = goal_x - self.offset * math.cos(goal_yaw)
        end_y = goal_y - self.offset * math.sin(goal_yaw)
        # How far ahead of the robot the end point is along the pursue/flee direction.
        # (Not its bearing from the robot: a robot that is not facing the opponent sees
        # the end point at any angle, so a pursuer inside STANDOFF would not hold still.)
        along = ((end_x - robot_x) * math.cos(goal_yaw)
                 + (end_y - robot_y) * math.sin(goal_yaw))
        bearing = wrap_angle(math.atan2(end_y - robot_y, end_x - robot_x) - robot_yaw)

        if along < MIN_TRAJ_LENGTH or abs(bearing) > PIVOT_ANGLE:
            # Hold still (goal reached or behind us), or pivot first: identical
            # stamps select actuation's untimed goal tracking.
            self.publish_pivot(path, now, robot_pose, goal)
            return

        waypoints = bezier_waypoints(
            np.array([robot_x, robot_y]), robot_yaw, goal, self.offset)

        # Stop at the arena boundary: cut the path where it would leave the arena.
        # time_parameterise() ends every path at rest, so the robot brakes to a stop
        # on the last point that is still inside.
        n_before = len(waypoints)
        waypoints, clipped = self.clip_to_arena(waypoints, self.offset)
        if clipped:
            self.get_logger().warn(
                f"ARENA: path cut at the boundary ({len(waypoints)} of {n_before} points kept)",
                throttle_duration_sec=1.0)
        if len(waypoints) < 2:
            # The curve leaves the arena right away (the robot is at a wall, facing it).
            # Holding still would freeze it facing the wall even when the goal is inside,
            # so use the pivot path: turn toward the goal, cut at the boundary if the
            # goal itself is outside.
            self.publish_pivot(path, now, robot_pose, goal)
            return

        speed = self.role_speed()
        timed = time_parameterise(
            waypoints,
            v0=min(self.reference_speed(now), speed),
            v_cruise=speed,
            w_max=self.w_max,
            half_sep=self.half_sep,
            wheel_max=self.wheel_max,
        )
        ts, xs, ys, thetas, vs = zip(*timed)

        self.prev_t = np.array(ts)
        self.prev_v = np.array(vs)
        self.prev_start = now

        for t, x, y, theta in zip(ts, xs, ys, thetas):
            # actuation tracks the point `offset` ahead of the axle
            stamp = (now + Duration(seconds=float(t))).to_msg()
            path.poses.append(self.create_waypoint(
                x + self.offset * math.cos(theta),
                y + self.offset * math.sin(theta),
                theta, stamp))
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