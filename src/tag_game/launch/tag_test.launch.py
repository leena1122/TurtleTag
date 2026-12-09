"""
tag_test.launch.py -- start Tyler's stack with one command.

  ros2 launch tag_game tag_test.launch.py game:=true robot_start_x:=0.2 robot_start_y:=0.2

Starts sense_opponent, path_planning_node and actuation_node.
  game:=true    also start game_node (then send "start" on /game/command)
  record:=true  also record a rosbag named <bag>

Arena size and start pose go to every node that needs them, so they always
agree. The start pose is where Tyler sits (arena frame) when its odometry
reads zero, i.e. where it was when bringup started.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

from tag_game.motion_model import (
    V_MAX, W_MAX, WHEEL_MAX, WHEEL_SEPARATION, OFFSET, K1, K2,
    TURN_ANGLE, K_TURN, CONTROL_HZ, TAG_RADIUS, OPPONENT_CLEARANCE,
    ARENA_WIDTH, ARENA_LENGTH, START_X, START_Y, START_YAW,
    FOOTPRINT_RADIUS, BOUNDARY_BUFFER, HARD_WALL_MARGIN, TF_TIMEOUT,
    NOMINAL_ACCEL, NOMINAL_ANGULAR_ACCEL, BRAKING_LATENCY, INNER_WHEEL_MIN,
)
from tag_game.path_planning_node import PlannerConfig


BAG_TOPICS = [
    '/scan', '/odom', '/tf', '/tf_static',
    '/opponent_position', '/range_to_opponent',
    '/tyler/plan', '/cmd_vel', '/game/state', '/tyler/role',
    '/game/command', '/game/tag_event', '/game/score',
]

# name: (default, description)
ARGS = {
    'v_max':             ('0.2',  'top speed, m/s (evader)'),
    'pursuer_speed':     ('0.15', 'top speed while pursuing, m/s'),
    'evader_speed':      ('0.2',  'top speed while evading, m/s'),
    'arena_width':       ('2.0',  'arena size along x, m'),
    'arena_height':      ('1.5',  'arena size along y, m'),
    'robot_start_x':     ('0.0',  'start x in arena frame, m'),
    'robot_start_y':     ('0.0',  'start y in arena frame, m'),
    'robot_start_yaw':   ('0.0',  'start heading vs arena +x, rad'),
    'tag_radius':        ('0.3',  'range below this is a tag, m'),
    'hold_sec':          ('3.0',  'evader head start at game start, s'),
    'tag_hold_sec':      ('1.0',  'evader head start after a tag, s'),
    'separation_factor': ('1.25', 'after a tag, wait until range >= this * tag_radius'),
}


def num(name):
    """Launch argument as a float parameter (so '0' isn't passed as an int)."""
    return ParameterValue(LaunchConfiguration(name), value_type=float)


def generate_launch_description():
    arena = {
        'arena_width': num('arena_width'),
        'arena_height': num('arena_height'),
        'robot_start_x': num('robot_start_x'),
        'robot_start_y': num('robot_start_y'),
        'robot_start_yaw': num('robot_start_yaw'),
    }

    return LaunchDescription(
        [DeclareLaunchArgument(k, default_value=d, description=desc)
         for k, (d, desc) in ARGS.items()]
        + [
            DeclareLaunchArgument('game', default_value='true',
                                  description='also start game_node'),
            DeclareLaunchArgument('record', default_value='false',
                                  description='also record a rosbag'),
            DeclareLaunchArgument('bag', default_value='run1',
                                  description='rosbag output folder name'),

            Node(package='tag_game', executable='sense_opponent',
                 output='screen', emulate_tty=True,
                 parameters=[arena]),
            Node(package='tag_game', executable='path_planning_node',
                 output='screen', emulate_tty=True,
                 parameters=[dict(arena,
                                  cruise_speed=num('v_max'),
                                  pursuer_speed=num('pursuer_speed'),
                                  evader_speed=num('evader_speed'))]),
            Node(package='tag_game', executable='actuation_node',
                 output='screen', emulate_tty=True,
                 parameters=[dict(arena,
                                  v_max=num('v_max'),
                                  pursuer_speed=num('pursuer_speed'),
                                  evader_speed=num('evader_speed'))]),
            Node(package='tag_game', executable='game_node',
                 output='screen', emulate_tty=True,
                 condition=IfCondition(LaunchConfiguration('game')),
                 parameters=[{
                     'tag_radius': num('tag_radius'),
                     'hold_sec': num('hold_sec'),
                     'tag_hold_sec': num('tag_hold_sec'),
                     'separation_factor': num('separation_factor'),
                 }]),

            ExecuteProcess(cmd=['ros2', 'bag', 'record', '-o', LaunchConfiguration('bag')]
                           + BAG_TOPICS,
                           output='screen',
                           condition=IfCondition(LaunchConfiguration('record'))),
        ])
