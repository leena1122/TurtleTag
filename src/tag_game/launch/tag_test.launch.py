"""
tag_test.launch.py -- start Tyler's stack with one command.

  ros2 launch tag_game tag_test.launch.py game:=true robot_start_x:=0.2 robot_start_y:=0.2

Starts sense_opponent, path_planning_node and actuation_node.
  game:=true    also start game_node: counts down and starts the match by itself
                (auto_start); send "start" on /game/command for the next match
  record:=true  also record a rosbag named <bag>
  quiet:=true   (default) only game_node prints here, so this terminal is the
                scoreboard; the other nodes log to ~/.ros/log. quiet:=false for debugging.

Demo:  ros2 launch tag_game tag_test.launch.py player:=Alice game_sec:=120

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
    'game_sec':          ('120.0', 'game clock, s of play'),
    'countdown_sec':     ('5.0',  'countdown before each match, s'),
    'cell_stickiness':   ('0.15', 'evader keeps its cell unless a new one is this much better, m'),
    'turn_weight':       ('0.05', 'evader prefers cells it already faces, m per rad'),
}


def num(name):
    """Launch argument as a float parameter (so '0' isn't passed as an int)."""
    return ParameterValue(LaunchConfiguration(name), value_type=float)


def robot_nodes(context):
    """sense/plan/act. With quiet:=true their output goes to ~/.ros/log only."""
    quiet = LaunchConfiguration('quiet').perform(context).lower() in ('true', '1')
    out = 'log' if quiet else 'screen'
    arena = {
        'arena_width': num('arena_width'),
        'arena_height': num('arena_height'),
        'robot_start_x': num('robot_start_x'),
        'robot_start_y': num('robot_start_y'),
        'robot_start_yaw': num('robot_start_yaw'),
    }
    return [
        Node(package='tag_game', executable='sense_opponent',
             output=out, emulate_tty=True,
             parameters=[arena]),
        Node(package='tag_game', executable='path_planning_node',
             output=out, emulate_tty=True,
             parameters=[dict(arena,
                              cruise_speed=num('v_max'),
                              pursuer_speed=num('pursuer_speed'),
                              evader_speed=num('evader_speed'),
                              cell_stickiness=num('cell_stickiness'),
                              turn_weight=num('turn_weight'))]),
        Node(package='tag_game', executable='actuation_node',
             output=out, emulate_tty=True,
             parameters=[dict(arena,
                              v_max=num('v_max'),
                              pursuer_speed=num('pursuer_speed'),
                              evader_speed=num('evader_speed'))]),
    ]


def generate_launch_description():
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
            DeclareLaunchArgument('quiet', default_value='true',
                                  description='only the scoreboard prints to this terminal'),
            DeclareLaunchArgument('player', default_value='Human',
                                  description='scoreboard name of the human player'),

            OpaqueFunction(function=robot_nodes),
            Node(package='tag_game', executable='game_node',
                 output='screen', emulate_tty=True,
                 condition=IfCondition(LaunchConfiguration('game')),
                 parameters=[{
                     'tag_radius': num('tag_radius'),
                     'hold_sec': num('hold_sec'),
                     'tag_hold_sec': num('tag_hold_sec'),
                     'separation_factor': num('separation_factor'),
                     'game_sec': num('game_sec'),
                     'countdown_sec': num('countdown_sec'),
                     'name_b': ParameterValue(LaunchConfiguration('player'),
                                              value_type=str),
                 }]),

            ExecuteProcess(cmd=['ros2', 'bag', 'record', '-o', LaunchConfiguration('bag')]
                           + BAG_TOPICS,
                           output='screen',
                           condition=IfCondition(LaunchConfiguration('record'))),
        ])