"""
tag_test.launch.py -- start the single-robot test stack with one command.

  ros2 launch tag_game tag_test.launch.py v_max:=0.1 record:=true bag:=run1

Starts sense_opponent, path_planning_node and actuation_node.
  game:=true    also start game_node (send "start" on /game/command)
  game:=false   (default) fake /game/state and /tyler/role from another terminal
  record:=true  also record a rosbag named <bag>

Robot bringup still runs on the robot itself. Fake state/role publishers are
deliberately NOT started here: a launched publisher would fight a manual one.
NOTE: sense_opponent's arena/start are hard-coded constants; keep them equal to
robot_start_x/y below.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

BAG_TOPICS = [
    '/scan', '/odom', '/tf', '/tf_static',
    '/opponent_position', '/range_to_opponent',
    '/tyler/plan', '/cmd_vel', '/game/state', '/tyler/role',
]


def generate_launch_description():
    v_max = LaunchConfiguration('v_max')
    start_x = LaunchConfiguration('robot_start_x')
    start_y = LaunchConfiguration('robot_start_y')
    game = LaunchConfiguration('game')
    record = LaunchConfiguration('record')
    bag = LaunchConfiguration('bag')

    return LaunchDescription([
        DeclareLaunchArgument('v_max', default_value='0.1',
                              description='actuation speed cap, m/s'),
        DeclareLaunchArgument('robot_start_x', default_value='1.0',
                              description='robot start in arena frame (match sense_opponent)'),
        DeclareLaunchArgument('robot_start_y', default_value='1.0',
                              description='robot start in arena frame (match sense_opponent)'),
        DeclareLaunchArgument('game', default_value='false',
                              description='also start game_node'),
        DeclareLaunchArgument('record', default_value='false',
                              description='also record a rosbag'),
        DeclareLaunchArgument('bag', default_value='run1',
                              description='rosbag output folder name'),

        Node(package='tag_game', executable='sense_opponent',
             output='screen', emulate_tty=True),
        Node(package='tag_game', executable='path_planning_node',
             output='screen', emulate_tty=True,
             parameters=[{'robot_start_x': start_x, 'robot_start_y': start_y}]),
        Node(package='tag_game', executable='actuation_node',
             output='screen', emulate_tty=True,
             parameters=[{'v_max': v_max}]),

        Node(package='tag_game', executable='game_node',
             output='screen', emulate_tty=True,
             condition=IfCondition(game)),

        ExecuteProcess(cmd=['ros2', 'bag', 'record', '-o', bag] + BAG_TOPICS,
                       output='screen', condition=IfCondition(record)),
    ])
