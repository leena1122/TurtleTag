"""TurtleTag V7 stack. Keep hardware bringup in a separate terminal.

Default commands are remapped to /debug/cmd_vel for motor-disconnected tests.
Only set cmd_vel_topic:=/cmd_vel after completing supervised validation.
All model/arena settings are distributed to their relevant nodes here.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from tag_game.motion_model import (
    V_MAX, W_MAX, WHEEL_MAX, WHEEL_SEPARATION, OFFSET, K1, K2,
    TURN_ANGLE, K_TURN, CONTROL_HZ, TAG_RADIUS, OPPONENT_CLEARANCE,
    ARENA_WIDTH, ARENA_LENGTH, START_X, START_Y, START_YAW,
    FOOTPRINT_RADIUS, BOUNDARY_BUFFER, HARD_WALL_MARGIN, TF_TIMEOUT,
    NOMINAL_ACCEL, NOMINAL_ANGULAR_ACCEL, BRAKING_LATENCY, INNER_WHEEL_MIN,
)
from tag_game.path_planning_node import PlannerConfig


BAG_TOPICS = [
    '/scan', '/odom', '/tf', '/tf_static', '/joint_states',
    '/opponent_position', '/range_to_opponent', '/tyler/plan',
    '/cmd_vel', '/game/state', '/tyler/role', '/game/tag_event', '/game/score',
    '/game/command','/tyler/maneuver','/tyler/maneuver_result','/tyler/applied_cmd',
]


def build_nodes(context):
    def arg(name):
        return LaunchConfiguration(name).perform(context)

    def number(name):
        return float(arg(name))

    v_max, w_max = number('v_max'), number('w_max')
    width,length = number('arena_width'),number('arena_length')
    start_x = width/2 if arg('robot_start_x')=='center' else number('robot_start_x')
    start_y = length/2 if arg('robot_start_y')=='center' else number('robot_start_y')
    arena = dict(robot_start_x=start_x,
                 robot_start_y=start_y,
                 robot_start_yaw=number('robot_start_yaw'),
                 arena_width=number('arena_width'),
                 arena_length=number('arena_length'))
    cfg = PlannerConfig(
        arena_width=arena['arena_width'], arena_length=arena['arena_length'],
        offset=number('l'), tracking_k1=number('k1'), tracking_k2=number('k2'),
        actuator_v_max=v_max, actuator_w_max=w_max,
        nominal_v_max=0.9*v_max, nominal_w_max=0.8*w_max,
        wheel_separation=number('wheel_separation'), wheel_max=number('wheel_max'),
        inner_wheel_min=number('inner_wheel_min'),
        turn_in_place_angle=number('turn_in_place_angle'), k_turn=number('k_turn'),
        tag_radius=number('tag_radius'), opponent_clearance=number('opponent_clearance'),
        footprint_radius=number('footprint_radius'), boundary_buffer=number('boundary_buffer'),
        hard_wall_margin=number('hard_wall_margin'), nominal_accel=number('nominal_accel'),
        nominal_angular_accel=number('nominal_angular_accel'),
        terminal_brake_time=number('terminal_brake_time'), braking_latency=number('braking_latency'))
    cfg.validate()
    if not 0 < number('sensor_timeout') <= number('range_timeout_sec'):
        raise ValueError('invalid freshness configuration')
    if not 0 < number('planning_rate') <= 20 or number('max_planning_time') <= 0:
        raise ValueError('invalid planning timing')  # Fail before launching any motor publisher if limits conflict.
    if not (cfg.footprint_radius <= arena['robot_start_x'] <= cfg.arena_width-cfg.footprint_radius
            and cfg.footprint_radius <= arena['robot_start_y'] <= cfg.arena_length-cfg.footprint_radius):
        raise ValueError('robot start does not fit footprint inside arena; calibrate start')
    # Model's tracking timestep is 0.05 s, so fix actuator to 20 Hz.
    planner_params = dict(vars(cfg), **{k:v for k,v in arena.items() if k.startswith('robot_start')},
                          tf_timeout=number('tf_timeout'), sensor_timeout=number('sensor_timeout'),
                          planning_rate=number('planning_rate'),max_planning_time=number('max_planning_time'))
    actuator_params = dict(robot_start_x=arena['robot_start_x'], robot_start_y=arena['robot_start_y'],
                           robot_start_yaw=arena['robot_start_yaw'], arena_width=cfg.arena_width,
                           arena_height=cfg.arena_length, hard_wall_margin=cfg.hard_wall_margin,
                           arena_margin=cfg.hard_wall_margin-cfg.offset, arena_guard=True,
                           footprint_radius=cfg.footprint_radius,inner_wheel_min=cfg.inner_wheel_min,
                           control_hz=CONTROL_HZ, k1=cfg.tracking_k1, k2=cfg.tracking_k2,
                           l=cfg.offset, v_max=v_max, w_max=w_max, wheel_separation=cfg.wheel_separation,
                           wheel_max=cfg.wheel_max, turn_in_place_angle=cfg.turn_in_place_angle,
                           k_turn=cfg.k_turn, tf_timeout=number('tf_timeout'),
                           nominal_accel=cfg.nominal_accel, nominal_angular_accel=cfg.nominal_angular_accel,
                           braking_latency=cfg.braking_latency,scan_timeout=number('scan_timeout'))
    topic = arg('cmd_vel_topic')
    if topic not in ('/cmd_vel','/debug/cmd_vel'):
        raise ValueError('cmd_vel_topic must be /debug/cmd_vel or /cmd_vel')
    bag_topics = list(dict.fromkeys(BAG_TOPICS+[topic]))
    return [
        Node(package='tag_game', executable='sense_opponent', output='screen', emulate_tty=True,
             parameters=[dict(arena,wall_margin=number('wall_margin'))]),
        Node(package='tag_game', executable='path_planning_node', output='screen', emulate_tty=True,
             parameters=[planner_params]),
        Node(package='tag_game', executable='actuation_node', output='screen', emulate_tty=True,
             parameters=[actuator_params], remappings=[('cmd_vel', topic)]),
        Node(package='tag_game', executable='game_node', output='screen', emulate_tty=True,
             parameters=[{'tag_radius':cfg.tag_radius,'tag_data_timeout':number('sensor_timeout'),
                          'range_timeout_sec':number('range_timeout_sec'),
                          'hold_sec':number('hold_sec'),'separation_factor':number('separation_factor'),
                          'separation_confirm_sec':number('separation_confirm_sec'),
                          'separation_timeout':number('separation_timeout'),'spin_timeout':number('spin_timeout'),
                          'reset_timeout':number('reset_timeout')}], condition=IfCondition(LaunchConfiguration('game'))),
        ExecuteProcess(cmd=['ros2','bag','record','-o',arg('bag')]+bag_topics,
                       output='screen', condition=IfCondition(LaunchConfiguration('record'))),
    ]


def generate_launch_description():
    defaults = {
        'v_max':V_MAX, 'w_max':W_MAX, 'wheel_max':WHEEL_MAX,
        'wheel_separation':WHEEL_SEPARATION,'inner_wheel_min':INNER_WHEEL_MIN, 'l':OFFSET, 'k1':K1, 'k2':K2,
        'turn_in_place_angle':TURN_ANGLE, 'k_turn':K_TURN,
        'robot_start_x':'center', 'robot_start_y':'center', 'robot_start_yaw':START_YAW,
        'arena_width':ARENA_WIDTH, 'arena_length':ARENA_LENGTH,
        'tag_radius':TAG_RADIUS, 'opponent_clearance':OPPONENT_CLEARANCE,
        'footprint_radius':FOOTPRINT_RADIUS, 'boundary_buffer':BOUNDARY_BUFFER,
        'hard_wall_margin':HARD_WALL_MARGIN, 'tf_timeout':TF_TIMEOUT,
        'sensor_timeout':0.75,'range_timeout_sec':3.0,'wall_margin':0.0,'scan_timeout':0.35,
        'hold_sec':6.0,'separation_factor':1.25,'separation_confirm_sec':0.25,
        'separation_timeout':30.0,'spin_timeout':18.0,'reset_timeout':90.0,
        'planning_rate':10.0,'max_planning_time':0.12, 'nominal_accel':NOMINAL_ACCEL, 'nominal_angular_accel':NOMINAL_ANGULAR_ACCEL,
        'braking_latency':BRAKING_LATENCY,
        'terminal_brake_time':0.50, 'game':'false', 'record':'false', 'bag':'run1',
        'cmd_vel_topic':'/debug/cmd_vel',
    }
    return LaunchDescription([DeclareLaunchArgument(k, default_value=str(v))
                              for k,v in defaults.items()] + [OpaqueFunction(function=build_nodes)])
