#!/bin/bash
# reset_tag.sh -- stop every TurtleTag process on THIS machine so the next run starts clean.
#
# Usage (lab machine, inside the same distrobox/ROS environment the nodes ran in):
#   source install/setup.bash
#   bash reset_tag.sh
#
# Leftover nodes cause twitching: an old actuation_node publishing zeros fights the new one
# on /cmd_vel, and an old latched /game/state publisher hands "PLAYING" to every new node.
# This does NOT touch bringup on the robot. Restart bringup separately to reset odometry.
#
# Clean restart order afterwards:
#   1. (optional) put the robot back in the middle of the arena, restart bringup on the robot
#   2. sense_opponent, path_planning_node, actuation_node
#   3. state publisher with IDLE, role publisher
#   4. check: ros2 topic info /cmd_vel -v  -> exactly 1 publisher (actuation_node)
#   5. start the game LAST (PLAYING, or "start" on /game/command)

PATTERNS=("lib/tag_game/" "ros2 run tag_game" "ros2 topic pub" "ros2 bag record")

echo "Stopping TurtleTag processes..."
for p in "${PATTERNS[@]}"; do
    pkill -INT -f "$p"      # Ctrl-C style: actuation_node sends a final stop on exit
done
sleep 2
for p in "${PATTERNS[@]}"; do
    pkill -9 -f "$p"        # anything that ignored Ctrl-C
done

echo "Sending zero velocity to /cmd_vel..."
ros2 topic pub -r 10 -t 5 /cmd_vel geometry_msgs/msg/Twist "{}" > /dev/null

echo "Restarting the ROS daemon (clears cached node/topic lists)..."
ros2 daemon stop > /dev/null 2>&1
ros2 daemon start > /dev/null 2>&1

echo
echo "--- nodes still visible (should be only the robot's own, e.g. turtlebot3_node) ---"
ros2 node list
echo
echo "--- /cmd_vel publishers (should be 0 now) ---"
ros2 topic info /cmd_vel | grep -i "publisher count"
echo
echo "If any tag_game node is still listed, it is running on ANOTHER machine on this"
echo "ROS_DOMAIN_ID (e.g. a teammate's laptop). Stop it there."
