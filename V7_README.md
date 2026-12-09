# TurtleTag V7.0 — physical deployment with unchanged V6 opponent sensing

Incremental update to the physically tested V6 deployment branch `advanced-path-planner`, using the user's local configuration (tag radius 0.325 m; odom-zero arena pose 0.2, 0.2, 0). Preserve V6 as a Git commit/branch. No custom offline test/benchmark files or rosbag data are included. NumPy is still a runtime dependency. The project’s original lint tests are retained. No camera/ArUco code is included or modified.

## Runtime architecture

`path_planning_node` still publishes 31-point timestamped `nav_msgs/Path` at a nominal 10 Hz for game movement. It retains V6 six opponent hypotheses, wall/corner routes, circular axle footprint, directional swept-arc checks and nominal terminal braking. V7 adds shifted previous-plan candidate, continuity and early-motion costs, and smooth heading-based guided arcs. It simulates the same acceleration-limited point-offset controller used in `actuation_node` at 20 Hz. The latter remains the sole hardware `cmd_vel` publisher. It publishes its final actual command also on `tyler/applied_cmd` for planner initialization. Limits: v_max, w_max, |v|+wheel_separation/2*|w| <= wheel_max. No hard unmeasured inner-wheel pivot threshold in live tracking; inner_wheel_min remains a nominal candidate bound and soft tight-turn cost. This is an experimental motor-policy change, not proof that any wheel-feasible command is executable. The acceleration parameters (0.65 m/s² and 4.5 rad/s²) are provisional, normal command rates, not measured hardware dynamics; emergency stops or guard intervention can override them.

`pose_velocity.py` derives body forward and angular speed using a short pose window (~0.16 s), wrapped yaw increments and header timestamps. Invalid poses, timestamp gaps and teleports cause a stop until the estimator has valid data. Do not reset hardware odometry while the stack is active.

`sense_opponent.py` is byte-for-byte identical to the V6 physical deployment. It retains the original arena-filtered median of LiDAR returns, original scan/pose processing, topic names and range convention. No clustering, association, extrinsic correction or explicit NaN invalidation is introduced. The planner retains its existing V6 timestamp-based opponent velocity tracker and configurable 0.75 s freshness threshold; the game retains the V7 fresh-range checks and 3 s watchdog. Missing detections may stop publishing, and other objects inside the arena can be mistaken for the opponent. Keep the arena clear; the tag and separation rules rely on the accuracy of this unchanged detector.

The opponent sensing node is unchanged. Separately, actuation independently checks fresh raw scan, pose, measured twist and arena before motion, including special maneuvers. It uses a sampled swept circular disk with interpolation padding and approximate braking continuation; radius 0.15 m plus 0.025 m scan buffer. The guard can stop motion if the route is obstructed. This is a last-resort safety interlock, not a full obstacle-avoidance planner or a human-safety-rated system. Keep people, furniture and other objects out of the arena. Scan plane blind spots, motion during scans, latency, slip and drift can defeat the model. Use an independent physical stop. Never disable the guard to get through a blockage. This is an actuator safety feature retained from V7, not an opponent identification change.

## Game states and roles

* `start`: from IDLE/GAME_OVER/ERROR requires fresh odometry. Saves first game start pose in odom, retains that original pose until game node restart; score resets, first pursuer is Tyler. Initial HOLD remains six seconds. Require fresh range before PLAYING.
* `PLAYING`: both bots move; fresh valid range below tag_radius registers a tag.
* `TAG`: swap roles, disable gameplay paths and tags, request a single positive full turn in place on Kiwi. Kiwi brakes first, then tracks wrapped heading increments. At the first nonzero maneuver command it sends a `started` acknowledgement; game requests the existing buzzer at that moment. Actual audible synchronization depends on ROS and sound service latency. No buzzer if the maneuver never starts. Spin target 2π, tolerance 0.035 rad on approach (~2°), overshoot beyond 0.08 rad or >4.5 cm estimated axle drift faults; wait for low measured motion before acknowledging done. Spin timeout 18 s. The human operator must remain stopped while Kiwi spins. If a tags-to-win condition is met, finish the spin before GAME_OVER.
* `SEPARATING`: after successful spin, require new range measurements. The new evader may move; the new pursuer must remain stationary. No tags. Range must be at least separation_factor * tag_radius for 0.25 s with fresh valid measurements. Default 1.25 * 0.325 = 0.40625 m. Separation timeout 30 s per entry; sensing timeout still applies. If Apple is the new evader, the human drives Apple away. If Apple is pursuer, human stays still. There is no cross-domain enforcement of Apple's motion.
* `HOLD`: after separation, begin normal six-second head start. Evader continues movement, pursuer remains stopped. If separation is confirmed below threshold or valid range disappears for >tag_data_timeout, return to SEPARATING and restart hold when threshold is met again. A missing scan can leave the previous valid range cached until tag_data_timeout; fresh adequate separation is required at hold expiry. The unchanged detector cannot identify ambiguous objects. `PLAYING` resumes only when hold completes.
* `reset`: cancel gameplay/special maneuver, enter RESETTING and return Kiwi to saved original odometry pose, even after stop. No hardware odometry reset is performed. Guarded turn-drive-turn up to 0.08 m/s, target position within 0.025 m and heading within 0.07 rad, low measured velocity required. No global detour; blocked route pauses, times out after 90 s, or operator may stop. Clear Apple from the route; no people in arena. Successful completion clears score, returns IDLE; publish start manually. No saved home before first start or after game node restart; reset then refuses. To deliberately change home, stop/relaunch all project nodes with correct calibration and capture first start again. The physical home error depends on odometry drift; camera correction is not implemented. Do not falsify odom coordinates to conceal drift.
* `stop`: cancels a spin/reset or any gameplay, enters GAME_OVER, zero command. A stopped game can be reset. Special action requests contain unique IDs and repeat as heartbeats; actuator stops if no request refresh for 0.5 s, ignores completed IDs, and acknowledges completion only once. A fault/time out stops gameplay in ERROR. Keep hardware watchdog and independent stop available.

## Deployment

Stop existing launch and all project/teleop nodes on Kiwi domain first. Preserve local calibration and avoid staging recordings. From the lab repo (patch copied locally):

```bash
cd ~/TurtleTag
git switch advanced-path-planner
git status
# If the three intentional configuration edits are not committed yet:
git add src/tag_game/tag_game/motion_model.py
git commit -m 'Save V6 physical calibration baseline'
# If already committed, skip the above commit.
git branch v6-physical-baseline
git switch -c advanced-path-planner-v7
git apply --check ~/Downloads/TurtleTag_V7_No_Sensing_Changes.patch
git apply ~/Downloads/TurtleTag_V7_No_Sensing_Changes.patch
git status
git add src/tag_game V7_README.md
git commit -m 'V7 smooth predictive gameplay, tag spin and guarded return home'
git push -u origin advanced-path-planner-v7
```

The patch is against the supplied V6 physical deployment with the three shown local default edits. If the branch has other changes or the patch check fails, do not force it. Review diffs; source bundle is provided for inspection, not for overwriting Git history. `V6_README.md` is historical; this file supersedes its gameplay instructions. No pull request required.

In local ROS2 container:

```bash
distrobox enter ros2
cd ~/TurtleTag
export ROS_DOMAIN_ID=23
colcon build --packages-select tag_game
source install/setup.bash
export ROS_DOMAIN_ID=23
```

Kiwi hardware bringup runs on domain 23; Apple hardware and human teleop stay on domain 22. Each terminal sets its own ROS_DOMAIN_ID after environment setup. Reset Kiwi hardware odom only BEFORE launching the stack, physically at marked (0.20,0.20) facing +x; verify `/odom` and `tf2_echo odom base_footprint` near zero. Do not restart bringup during a saved-home session. Ensure no competing `/cmd_vel` publishers. First check command output without motors by omitting cmd_vel_topic (default `/debug/cmd_vel`); actual spin/reset need physical motion to complete, so do not expect completion in debug mode. For supervised physical testing with clear arena and an independent stop:

```bash
OPENBLAS_NUM_THREADS=1 ros2 launch tag_game tag_test.launch.py \
  game:=true record:=true bag:=v7_physical_01 \
  arena_width:=1.5 arena_length:=2.0 \
  robot_start_x:=0.20 robot_start_y:=0.20 robot_start_yaw:=0.0 \
  tag_radius:=0.325 v_max:=0.10 \
  cmd_vel_topic:=/cmd_vel
```

Other new launch settings: hold_sec=6.0, separation_factor=1.25, separation_confirm_sec=0.25, separation_timeout=30.0, spin_timeout=18.0, reset_timeout=90.0, scan_timeout=0.35. All relevant wheel, arena, acceleration and tag settings are synchronized. The launch file records game/command, tyler/maneuver, tyler/maneuver_result, tyler/applied_cmd plus original topics. Use unique bag names. Increase to v_max=0.20 only after supervised low-speed verification; wheel cap remains 0.20.

In another sourced local domain-23 terminal:

```bash
export ROS_DOMAIN_ID=23
ros2 topic pub --once /game/command std_msgs/msg/String "{data: 'start'}"
ros2 topic pub --once /game/command std_msgs/msg/String "{data: 'stop'}"
ros2 topic pub --once /game/command std_msgs/msg/String "{data: 'reset'}"
ros2 topic echo /game/state --qos-durability transient_local
ros2 topic echo /tyler/maneuver_result
```

Do not run all commands consecutively: choose start, stop, reset as appropriate; monitor state in another terminal. Verify spin both roles, separation threshold, loss of separation during hold, return home, stop during spin/reset, boundary recovery, and then full gameplay. Apple's operator must follow roles manually; stop Apple independently.

## Prior V7 validation and revised-edition verification (no tests required on your laptop)

The numerical and stub tests below were performed on the original V7 before the sensing rollback; they have not been rerun as a full suite on this edition. The revised edition was checked for Python syntax, patch applicability and exact V6 detector equality. No physical tests have been performed on this edition.

* Replayed 2782 recorded odometry poses from `v6_physical_02_0.db3`: raw out-of-model readings 11; pose-derived readings 0, three initialization samples unavailable. Estimated max |v| 0.1769 m/s, |omega| 1.3112 rad/s. The four ±125 rad/s spikes became plausible angular speeds. This replay does not validate true ground-truth velocity.
* The earlier V7 clustering replay results do not apply to this unchanged-sensing edition. The actuator guard is unchanged from original V7; its earlier approximate replay blocked 0/833 old moving command samples at scan reception times. That is not a guarantee for new trajectories.
* 10000 random command saturation/ramp checks; no modeled wheel violations. 24 single-plan wall/corner role/speed cases passed (0.10 and 0.20 caps). Five repeated-replan scenarios passed with no empty plans and minimum modeled wall clearance >=0.16 m. Compared ideal V6 vs V7 at identical cap 0.20 and tag 0.325 (stationary opponent): wall evasion travel in 5 s 0.491 -> 0.593 m; corner evasion 0.193 -> 0.454 m; wall pursuit threshold 4.8 -> 3.6 s; diagonal pursuit 2.7 -> 2.5 s; rear pursuit 4.5 -> 3.3 s. No real hardware timing/competitive claims. V7 simulated planning max 62.3 ms in one five-scenario run on this environment, not a lab deadline guarantee.
* Three ideal spins from different headings completed at 358.47° in 7.0 s. Three ideal reset maneuvers achieved <=2.5 cm position and <=0.07 rad heading tolerance. Actual game callbacks tested with message/time stubs (both roles, duplicate/wrong token, one-shot buzzer, separation/hold restart, stop, reset and timeout). Actual actuation tick tested with stubs (spin, reset, stale heartbeat, obstacle, rate-limited gameplay) and launch argument synchronization. Python compilation checked. No real ROS2 transport, sound service, motor hardware, or global localization was available. Treat all new physical behaviors as unvalidated until supervised lab tests.
