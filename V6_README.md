# TurtleTag V6.0 — boundary-aware wheel-constrained predictive planning

Development assistance: ChatGPT. Review, understand, and attribute according to course requirements. This is an experimental controller, not certified safety software. No live ROS2 or hardware tests were performed here.

## Base and integration

Based on the supplied `TurtleTag-main.zip` snapshot, commit `6d2550d5c76207c971ac7722eeb78292ce657b8e`. The main and Sam snapshot `748ecaacf3de6e3c97992065ec70e4b295ecdd2a` have byte-identical planner, actuator, game, and LiDAR nodes. Sam adds `sense_camera.py` and its executable registration; main contains `reset_tag.sh`. No camera or teleop code is added or changed. The patch can be applied to either supplied snapshot (recommended base: main). It preserves the latest game buzzer, six-second hold, score, tag events, and role swap; it changes only range validity/freshness and the shared default tag radius. The original branch's Bézier path generation is replaced, not smoothed again.

Files changed:
- `src/tag_game/tag_game/path_planning_node.py`: V6 numerical planner and ROS2 wrapper.
- `src/tag_game/tag_game/motion_model.py`: pure NumPy shared motion/control/geometry helpers.
- `src/tag_game/tag_game/actuation_node.py`: shared controller, live footprint/arc guard, odometry-twist watchdog.
- `src/tag_game/tag_game/sense_opponent.py`: parameterized arena geometry/start pose, same LiDAR median logic.
- `src/tag_game/tag_game/game_node.py`: preserve latest game/buzzer, shared tag radius, valid/fresh range checks.
- `src/tag_game/launch/tag_test.launch.py`: one shared configuration and safe debug topic by default.
- `src/tag_game/package.xml`: declare NumPy runtime dependency.
- Deployment-only edition: V6 offline regression scripts, benchmark scripts and recorded validation outputs are omitted. Existing repository lint tests are retained. Runtime predictive rollouts and NumPy are required and unchanged.

The interfaces remain `odom`, TF `odom -> base_footprint`, `opponent_position` (arena-frame PointStamped), `range_to_opponent`, `/game/state`, `/tyler/role`, `/tyler/plan` (odom-frame Path), and `cmd_vel`. Planner publishes only Path; actuation publishes only Twist. Path positions refer to the controlled point 8 cm ahead of the axle. Use the matching V6 planner and actuator together.

## Why change the newest Bézier planner?

The latest main planner builds a Bézier from a straight pursue/flee goal, then truncates it when controlled-point waypoints exceed a 0.12 m wall margin. Its fallback clips a straight goal to the boundary. This cannot search a different escape direction when the flee vector points straight out. Its actuator boundary guard is disabled. Sensing and actuator use a hard-coded start (0,0), while the launch passes (1,1) only to the planner. This makes wall geometry inconsistent. A robot with nonzero footprint cannot start exactly at a corner of a rectangular grid.

V6 instead chooses physically feasible candidate motion and validates it before publication. No waypoint-by-waypoint projection of a valid curve is used. A persistent route target near a wall is a scoring target only, never an unchecked command. See Lab 8 (point-offset controller / trajectory generation) and the course's trajectory-optimization material for foundations. V6 is a finite-sample receding-horizon heuristic, not a globally optimal differential-game solver.

## Algorithm

1. Check game gate, recent odometry, TF, opponent position and frame/stamps. During HOLD only the evader is allowed to move; the opponent is modeled stationary. On missing/stale input publish an empty path. Reset route commitment on state/role changes and invalid/stale input.
2. Estimate opponent velocity from successive timestamped positions, reject out-of-order measurements, smooth with EMA (alpha=0.30), clamp speed to 0.22 m/s, and reset on implausible jumps. Use the raw measured surface point for voluntary approach clearance, while the extrapolated estimate drives prediction.
3. Generate 15 feasible primitives at default speed settings: five stop/pivot commands and five steering fractions at each of two forward speeds. Combine two primitives at two switch times (450 base candidates). Add 16 compass-heading guided candidates and three opponent-relative headings (toward, away, predicted intercept); when appropriate add one committed route heading, for up to 470. Duplicates in base primitives are removed if very restrictive limits collapse them. Guided candidates pivot then drive; no reverse. Ramp nominal v/w from measured odometry and reserve the final 0.5 s for braking. Integrate unicycle arcs.
4. Compute the offset reference, check nominal center swept arcs (including braking continuation), simulate the shared tracking law at 20 Hz, then check actual modeled center swept arcs again. Reject trajectories outside the footprint wall floor, offset references outside the grid, or excessive tracking error. No relaxation of the physical footprint envelope.
5. Predict six opponent hypotheses: constant estimated velocity, stop, +45/-45 degree changes, candidate-dependent reactive adversary, and reverse velocity. The last reflects the human teleop's ability to back up. The reactive model is a speed-bounded omnidirectional approximation, not a measured human strategy; it may overestimate turning capabilities.
6. Check distance to the latest observed opponent surface (voluntary approach cannot go below min(current distance, clearance)). Prefer nominal future clearance in pursuit; for evasion an unavoidable predicted approach is a soft risk, not a reason to reject all separating moves. This is not collision avoidance against an adversarial opponent: the other robot can still move toward Tyler. With very close/invalid sensing, stopping is legitimate.
7. Score role-specific capture time, separation, worst-case exposure, wall/corner orientation risk, smoothness and committed route progress. Near a wall, consider interior/tangent destinations using opponent separation, route distance and heading change. Keep the selected evasion destination unless reached, significantly less useful, pose jumps or role changes. Prune delayed-start candidates when immediate useful motion exists; favor driving when aligned to a safe route. This prevents receding-horizon resetting of a first-stage wait. The most promising 96 candidates receive the more expensive terminal arrival-time-grid scoring (an approximate beam). Publish 31 timed points over 3 s. Replan nominally every 0.1 s; 20 Hz actuation interpolates positions and feedforward velocity.

## Wheel model and boundary model

Wheel tangential velocities are `v_R=v+0.08*w` and `v_L=v-0.08*w`. Enforce `|v|+0.08*|w| <= wheel_max`. V6 defaults to 0.20 m/s per wheel, below the team's previous provisional 0.22. The extra configurable `inner_wheel_min=0.02` m/s policy reduces steering of a forward arc to keep the slower wheel from being almost stationary; tight counter-rotating requests become pivots. Small straight speeds and pure pivots can still occur. This is a conservative hypothesis for the previously observed freeze, NOT a measured motor deadband. Set to 0 only in a controlled experiment to isolate the policy. Nominal trajectory ramp rates are 0.5 m/s² and 4 rad/s²; they are not measured motor acceleration limits. The actual shared tracking law saturates velocities; it does not impose a certified actuator slew bound. With a v_max of 0.18, input (0.17,1.9) gives about (0.10559,1.06988) after the shared motor policy, instead of demanding 0.322 m/s at one wheel.

Boundary uses circular axle footprint radius `r=0.15`, normal wall floor `m=0.18`, preferred region `r+buffer=0.23` m. Given the four current center-to-wall distances d, each allowed floor is `max(r, min(m,d))`. Thus a robot inside the normal buffer can slide or move away, but cannot intentionally move closer to that wall. A center already outside r must stop and be physically inspected/recalibrated. The offset point needs to be in the grid, not at the axle margin. This allows pivots to sweep the reference around the axle.

For each constant-twist interval, check all analytic extrema of the arc (not only endpoints). Extend the arc duration by modeled delay and constant-curvature braking: `T = dt + braking_latency + abs(v)/(2*nominal_accel)`. Actual actuator checks the current measured twist's braking continuation against the absolute footprint, and checks/limits the requested arc against the per-wall floor; if necessary it scales along curvature or permits a pure pivot. Model assumes accurate pose, disk footprint, and braking/latency approximations. A physical robot can violate these assumptions; use a physical stop, supervision, and verify boundaries independently. No mathematical guarantee of physical grid compliance under unknown drift, slip, firmware behavior or human collision.

## Default parameters and important decisions

| Setting | Default |
|---|---:|
| Arena | 1.5 x 2.0 m |
| Start pose | center = (0.75,1.0), yaw=0 when odometry reads zero |
| Tag radius | 0.35 m (0.30 and 0.325 supported) |
| Opponent clearance | 0.28 m from estimated LiDAR surface (not robot-center distance) |
| v_max / nominal_v_max | 0.10 / 0.09 m/s |
| w_max / nominal_w_max | 2.0 / 1.6 rad/s |
| Wheel separation / max wheel | 0.16 m / 0.20 m/s |
| Minimum inner forward-arc wheel | 0.02 m/s |
| Point offset | 0.08 m |
| Footprint / normal wall / preferred | 0.15 / 0.18 / 0.23 m |
| Planning / control | 10 / 20 Hz |
| Horizon / waypoints | 3 s / 31 |
| Braking latency | 0.15 s |
| TF / opponent timeout | 0.30 / 0.75 s |
| Game range error timeout | 3.0 s |
| Planning deadline | 0.12 s (occasional cycle may exceed nominal 0.1 s; over deadline sends empty path) |

The game now ignores ranges older than the shared sensing timeout and enters ERROR on sustained loss of range; previously a 10 s old position/range could remain active. The team may tune the watchdog after measuring message delivery; do not use stale opponent data simply to avoid a stop. LiDAR wall_margin remains 0.0 as in latest main; change only if verified wall clutter. `arena_width`, `arena_length`, `robot_start_x`, `robot_start_y`, `robot_start_yaw` are synchronized through launch. Leaving the start arguments as `center` uses the actual configured arena midpoint. If starting elsewhere, measure and set both coordinates and heading explicitly. Resetting software processes does not reset odometry. Position and heading at odom zero must match the launch start. Measure the physical disk envelope including protrusions. If odom drifts, pause/recalibrate. Camera integration intentionally postponed.

## Install on a new Git branch

Use the exact latest main base if possible. Put `TurtleTag_V6_Physical.patch` in a location available on the workstation.

```bash
cd ~/TurtleTag
git status
git switch main
git pull --ff-only
git switch -c advanced-path-planner
git apply --check ~/Downloads/TurtleTag_V6_Physical.patch
git apply ~/Downloads/TurtleTag_V6_Physical.patch
git status
git diff --stat
```

Do not force a failed patch; review newer upstream changes first. The deployment patch is based on the supplied main snapshot and retains the original runtime code. If you prefer Sam's branch, create the new branch from the matching Sam branch instead; patch preserves the camera module and its registration. Do not copy only planner: the shared model and synchronized launch/actuator are required. Use the patch to preserve the actual repository history. If the original V6 patch is already applied, use the cleanup patch instead.

```bash
cd ~/TurtleTag
git add V6_README.md src/tag_game
git commit -m "Add V6 boundary-aware predictive pursuit and evasion"
git push -u origin advanced-path-planner
```

## Lab test procedure

Keep usual robot bringup in separate SSH terminal; stop previous autonomous nodes, teleop and mock range on Tyler's ROS domain. Human teleop stays on its separate domain. Verify `ros2 topic info /cmd_vel -v` shows no competing publishers. Place Tyler at a measured starting location and heading when its odometry is zero; do not physically move it without updating calibration. Verify TF, odometry, and actual arena dimensions. Use a clear supervised area and an independent stop mechanism.

```bash
distrobox enter ros2
cd ~/TurtleTag
colcon build --packages-select tag_game
source install/setup.bash
OPENBLAS_NUM_THREADS=1 ros2 launch tag_game tag_test.launch.py \
    game:=true record:=true bag:=v6_debug_01 \
    arena_width:=1.5 arena_length:=2.0 \
    robot_start_x:=0.75 robot_start_y:=1.0 robot_start_yaw:=0.0 \
    tag_radius:=0.35 v_max:=0.10
```

Default `cmd_vel_topic` is `/debug/cmd_vel`, so this does not intentionally move Tyler. In another sourced terminal:

```bash
ros2 topic pub --once /game/command std_msgs/msg/String "{data: 'start'}"
ros2 topic echo /debug/cmd_vel
```

Separately monitor `/tyler/plan` (approximately 10 Hz and 31 poses when active), `/opponent_position`, `/odom`, and `/game/state`. A pursuer is intentionally held for the latest game's 6 seconds. A stale/empty-path or measured braking stop is different from unintentional freezing. Planner logs include feasible count, compute duration, nominal range and escape route. Note that with no physical motion in debug mode, replanning will keep starting at the same pose. To stop:

```bash
ros2 topic pub --once /game/command std_msgs/msg/String "{data: 'stop'}"
```

Ctrl+C launch. Only after verifying frame/calibration, limits and debug messages, relaunch for supervised physical tests with `cmd_vel_topic:=/cmd_vel`, a new bag name, and the same measured start/dimensions. Initially use `v_max:=0.10`; gradually raise if validated, e.g. 0.14 then 0.18 (m/s). Do not jump to 0.22 or deliberately request infeasible wheel combinations. For the human teleop, verify separate domain and stop availability. Keep record of `v`, `w`, derived peak/inner wheel demands, measured odom twist, time to tag, survival time, physical vs odom wall clearances and actual stops. At loss of localization, stop. If the guard reports footprint outside grid, do not disable it; verify calibration and pose. No autonomous navigation beyond known grid is intended.

## Validation and limitations

The deployment-only edition omits the optional offline test and benchmark files, not the planner's internal predictive simulation. The runtime source and launch configuration are unchanged from V6. NumPy remains a runtime dependency; check it in the lab ROS2 environment. No additional numerical or live hardware tests were performed for this packaging change. The previously reported V6 offline results do not establish physical safety or competitive performance. Keep wheel limits, stale-data checks, and boundary protection enabled. Verify calibration, TF, sensing and commands in a motor-disconnected debug run before enabling supervised physical motion. The planner remains forward-only and the human can reverse; a fast opponent can still trap or tag Tyler. Actual grid compliance depends on localization, physical footprint, braking, motor response and supervision.
