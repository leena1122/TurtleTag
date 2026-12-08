"""Shared TurtleTag V7.0 motion model (pure NumPy, no ROS imports).

Defaults are provisional model parameters, not certified hardware limits.
Development assistance: ChatGPT; based on team actuator and Lab 8.
"""
import numpy as np

V_MAX = 0.10
W_MAX = 2.0
WHEEL_SEPARATION = 0.16
WHEEL_MAX = 0.20
OFFSET = 0.08
K1 = K2 = 1.0
TURN_ANGLE = 1.0
K_TURN = 2.0
CONTROL_HZ = 20.0
TAG_RADIUS = 0.325
OPPONENT_CLEARANCE = 0.28
ARENA_WIDTH = 1.5
ARENA_LENGTH = 2.0
START_X = 0.2
START_Y = 0.2
START_YAW = 0.0
FOOTPRINT_RADIUS = 0.15
BOUNDARY_BUFFER = 0.08
HARD_WALL_MARGIN = 0.18
TF_TIMEOUT = 0.30
NOMINAL_ACCEL = 0.65
NOMINAL_ANGULAR_ACCEL = 4.5
BRAKING_LATENCY = 0.15
INNER_WHEEL_MIN = 0.02
OPPONENT_SPEED_MAX = 0.22


def wheel_demand(v, omega, half_sep):
    """Maximum absolute wheel tangential speed; works on scalars/arrays."""
    return np.abs(v) + half_sep * np.abs(omega)


def limit_twist(v, omega, v_max, w_max, half_sep, wheel_max):
    """Common-factor saturation; preserve curvature and enforce all limits."""
    scale = np.maximum(1., np.maximum(np.abs(v) / v_max,
                                     np.abs(omega) / w_max))
    scale = np.maximum(scale, wheel_demand(v, omega, half_sep) / wheel_max)
    return v / scale, omega / scale


def tracking_command(pose, desired, ff, gain, offset, v_max, w_max,
                     half_sep, wheel_max, turn_angle, k_turn, inner_wheel_min=INNER_WHEEL_MIN):
    """Exactly the same controller for real actuation and batched rollouts.

    pose[..., :] = axle x,y,yaw; desired/ff = offset-point position/velocity.
    gain is the Cartesian 2x2 gain in the coordinate frame being used.
    Smooth pivot/drive blend; identical mathematical controller in both nodes.
    """
    pose = np.asarray(pose, dtype=float)
    desired = np.asarray(desired, dtype=float)
    ff = np.asarray(ff, dtype=float)
    cs, sn = np.cos(pose[..., 2]), np.sin(pose[..., 2])
    unit = np.stack((cs, sn), axis=-1)
    actual = pose[..., :2] + offset * unit
    u = ff + (desired - actual) @ np.asarray(gain).T
    v = np.maximum(0., cs * u[..., 0] + sn * u[..., 1])
    w = (-sn * u[..., 0] + cs * u[..., 1]) / offset
    delta = desired - pose[..., :2]
    angle = np.arctan2(delta[..., 1], delta[..., 0]) - pose[..., 2]
    bearing = np.arctan2(np.sin(angle), np.cos(angle))
    # Smooth blend instead of a discontinuous pivot/drive threshold.
    # Pure rotations from the reference feedforward remain possible.
    blend = np.clip((np.abs(bearing) - 0.7*turn_angle)/(0.6*turn_angle),0.,1.)
    blend = blend*blend*(3.-2.*blend)
    blend = np.where(np.linalg.norm(delta,axis=-1)>0.05,blend,0.)
    v = (1.-blend)*v
    w = (1.-blend)*w + blend*np.clip(k_turn*bearing,-w_max,w_max)
    return motor_safe_twist(v, w, v_max, w_max, half_sep, wheel_max, inner_wheel_min)


def ramp_twist(v, w, target_v, target_w, accel, angular_accel, dt):
    """Move along a convex segment of feasible commands, respecting both rates.

    If endpoints satisfy the convex wheel-speed set, intermediate commands do too.
    """
    dv, dw = target_v - v, target_w - w
    scale = np.maximum(1., np.maximum(np.abs(dv)/(accel*dt),
                                     np.abs(dw)/(angular_accel*dt)))
    return v + dv/scale, w + dw/scale


def advance_unicycle(poses, v, w, dt):
    """Exact constant-twist integration (including straight and pivot motion)."""
    poses = np.asarray(poses, dtype=float)
    mid_angle = poses[..., 2] + 0.5*w*dt
    travel = v*dt*np.sinc(w*dt/(2*np.pi))
    out = poses.copy()
    out[...,0] += travel*np.cos(mid_angle)
    out[...,1] += travel*np.sin(mid_angle)
    yaw = poses[...,2]+w*dt
    out[...,2] = np.arctan2(np.sin(yaw),np.cos(yaw))
    return out


def stopping_reserve(speed, dt, accel, latency):
    """Conservative modeled translational reserve, not measured stopping distance."""
    speed = np.abs(speed)
    return speed*dt/2 + speed*latency + speed**2/(2*accel)


def motor_safe_twist(v, w, v_max, w_max, half_sep, wheel_max,
                     inner_wheel_min=INNER_WHEEL_MIN):
    """Continuous wheel saturation, no unmeasured hard motor deadband.

    inner_wheel_min is retained as a nominal sampling/soft-cost parameter.
    Counter-rotating wheels during pivots and transitions are permitted.
    Actual motor limits remain provisional and must be verified physically.
    """
    return limit_twist(np.maximum(0.,v),w,v_max,w_max,half_sep,wheel_max)


def limited_tracking(pose, desired, ff, gain, offset, v_max, w_max,
                     half_sep, wheel_max, turn_angle, k_turn, inner_wheel_min,
                     previous_v, previous_w, accel, angular_accel, dt):
    v,w=tracking_command(pose,desired,ff,gain,offset,v_max,w_max,half_sep,
                         wheel_max,turn_angle,k_turn,inner_wheel_min)
    pv,pw=limit_twist(np.maximum(0.,previous_v),previous_w,v_max,w_max,half_sep,wheel_max)
    return ramp_twist(pv,pw,v,w,accel,angular_accel,dt)


def walls(xy, size):
    xy = np.asarray(xy)
    return np.concatenate((xy, np.asarray(size)-xy), axis=-1)


def arc_wall_min(pose, v, w, duration, size):
    """Exact minimum per-wall axle clearance on a constant-twist arc.

    Includes endpoints and all axis extrema. Vectorized over leading axes.
    Circular footprint assumed; no offset-reference confusion.
    """
    pose = np.asarray(pose,dtype=float)
    v,w,duration = np.broadcast_arrays(v,w,duration)
    start = np.broadcast_to(pose[..., :2], np.broadcast_shapes(pose[..., :2].shape, v.shape+(2,)))
    theta = pose[...,2]
    end = advance_unicycle(np.broadcast_to(pose, start.shape[:-1]+(3,)),v,w,duration)[...,:2]
    low, high = np.minimum(start,end), np.maximum(start,end)
    # x extrema where cos(theta)=0; y extrema where sin(theta)=0.
    speed = np.abs(w)
    ratio = np.divide(v,w,out=np.zeros_like(v,dtype=float),where=speed>1e-10)
    sin0,cos0 = np.sin(theta),np.cos(theta)
    for axis, angle in ((0,np.pi/2),(0,3*np.pi/2),(1,0.),(1,np.pi)):
        phase = np.mod(np.where(w>=0,angle-theta,theta-angle),2*np.pi)
        hit = (speed>1e-10)&(phase<=speed*duration+1e-12)
        point = (start[...,0]+ratio*(np.sin(angle)-sin0) if axis==0
                 else start[...,1]-ratio*(np.cos(angle)-cos0))
        low[...,axis] = np.minimum(low[...,axis],np.where(hit,point,low[...,axis]))
        high[...,axis] = np.maximum(high[...,axis],np.where(hit,point,high[...,axis]))
    return np.concatenate((low,np.asarray(size)-high),axis=-1)


def wall_floor(pose,size,hard_margin,footprint):
    """Recover from inside soft/hard buffer, but never worsen a violated wall.

    The footprint is an absolute minimum; no cumulative shrinking margin.
    If already outside the footprint envelope, stop/recalibrate externally.
    """
    return np.maximum(footprint,np.minimum(hard_margin,walls(np.asarray(pose)[...,:2],size)))


def wall_command_ok(pose,v,w,dt,accel,latency,size,floor):
    # Constant-curvature braking approximation: arc length during linear
    # deceleration is v^2/(2a); scale both v,w together to stop.
    duration = dt + latency + np.abs(v)/(2*accel)
    return np.all(arc_wall_min(pose,v,w,duration,size)>=floor-1e-9,axis=-1)


def safe_wall_command(pose,v,w,dt,accel,latency,size,hard_margin,footprint,
                      half_sep=WHEEL_SEPARATION/2,inner_wheel_min=INNER_WHEEL_MIN):
    """Final guard: scale along curvature; if no safe translation, allow
    a pure pivot when the footprint is inside. Never drives outside floor.
    """
    if not np.all(walls(np.asarray(pose)[:2],size)>=footprint-1e-9):
        return 0.,0.
    floor=wall_floor(pose,size,hard_margin,footprint)
    if wall_command_ok(pose,v,w,dt,accel,latency,size,floor):
        return float(v),float(w)
    # A smaller arc is a prefix of the original (with shorter braking reserve).
    lo,hi=0.,1.
    for _ in range(12):
        mid=(lo+hi)/2
        if wall_command_ok(pose,v*mid,w*mid,dt,accel,latency,size,floor): lo=mid
        else: hi=mid
    # If the remaining safe translation is negligible, allow a footprint-safe pivot.
    if lo<0.05 or abs(v*lo)<0.01:
        return 0.,float(w)
    return float(v*lo),float(w*lo)
