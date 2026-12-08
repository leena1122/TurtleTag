"""Guarded special maneuvers. No ROS dependencies; no hardware odom reset."""
import math
import numpy as np
from tag_game.pose_velocity import wrap
from tag_game.motion_model import advance_unicycle


def scan_arc_safe(points,v,w,footprint,dt,latency,accel):
    """Conservative sampled swept disk in current base coordinates.

    Points must be fresh and transformed to base. Includes conservative
    interpolation padding; does not detect objects missing from lidar plane.
    """
    points=np.asarray(points,dtype=float)
    if points.ndim!=2 or points.shape[1]!=2 or not len(points) or not np.all(np.isfinite(points)):
        return False
    reserve=footprint+0.025
    dur=dt+latency+abs(v)/(2*accel)
    ts=np.linspace(0,dur, max(2,int(math.ceil(dur/0.025))+1))
    poses=advance_unicycle(np.zeros((len(ts),3)),v,w,ts)
    d=np.linalg.norm(points[None,:,:]-poses[:,None,:2],axis=-1)
    padding=abs(v)*(ts[1]-ts[0])/2
    return bool(np.all(d>=reserve+padding))


class Maneuver:
    """Pure controller for a single identified tag spin or return-home action."""
    def __init__(self,kind,goal=None):
        self.kind=kind
        self.goal=None if goal is None else np.asarray(goal,dtype=float)
        if kind not in ('spin','reset') or (kind=='reset' and (self.goal.shape!=(3,) or not np.all(np.isfinite(self.goal)))):
            raise ValueError('invalid maneuver')
        self.last_yaw=None
        self.spin_origin=None
        self.angle=0.
        self.settled=0
        self.stage='drive'
        self.braked=False

    def step(self,pose,twist):
        """Returns (v,w,status). status is running, done or failed."""
        x,y,a=pose; mv,mw=twist
        quiet=abs(mv)<0.025 and abs(mw)<0.12
        if not self.braked:
            if not quiet: return 0.,0.,'running'
            self.braked=True
        if self.kind=='spin':
            if self.last_yaw is None:
                self.last_yaw=a; self.spin_origin=np.array([x,y])
            delta=wrap(a-self.last_yaw); self.last_yaw=a
            if abs(delta)>0.45 or np.linalg.norm(np.array([x,y])-self.spin_origin)>0.045:
                return 0.,0.,'failed'
            self.angle+=delta
            remain=2*math.pi-self.angle
            if remain < -0.08: return 0.,0.,'failed'
            if remain<=0.035:
                self.settled=self.settled+1 if quiet else 0
                return 0.,0.,'done' if self.settled>=3 else 'running'
            self.settled=0
            return 0.,min(1.05,max(0.24,1.6*remain)),'running'
        dx,dy=self.goal[:2]-np.array([x,y]); dist=math.hypot(dx,dy)
        if dist>0.025:
            self.settled=0; self.stage='drive'
            err=wrap(math.atan2(dy,dx)-a)
            # Rotate for large errors, then slow forward approach, no reverse.
            v=min(0.08,max(0.025,0.65*dist))*max(0.,math.cos(err))**3
            if abs(err)>0.65: v=0.
            return v,max(-0.85,min(0.85,2.*err)),'running'
        self.stage='heading'
        err=wrap(self.goal[2]-a)
        if abs(err)>0.07:
            self.settled=0
            return 0.,math.copysign(min(0.65,max(0.16,1.8*abs(err))),err),'running'
        self.settled=self.settled+1 if quiet else 0
        return 0.,0.,'done' if self.settled>=3 else 'running'
