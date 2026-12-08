"""Pose-derived twist, robust to +/- pi wrapping and short sample intervals."""
from collections import deque
import math
import numpy as np


def wrap(a):
    return math.atan2(math.sin(a),math.cos(a))


class PoseVelocity:
    def __init__(self, window=0.16):
        self.window=window
        self.samples=deque()

    def update(self,t,x,y,yaw):
        if not all(map(math.isfinite,(t,x,y,yaw))):
            self.samples.clear(); return None
        if self.samples:
            t0,x0,y0,a0=self.samples[-1]
            dt=t-t0
            if dt<=0: return None
            # Reject a teleport/reset, do not interpret it as motion.
            if dt>0.45 or math.hypot(x-x0,y-y0)>0.025+0.45*dt or abs(wrap(yaw-a0))>0.12+4.5*dt:
                self.samples.clear()
            elif dt<0.008:
                return None
        self.samples.append((t,x,y,yaw))
        while len(self.samples)>2 and t-self.samples[1][0]>=self.window:
            self.samples.popleft()
        if len(self.samples)<2 or t-self.samples[0][0]<0.08: return None
        a=np.asarray(self.samples)
        dt=np.diff(a[:,0]); da=np.arctan2(np.sin(np.diff(a[:,3])),np.cos(np.diff(a[:,3])))
        mid=a[:-1,3]+da/2
        forward=np.diff(a[:,1])*np.cos(mid)+np.diff(a[:,2])*np.sin(mid)
        v=float(forward.sum()/dt.sum()); w=float(da.sum()/dt.sum())
        if abs(v)>0.45 or abs(w)>4.5: return None
        return v,w
