"""Sensor-only ego position filter for the Bench2Drive agent (numpy only, no CARLA import).

Leaderboard GNSS has noise std 0.000005 deg on lat/lon (~0.56 m, agent_wrapper.py:207-213); the speedometer and
the compass have no noise setting. A constant-velocity Kalman filter on position:
    predict : p += speed * dt * heading(compass)        (speedometer + compass, no slip assumed)
    update  : p += K (gnss - p)                         (GNSS as the measurement)
Works in the agent's `pos` frame (gps_to_location output = CARLA world x, y, left-handed). There the heading of
compass c (0 = north, clockwise) is (sin c, -cos c): the right-handed frame used for ego2world is (x, -y) with yaw
-c + pi/2 (vad_b2d_agent.py:336-339), whose unit vector (sin c, cos c) flips its y back.
Only allowed sensors are used (GNSS, IMU compass, speedometer), see PORTING_PLAN.md 17.
"""
import math

import numpy as np

GNSS_STD_M = 0.56   # measurement noise per axis (m)
PROC_STD_M = 0.05   # model noise per step (m): acceleration within a tick, slip, compass/speed timing


class GnssKalman:
    def __init__(self, gnss_std=GNSS_STD_M, proc_std=PROC_STD_M):
        self.R = np.eye(2) * gnss_std ** 2
        self.Q = np.eye(2) * proc_std ** 2
        self.p = None
        self.P = None

    @staticmethod
    def heading(compass):
        return np.array([math.sin(compass), -math.cos(compass)])

    def step(self, gnss_xy, speed, compass, dt=0.05):
        z = np.asarray(gnss_xy, dtype=np.float64)
        if self.p is None or not np.all(np.isfinite(self.p)):
            self.p, self.P = z.copy(), self.R.copy()
            return self.p.copy()
        if math.isfinite(compass) and math.isfinite(speed):
            self.p = self.p + speed * dt * self.heading(compass)
        self.P = self.P + self.Q
        K = self.P @ np.linalg.inv(self.P + self.R)
        self.p = self.p + K @ (z - self.p)
        self.P = (np.eye(2) - K) @ self.P
        return self.p.copy()
