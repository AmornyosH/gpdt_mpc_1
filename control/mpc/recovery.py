"""Stall detection and back-off recovery (MPC_CONTROLLER.md §5.1). Pure Python, no ROS.

While the rover moves, a pose + motion snapshot is stored every `frame_dt` (the camera frame rate), so the history
holds poses before any stall. A snapshot closer than `min_step_m` to the previous one is skipped: turning in place
would otherwise fill the history with copies of the stall pose and the back-off would end at once. When the measured speed and yaw rate stay below the stuck thresholds for
`stuck_iterations` consecutive control cycles, the rover reverses along the stored positions to the pose
`back_frames[k]` frames before the stall (s_{t-5}, s_{t-10}, ...). A repeated stall at the same place uses the next
entry of back_frames (backs off further). After `max_attempts` recoveries at one place the recovery gives up.

Frames: every pose is [x, y, yaw] in `odom` (`world` in the sim: ground truth == odom). Velocities: v forward [m/s],
omega yaw rate [rad/s], `base_link`. Commands returned are (v, omega) for `base_link`, v < 0 while reversing.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .config import RecoveryConfig

_T_EPS = 1e-6               # s, float tolerance on the snapshot spacing (numerical, not a tunable)


@dataclass
class Snapshot:
    t: float
    pose: np.ndarray        # (3,) [x, y, yaw] `odom`
    v: float                # measured forward speed then [m/s]
    omega: float            # measured yaw rate then [rad/s]


@dataclass
class RecoveryEvent:
    t_start: float
    pose_start: np.ndarray  # (3,) `odom`, where the stall was detected
    target: np.ndarray      # (3,) `odom`, the stored pose reversed to
    back_frames: int        # frames before the stall the target was stored (fewer if the history was shorter)
    t_end: float | None = None
    result: str | None = None   # "reached" | "timeout"


@dataclass
class _Active:
    event: RecoveryEvent
    path: np.ndarray        # (P, 2) `odom` positions from the stall pose back to the target, in driving order
    speed: np.ndarray       # (P,) reverse speed magnitude at each path point [m/s]
    deadline: float
    i: int = 0              # path index already passed


class StallRecovery:
    """Per-trial stall detector + recovery driver. Call observe() every control cycle with the measured state."""

    def __init__(self, cfg: RecoveryConfig):
        self.cfg = cfg
        self.history: deque[Snapshot] = deque(maxlen=cfg.history_frames)
        self.stuck_count = 0
        self.active: _Active | None = None
        self.events: list[RecoveryEvent] = []
        self.place: np.ndarray | None = None    # (2,) `odom` position of the current stall place
        self.place_attempts = 0
        self.gave_up = False
        self._last_push = -np.inf

    # ------------------------------------------------------------------ observation
    def observe(self, t: float, pose: np.ndarray, v_meas: float, omega_meas: float) -> None:
        """pose (3,) [x, y, yaw] `odom`; v_meas, omega_meas `base_link`. Updates the stall counter and history."""
        c = self.cfg
        if self.active is not None:
            return
        if abs(v_meas) < c.stuck_v and abs(omega_meas) < c.stuck_omega:
            self.stuck_count += 1
            return                                  # history frozen while stalled: it keeps the poses before it
        self.stuck_count = 0
        if t >= self._last_push + c.frame_dt - _T_EPS:
            if self.history and np.hypot(*(np.asarray(pose[:2]) - self.history[-1].pose[:2])) < c.min_step_m:
                return                              # turning in place / creeping: keep the older, distinct pose
            self.history.append(Snapshot(t, np.asarray(pose, dtype=np.float64).copy(), float(v_meas), float(omega_meas)))
            # fixed grid: the mean spacing is frame_dt even when the call rate does not divide it (10 Hz vs 4 Hz)
            due = self._last_push + c.frame_dt
            self._last_push = due if t - due < c.frame_dt else t

    def should_recover(self) -> bool:
        c = self.cfg
        return (c.enabled and self.active is None and not self.gave_up and self.stuck_count >= c.stuck_iterations
                and len(self.history) > 0)

    # ------------------------------------------------------------------ recovery
    def start(self, t: float, pose: np.ndarray) -> RecoveryEvent | None:
        """Begin a recovery from the current pose (3,) `odom`. Returns the event, or None if the recovery gave up."""
        c = self.cfg
        pose = np.asarray(pose, dtype=np.float64)
        if self.place is None or np.hypot(*(pose[:2] - self.place)) > c.same_place_m:
            self.place, self.place_attempts = pose[:2].copy(), 0
        if self.place_attempts >= c.max_attempts:
            self.gave_up = True
            return None
        k = c.back_frames[min(self.place_attempts, len(c.back_frames) - 1)]
        self.place_attempts += 1
        snaps = list(self.history)[-k:]                       # oldest first; snaps[0] is the target
        k_used = len(snaps)
        path = np.vstack([pose[None, :2]] + [s.pose[None, :2] for s in reversed(snaps)])
        speed = np.clip(np.abs([snaps[-1].v] + [s.v for s in reversed(snaps)]), c.speed_min, c.speed_max)
        length = float(np.sum(np.hypot(*np.diff(path, axis=0).T)))
        ev = RecoveryEvent(t, pose.copy(), snaps[0].pose.copy(), k_used)
        self.active = _Active(ev, path, speed, t + length / c.speed_min * c.timeout_factor + c.timeout_extra_s)
        self.events.append(ev)
        # the stored poses after the target are not reused as targets: the next attempt backs off further
        for _ in range(k_used - 1):
            self.history.pop()
        self.stuck_count = 0
        return ev

    def command(self, t: float, pose: np.ndarray) -> tuple[float, float, bool]:
        """Reverse pure pursuit along the stored path. pose (3,) `odom` -> (v, omega, done) in `base_link`.

        The lookahead point (lookahead_m further along the path) is expressed in `base_link`; driving backwards on
        the circle through it that is tangent to the robot's heading gives omega = v * kappa, kappa = 2 y / L^2.
        """
        a, c = self.active, self.cfg
        assert a is not None, "command() without an active recovery"
        pose = np.asarray(pose, dtype=np.float64)
        p, P = pose[:2], a.path
        target = P[-1]
        if np.hypot(*(p - target)) < c.reach_tol_m or self._passed(pose, target):
            return self._finish(t, "reached")
        if t > a.deadline:
            return self._finish(t, "timeout")
        j = a.i + int(np.argmin(np.hypot(*(P[a.i:] - p).T)))   # nearest path point, never going back along it
        a.i = j
        seg = np.cumsum(np.r_[0.0, np.hypot(*np.diff(P[j:], axis=0).T)])
        look = P[j + min(int(np.searchsorted(seg, c.lookahead_m)), len(seg) - 1)]
        dx, dy = look - p
        cy, sy = np.cos(pose[2]), np.sin(pose[2])
        xb, yb = cy * dx + sy * dy, -sy * dx + cy * dy           # lookahead in `base_link`
        L2 = max(xb * xb + yb * yb, 1e-6)
        v = -float(a.speed[j])
        w = float(np.clip(v * 2.0 * yb / L2, -c.omega_max, c.omega_max))  # signed arc length: omega = v kappa
        return v, w, False

    def _passed(self, pose: np.ndarray, target: np.ndarray) -> bool:
        """True once the target is in front of the rover (reversing went past it), `base_link` x > 0."""
        d = target - pose[:2]
        return float(np.cos(pose[2]) * d[0] + np.sin(pose[2]) * d[1]) > self.cfg.reach_tol_m

    def _finish(self, t: float, result: str) -> tuple[float, float, bool]:
        a = self.active
        a.event.t_end, a.event.result = t, result
        self.active = None
        self.stuck_count = 0
        self._last_push = -np.inf
        return 0.0, 0.0, True

    def summary(self) -> dict:
        """JSON-friendly per-trial summary."""
        return dict(n=len(self.events), gave_up=self.gave_up,
                    results=[e.result for e in self.events],
                    back_frames=[e.back_frames for e in self.events],
                    secs=round(sum((e.t_end or e.t_start) - e.t_start for e in self.events), 1),
                    events=[dict(t=round(e.t_start, 2), xy=[round(float(v), 3) for v in e.pose_start[:2]],
                                 target=[round(float(v), 3) for v in e.target], k=e.back_frames, result=e.result,
                                 secs=round((e.t_end or e.t_start) - e.t_start, 1)) for e in self.events])
