"""Route-centreline pipe frame (curvilinear), MPC_CONTROLLER.md §2, sim v0.

The spec's frame comes from a straight lidar fit (kappa = 0). At a tee that frame keeps the old pipe axis, so the
|d| safety bound would resist turning into the branch. For the v0 sim eval (user decision 2026-11-30) the frame is
the commanded route's centreline from the network graph instead: it turns into the branch at a tee, and the
curvature kappa(sigma) is known. A lidar fit can replace it later behind the same to_frame / from_frame interface.

Frames:
  `world`  - network graph frame (sim ground truth == odom).
  `route`  - curvilinear frame along the route centreline: sigma = arc length from the (extended) route start [m],
             d = signed lateral offset, left of the direction of travel positive [m],
             psi = robot yaw - centreline tangent yaw [rad], wrapped to [-pi, pi).
The MPC state s of the spec is sigma minus sigma at plan time (the reference starts at the robot).

Corners of the route polyline (tee junctions, mitred bends) are replaced by circular fillets of radius
corner_radius (smaller where the neighbouring segments are short), so the frame is C1 and kappa is finite.
"""
from __future__ import annotations

import numpy as np

from dataprep.labels import wrap_angle

_COLLINEAR_RAD = 1e-3       # heading change below which a polyline vertex is dropped (numerical, not a tunable)


def _simplify(poly: np.ndarray) -> np.ndarray:
    """(P, 2) `world` polyline -> same path without duplicate or collinear vertices."""
    keep = [poly[0]]
    for p in poly[1:]:
        if np.linalg.norm(p - keep[-1]) > 1e-9:
            keep.append(p)
    pts = [keep[0]]
    for i in range(1, len(keep) - 1):
        a, b = keep[i] - pts[-1], keep[i + 1] - keep[i]
        turn = np.arctan2(a[0] * b[1] - a[1] * b[0], a @ b)
        if abs(turn) > _COLLINEAR_RAD:
            pts.append(keep[i])
    pts.append(keep[-1])
    return np.asarray(pts)


class RouteFrame:
    """Curvilinear frame along a filleted route centreline. All inputs/outputs in `world` or `route` as stated."""

    def __init__(self, route_xy: np.ndarray, corner_radius: float, ds: float, extension_m: float):
        """route_xy (P, 2) `world` polyline in the direction of travel."""
        P = _simplify(np.asarray(route_xy, dtype=np.float64))
        assert len(P) >= 2, "route needs at least two distinct points"
        u0 = (P[1] - P[0]) / np.linalg.norm(P[1] - P[0])
        u1 = (P[-1] - P[-2]) / np.linalg.norm(P[-1] - P[-2])
        P = np.vstack([P[0] - extension_m * u0, P[1:-1], P[-1] + extension_m * u1]) if len(P) > 2 else \
            np.vstack([P[0] - extension_m * u0, P[-1] + extension_m * u1])
        self.extension_m = extension_m
        # primitives: ("line", p0, theta, length) | ("arc", p0, theta0, length, kappa)
        seg = np.diff(P, axis=0)
        seg_len = np.linalg.norm(seg, axis=1)
        heading = np.arctan2(seg[:, 1], seg[:, 0])
        cut = np.zeros(len(P))                                  # tangent length removed at each vertex
        turn = np.zeros(len(P))
        for i in range(1, len(P) - 1):
            turn[i] = wrap_angle(heading[i] - heading[i - 1])
        for i in range(1, len(P) - 1):
            t = np.tan(abs(turn[i]) / 2)
            cut[i] = min(corner_radius * t, 0.5 * seg_len[i - 1], 0.5 * seg_len[i])
        prims = []
        p = P[0].copy()
        for i in range(len(P) - 1):
            L = seg_len[i] - cut[i] - cut[i + 1]
            if L > 1e-12:
                prims.append(("line", p.copy(), heading[i], L, 0.0))
                p = p + L * np.array([np.cos(heading[i]), np.sin(heading[i])])
            j = i + 1
            if j < len(P) - 1 and cut[j] > 0 and abs(turn[j]) > _COLLINEAR_RAD:
                r = cut[j] / np.tan(abs(turn[j]) / 2)
                k = np.sign(turn[j]) / r
                prims.append(("arc", p.copy(), heading[i], r * abs(turn[j]), k))
                p = self._arc_point(p, heading[i], k, r * abs(turn[j]))
        # sample every ds
        sig, xy, th, ka = [], [], [], []
        s0 = 0.0
        for kind, p0, h0, L, k in prims:
            n = max(1, int(np.ceil(L / ds)))
            u = np.arange(n) * (L / n)
            if kind == "line":
                pts = p0 + u[:, None] * np.array([np.cos(h0), np.sin(h0)])
                hh = np.full(n, h0)
            else:
                pts = np.stack([self._arc_point(p0, h0, k, ui) for ui in u])
                hh = h0 + k * u
            sig.append(s0 + u), xy.append(pts), th.append(hh), ka.append(np.full(n, k))
            s0 += L
        last = prims[-1]
        end = last[1] + last[3] * np.array([np.cos(last[2]), np.sin(last[2])]) if last[0] == "line" else \
            self._arc_point(last[1], last[2], last[4], last[3])
        end_th = last[2] + (last[4] * last[3] if last[0] == "arc" else 0.0)
        self.sigma = np.concatenate(sig + [[s0]])               # (M,) m
        self.xy = np.vstack(xy + [end[None]])                   # (M, 2) `world`
        self.theta = np.unwrap(np.concatenate(th + [[end_th]])) # (M,) tangent yaw, `world`
        self.kappa_s = np.concatenate(ka + [[last[4]]])         # (M,) 1/m, left turn positive
        self.length = s0
        self.ds = ds

    @staticmethod
    def _arc_point(p0: np.ndarray, h0: float, k: float, u: float) -> np.ndarray:
        """Point at arc length u along an arc that starts at p0 with heading h0 and curvature k (`world`)."""
        if abs(k) < 1e-12:
            return p0 + u * np.array([np.cos(h0), np.sin(h0)])
        return p0 + np.array([np.sin(h0 + k * u) - np.sin(h0), -np.cos(h0 + k * u) + np.cos(h0)]) / k

    def sigma_at_route_start(self) -> float:
        """Arc length of the original (unextended) route start."""
        return self.extension_m

    # ------------------------------------------------------------------ transforms
    def to_frame(self, pose: np.ndarray, hint: float | None = None, window: float | None = None) -> np.ndarray:
        """pose (..., 3) [x, y, yaw] in `world` -> (..., 3) [sigma, d, psi] in `route`.

        hint/window: only centreline samples with |sigma - hint| <= window are searched (keeps a pose near a tee on
        the commanded branch). The result is the projection on the nearest sample's tangent (error O(ds^2 kappa)).
        """
        pose = np.asarray(pose, dtype=np.float64)
        flat = pose.reshape(-1, 3)
        idx = np.arange(len(self.sigma))
        if hint is not None and window is not None:
            idx = idx[np.abs(self.sigma - hint) <= window]
            if len(idx) == 0:
                idx = np.arange(len(self.sigma))
        out = np.empty_like(flat)
        for r, p in enumerate(flat):
            i = idx[np.argmin(np.sum((self.xy[idx] - p[:2]) ** 2, axis=1))]
            t = np.array([np.cos(self.theta[i]), np.sin(self.theta[i])])
            n = np.array([-t[1], t[0]])
            s = float(np.clip(self.sigma[i] + (p[:2] - self.xy[i]) @ t, 0.0, self.length))
            th = np.interp(s, self.sigma, self.theta)              # tangent and foot point at the projected sigma
            foot = np.array([np.interp(s, self.sigma, self.xy[:, 0]), np.interp(s, self.sigma, self.xy[:, 1])])
            rel = p[:2] - foot
            tt = np.array([np.cos(th), np.sin(th)])
            out[r] = (s + rel @ tt, rel @ np.array([-tt[1], tt[0]]), wrap_angle(p[2] - th))
        return out.reshape(pose.shape)

    def from_frame(self, tau: np.ndarray) -> np.ndarray:
        """(..., 3) [sigma, d, psi] in `route` -> (..., 3) [x, y, yaw] in `world` (inverse of to_frame)."""
        tau = np.asarray(tau, dtype=np.float64)
        s = np.clip(tau[..., 0], 0.0, self.length)
        x = np.interp(s, self.sigma, self.xy[:, 0])
        y = np.interp(s, self.sigma, self.xy[:, 1])
        th = np.interp(s, self.sigma, self.theta)
        extra = tau[..., 0] - s                                 # beyond the ends: continue along the end tangent
        x, y = x + extra * np.cos(th), y + extra * np.sin(th)
        x, y = x - tau[..., 1] * np.sin(th), y + tau[..., 1] * np.cos(th)
        return np.stack([x, y, wrap_angle(th + tau[..., 2])], axis=-1)

    def tangent(self, sigma: np.ndarray) -> np.ndarray:
        """Centreline tangent yaw [rad] in `world` at arc length sigma (unwrapped, linear interpolation)."""
        return np.interp(np.asarray(sigma, dtype=np.float64), self.sigma, self.theta)

    def kappa(self, sigma: np.ndarray) -> np.ndarray:
        """Centreline curvature [1/m] at arc length sigma (piecewise constant, nearest sample)."""
        i = np.clip(np.searchsorted(self.sigma, np.asarray(sigma), side="right") - 1, 0, len(self.sigma) - 1)
        return self.kappa_s[i]
