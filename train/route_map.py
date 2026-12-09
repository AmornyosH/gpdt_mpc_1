"""Map goal rendering (ported from gpdt/train_tools/mapgoal.py RouteMap).

Network graph JSON (gpdt `*_runs.json` format): `runs` {name: {parent, centreline [[s, x, y, ...]]}},
`junctions` [{parent, child, s_parent}], `nodes` {id: {xy, chamber}}, `pipe_diameter`, `chamber_diameter`.
All graph coordinates are in the world frame (sim: ground truth = `odom` if the robot spawns at the origin).

Rendered map: (3, S, S) float32 in [0, 1], frame `base_link` at time t, heading up, robot at
(col robot_col, row robot_row), res_m metres per pixel.
  ch0 pipe + manholes, ch1 route, ch2 Gaussian goal blob (or where the route leaves the crop).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree


@dataclass
class MapLayout:
    size: int            # S (pixels)
    res_m: float         # metres per pixel
    robot_col: int
    robot_row: int
    route_width_px: int
    goal_sigma_px: float


# Internal lookup-grid settings (accuracy / speed of the distance-to-centreline grid, not tunables).
_GRID_MARGIN_M = 12.0
_GRID_RES_M = 0.05
_GRID_MAX_DIST_M = 4.0
_DENSE_N = 6


def dense(path: np.ndarray, n: int = _DENSE_N) -> np.ndarray:
    """(P, 2) -> densified polyline: n points per segment so fine crops have no gaps."""
    t = np.linspace(0, 1, n, endpoint=False)[None, :, None]
    return np.vstack([(path[:-1, None] + t * (path[1:, None] - path[:-1, None])).reshape(-1, 2), path[-1:]])


def path_length(path: np.ndarray) -> float:
    return float(np.hypot(*np.diff(path, axis=0).T).sum()) if len(path) > 1 else 0.0


class RouteMap:
    def __init__(self, graph_path: str | dict, layout: MapLayout):
        """graph_path: graph JSON file, or the graph itself as a dict (gpdt_runtime.manual_graph)."""
        self.L = layout
        g = graph_path if isinstance(graph_path, dict) else json.load(open(os.path.expanduser(graph_path)))
        self.radius = g["pipe_diameter"] / 2
        self.graph = g
        order, seen = [], set()
        while len(order) < len(g["runs"]):                       # parent runs first
            for name, r in g["runs"].items():
                if name not in seen and (r["parent"] is None or r["parent"] in seen):
                    order.append(name)
                    seen.add(name)
        xy, parent, self.offs, n = [], [], {}, 0
        for name in order:
            c = np.array(g["runs"][name]["centreline"])
            par = np.concatenate([[-1], np.arange(n, n + len(c) - 1)])
            if g["runs"][name]["parent"] is not None:
                j = next(j for j in g["junctions"] if j["child"] == name)
                pc = np.array(g["runs"][j["parent"]]["centreline"])
                par[0] = self.offs[j["parent"]] + int(np.argmin(np.abs(pc[:, 0] - j["s_parent"])))
            self.offs[name] = n
            xy.append(c[:, 1:3])
            parent.append(par)
            n += len(c)
        self.xy, self.parent = np.vstack(xy), np.concatenate(parent)
        self.depth = np.zeros(len(self.xy), dtype=np.int64)
        for i in range(len(self.xy)):                             # parents always come first
            if self.parent[i] >= 0:
                self.depth[i] = self.depth[self.parent[i]] + 1
        self.tree = cKDTree(self.xy)
        # distance-to-centreline grid (world frame): a lookup is much faster than a tree query per pixel
        self.g0 = self.xy.min(0) - _GRID_MARGIN_M
        self.gres = _GRID_RES_M
        nx, ny = np.ceil((self.xy.max(0) + _GRID_MARGIN_M - self.g0) / self.gres).astype(int)
        gx, gy = np.meshgrid(self.g0[0] + np.arange(nx, dtype=np.float32) * self.gres,
                             self.g0[1] + np.arange(ny, dtype=np.float32) * self.gres)
        d = cKDTree(dense(self.xy[self.parent >= 0], 1)).query(
            np.column_stack([gx.ravel(), gy.ravel()]), workers=1, distance_upper_bound=_GRID_MAX_DIST_M)[0]
        self.dist_grid = d.reshape(ny, nx).astype(np.float32)
        for node in g.get("nodes", {}).values():                  # manholes are wider than the pipes
            if node.get("chamber"):
                rc = g["chamber_diameter"] / 2
                dc = np.hypot(gx - node["xy"][0], gy - node["xy"][1]) - rc + self.radius
                self.dist_grid = np.minimum(self.dist_grid, dc.astype(np.float32))

    def route(self, pos: np.ndarray, goal: np.ndarray) -> np.ndarray:
        """World-frame centreline path (P, 2) from the node nearest pos to the node nearest goal (tree network)."""
        a, b = int(self.tree.query(pos)[1]), int(self.tree.query(goal)[1])
        par, dep = self.parent, self.depth
        up, down = [a], [b]
        while a != b:
            if dep[a] >= dep[b]:
                a = par[a]
                up.append(a)
            else:
                b = par[b]
                down.append(b)
        return self.xy[np.array(up + down[-2::-1], dtype=np.int64)]

    def render(self, pos, yaw: float, path: np.ndarray | None) -> np.ndarray:
        """Robot pose (world frame) + world-frame route -> (3, S, S) float32 map in `base_link` at t."""
        L = self.L
        S, CX, CY, RES = L.size, L.robot_col, L.robot_row, L.res_m
        pos = np.asarray(pos, dtype=np.float64)
        c, s = np.cos(yaw), np.sin(yaw)
        v, u = np.mgrid[0:S, 0:S]
        f, l = (CY - v) * RES, (CX - u) * RES
        wx, wy = pos[0] + c * f - s * l, pos[1] + s * f + c * l
        ix = np.clip(((wx - self.g0[0]) / self.gres).round().astype(int), 0, self.dist_grid.shape[1] - 1)
        iy = np.clip(((wy - self.g0[1]) / self.gres).round().astype(int), 0, self.dist_grid.shape[0] - 1)
        pipe = self.dist_grid[iy, ix] <= self.radius
        route = np.zeros((S, S), dtype=bool)
        goal = np.zeros((S, S), dtype=np.float32)
        if path is None:
            return np.stack([pipe.astype(np.float32), route.astype(np.float32), goal])
        P = np.vstack([pos[None], path])
        d = P - pos
        pf, pl = c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]
        pu, pv = CX - pl / RES, CY - pf / RES
        inside = (pu >= 0) & (pu <= S - 1) & (pv >= 0) & (pv <= S - 1)
        leave = int(np.argmax(~inside)) if (~inside).any() else len(P)
        if leave > 1:
            im = Image.new("L", (S, S), 0)
            ImageDraw.Draw(im).line(list(zip(pu[:leave].tolist(), pv[:leave].tolist())), fill=1, width=L.route_width_px)
            route = (np.asarray(im, dtype=np.uint8) > 0) & pipe
        gu, gv = pu[max(0, leave - 1)], pv[max(0, leave - 1)]
        goal = np.exp(-((u - gu) ** 2 + (v - gv) ** 2) / (2 * L.goal_sigma_px ** 2)).astype(np.float32)
        return np.stack([pipe.astype(np.float32), route.astype(np.float32), goal])
