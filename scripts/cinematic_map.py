"""Map-derived geometry for an educational film. All coordinates are ROI-local pixels."""

import math
from collections import defaultdict, deque

import cv2
import numpy as np


class MapLayers:
    """A conservative occupancy grid, obstacle clearance, and optional goal wavefront."""

    def __init__(self, walls, goal=None, *, grid_limit=90, inflation_px=None):
        mask = np.asarray(walls, dtype=bool)
        if mask.ndim != 2 or min(mask.shape) < 1:
            raise ValueError("障碍掩膜应为非空的二维数组。")
        if not isinstance(grid_limit, (int, np.integer)) or grid_limit < 1:
            raise ValueError("grid_limit 应为正整数。")
        self._walls = mask
        h, w = mask.shape
        self.extent = (w, h)
        step = self.cell_size = max(1, math.ceil(max(h, w) / grid_limit))
        rows, cols = math.ceil(h / step), math.ceil(w / step)
        padded = np.pad(mask, ((0, rows * step - h), (0, cols * step - w)))
        self.blocked = padded.reshape(rows, step, cols, step).any(axis=(1, 3))
        self.rows, self.cols = rows, cols

        # On a half-cell lattice a blocked tile fills its centre, faces and corners.
        # The Euclidean distance from each free centre is then to the wall surface.
        if np.any(self.blocked):
            centres = np.zeros((2 * rows + 1, 2 * cols + 1), np.uint8)
            centres[1::2, 1::2] = self.blocked
            solids = cv2.dilate(centres, np.ones((3, 3), np.uint8))
            distance = cv2.distanceTransform(
                1 - solids, cv2.DIST_L2, cv2.DIST_MASK_PRECISE
            )
            self.clearance = np.ascontiguousarray(distance[1::2, 1::2] * (step / 2))
        else:
            self.clearance = np.full((rows, cols), np.inf, dtype=np.float32)
        self.inflation_px = (
            max(1.5 * step, min(w, h) * 0.035)
            if inflation_px is None
            else float(inflation_px)
        )
        if not math.isfinite(self.inflation_px) or self.inflation_px < 0:
            raise ValueError("障碍扩张半径应为非负有限像素值。")
        self.inflated = (~self.blocked) & (self.clearance <= self.inflation_px)
        self.cost = np.full((rows, cols), -1, dtype=np.int32)
        self.goal_cell = None
        status = self._goal_field(goal)
        self.goal = tuple(map(float, goal)) if self.goal_cell is not None else None
        known = self.cost >= 0
        self.stats = {
            "grid_shape": [rows, cols],
            "cell_size_px": step,
            "blocked_cells": int(self.blocked.sum()),
            "inflated_cells": int(self.inflated.sum()),
            "inflation_px": self.inflation_px,
            "reachable_cells": int(known.sum()),
            "goal_steps_max": int(self.cost.max()) if known.any() else None,
            "goal_cell_xy": list(self.goal_cell)
            if self.goal_cell is not None
            else None,
            "cost_status": status,
            "cost_grid": "4-neighbor occupied-mask grid, unit step",
        }

    def _pixel(self, point):
        if point is None or len(point) != 2:
            return None
        x, y = map(float, point)
        w, h = self.extent
        if not (0 <= x <= w - 1 and 0 <= y <= h - 1):
            return None
        return int(math.floor(x + 0.5)), int(math.floor(y + 0.5))

    def _goal_field(self, goal):
        if goal is None:
            return "no-goal"
        pixel = self._pixel(goal)
        if pixel is None:
            return "goal-outside"
        if not np.any(self.blocked):
            return "no-obstacle-evidence"
        gx, gy = (coordinate // self.cell_size for coordinate in pixel)
        if self.blocked[gy, gx]:
            return "goal-blocked"
        self.goal_cell = (gx, gy)
        self.cost[gy, gx] = 0
        queue = deque([(gx, gy)])
        while queue:
            x, y = queue.popleft()
            nxt = self.cost[y, x] + 1
            for cx, cy in ((x + 1, y), (x, y + 1), (x - 1, y), (x, y - 1)):
                if (
                    0 <= cx < self.cols
                    and 0 <= cy < self.rows
                    and not self.blocked[cy, cx]
                    and self.cost[cy, cx] == -1
                ):
                    self.cost[cy, cx] = nxt
                    queue.append((cx, cy))
        return "ready"

    def contours(self, levels=7):
        """Return (integer steps, ROI polyline) at the boundary of cost <= steps.

        Lines exist only between two reachable neighbours. A wall or unknown region
        never acquires a false contour along its perimeter.
        """
        maximum = self.stats["goal_steps_max"]
        if not maximum:
            return []
        if isinstance(levels, (int, np.integer)):
            count = max(0, min(maximum, int(levels)))
            steps = [int(maximum * i / (count + 1)) for i in range(1, count + 1)]
        else:
            steps = sorted({int(k) for k in levels if 0 <= k < maximum})

        result = []
        c = self.cost
        for k in steps:
            links = defaultdict(set)

            def edge(a, b):
                links[a].add(b)
                links[b].add(a)

            for a, b, vertical in ((c[:, :-1], c[:, 1:], True), (c[:-1], c[1:], False)):
                crossed = (a >= 0) & (b >= 0) & ((a <= k) != (b <= k))
                for y, x in zip(*np.nonzero(crossed)):
                    x, y = int(x), int(y)
                    if vertical:
                        edge((x + 1, y), (x + 1, y + 1))
                    else:
                        edge((x, y + 1), (x + 1, y + 1))

            # Stitch connected edges. Stop a stroke at junctions rather than
            # connecting diagonally opposed wavefronts through a shared corner.
            junctions = {p for p, targets in links.items() if len(targets) != 2}
            starts = [
                *sorted(junctions),
                *sorted(p for p in links if p not in junctions),
            ]
            for start in starts:
                while links[start]:
                    line = [start]
                    current = start
                    while links[current]:
                        nxt = min(links[current])
                        links[current].remove(nxt)
                        links[nxt].remove(current)
                        line.append(nxt)
                        current = nxt
                        if current in junctions or current == start:
                            break
                    xy = np.array(line, dtype=np.float32) * self.cell_size - 0.5
                    np.clip(xy, [0, 0], np.array(self.extent) - 1, out=xy)
                    result.append((k, xy))
        return result

    def rays(self, origin, count=90, max_range=None, yaw=0.0):
        """Reconstruct a rotating fan from a measured pose and the original wall mask.

        Each DDA ray returns its first wall face. Image borders and the range limit
        are misses. Missing, outside, or occupied poses produce an empty scan.
        """
        pixel = self._pixel(origin)
        if pixel is None or self._walls[pixel[1], pixel[0]]:
            return np.empty((0, 2), np.float32), np.empty(0, dtype=bool)
        if not isinstance(count, (int, np.integer)) or count <= 0:
            raise ValueError("模拟扫描束数应为正整数。")
        w, h = self.extent
        limit = min(w, h) * 0.46 if max_range is None else float(max_range)
        if not math.isfinite(limit) or limit <= 0 or not math.isfinite(yaw):
            raise ValueError("量程应为正的有限像素值，扫描朝向应为有限弧度值。")
        px, py = origin
        endpoints = np.empty((count, 2), np.float32)
        hits = np.zeros(count, bool)
        for i in range(count):
            angle = yaw + i * math.tau / count
            dx, dy = math.cos(angle), math.sin(angle)
            sx, sy = (1 if dx > 0 else -1), (1 if dy > 0 else -1)
            tx = abs(1 / dx) if abs(dx) > 1e-12 else math.inf
            ty = abs(1 / dy) if abs(dy) > 1e-12 else math.inf
            x, y = pixel
            nx = abs((x + 0.5 * sx - px) / dx) if math.isfinite(tx) else math.inf
            ny = abs((y + 0.5 * sy - py) / dy) if math.isfinite(ty) else math.inf
            while True:
                t = min(nx, ny)
                if t > limit:
                    t = limit
                    break
                if abs(nx - ny) < 1e-10:
                    crossed = ((x + sx, y), (x, y + sy), (x + sx, y + sy))
                    x, y = x + sx, y + sy
                    nx, ny = nx + tx, ny + ty
                elif nx < ny:
                    x += sx
                    nx += tx
                    crossed = ((x, y),)
                else:
                    y += sy
                    ny += ty
                    crossed = ((x, y),)
                if any(
                    0 <= cx < w and 0 <= cy < h and self._walls[cy, cx]
                    for cx, cy in crossed
                ):
                    hits[i] = True
                    break
                if not (0 <= x < w and 0 <= y < h):
                    break
            endpoints[i] = (px + dx * t, py + dy * t)
        np.clip(endpoints, [0, 0], [w - 1, h - 1], out=endpoints)
        return endpoints, hits
