"""Deterministic planar lidar model and four-neighbour planning on observed free cells."""

from __future__ import annotations

import heapq
import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path

RANGE = 7.5
BEAMS = 96
SCENES = {
    "hallway": (
        "###################",
        "#.................#",
        "#....###..........#",
        "#....###...####...#",
        "#.S..###...####.G.#",
        "#....###...####...#",
        "#..........####...#",
        "#.................#",
        "###################",
    ),
    "warehouse": (
        "####################",
        "#..................#",
        "#..###..###..###...#",
        "#..###..###..###.G.#",
        "#..................#",
        "#..###..###..###...#",
        "#..###..###..###...#",
        "#.S................#",
        "####################",
    ),
}


@dataclass(frozen=True)
class Frame:
    phase: str
    pose: tuple
    heading: float
    rays: tuple
    free: frozenset
    occupied: frozenset
    route: tuple


def adjacent(p):
    x, y = p
    return ((x + 1, y), (x, y + 1), (x - 1, y), (x, y - 1))


def centre(p):
    return p[0] + 0.5, p[1] + 0.5


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def unwind(previous, p):
    path = [p]
    while previous[path[-1]] is not None:
        path.append(previous[path[-1]])
    return tuple(reversed(path))


def astar(free, start, goal):
    if goal not in free:
        return ()
    queue = [(manhattan(start, goal), 0, start)]
    cost, previous = {start: 0}, {start: None}
    while queue:
        _, depth, p = heapq.heappop(queue)
        if depth != cost[p]:
            continue
        if p == goal:
            return unwind(previous, p)
        for nxt in adjacent(p):
            g = depth + 1
            if nxt in free and g < cost.get(nxt, math.inf):
                previous[nxt], cost[nxt] = p, g
                heapq.heappush(queue, (g + manhattan(nxt, goal), g, nxt))
    return ()


def find_frontier(current, goal, free, occupied, scanned):
    """Visit an unscanned reachable free cell beside unknown space, favouring the goal."""
    previous = {current: None}
    queue = deque([(current, 0)])
    candidates = []
    while queue:
        p, depth = queue.popleft()
        if p not in scanned and any(
            n not in free and n not in occupied for n in adjacent(p)
        ):
            candidates.append((manhattan(p, goal), depth, p))
        for nxt in adjacent(p):
            if nxt in free and nxt not in previous:
                previous[nxt] = p
                queue.append((nxt, depth + 1))
    return unwind(previous, min(candidates)[2]) if candidates else ()


def motion(path, fraction, fallback):
    if len(path) == 1:
        return centre(path[0]), fallback, 0
    position = max(0.0, min(fraction, 1.0)) * (len(path) - 1)
    step = min(int(position), len(path) - 2)
    a, b = path[step : step + 2]
    dx, dy = b[0] - a[0], b[1] - a[1]
    t = position - step
    return (a[0] + 0.5 + dx * t, a[1] + 0.5 + dy * t), math.atan2(dy, dx), int(position)


def markers(rows):
    height, width = len(rows), len(rows[0]) if rows else 0
    if not (3 <= height <= 32 and 3 <= width <= 48):
        raise ValueError("地图尺寸应为 3–48 列、3–32 行。")
    positions = {"S": [], "G": []}
    for y, row in enumerate(rows):
        if len(row) != width:
            raise ValueError(f"地图第 {y + 1} 行长 {len(row)}，预期 {width}。")
        for x, char in enumerate(row):
            if char not in "#.SG":
                raise ValueError(
                    f"地图第 {y + 1} 行、第 {x + 1} 列含无效字符 {char!r}。"
                )
            if (x in (0, width - 1) or y in (0, height - 1)) and char != "#":
                raise ValueError(f"地图第 {y + 1} 行、第 {x + 1} 列位于边界，应为 #。")
            if char in positions:
                positions[char].append((x, y))
    for ch, points in positions.items():
        if len(points) != 1:
            raise ValueError(f"地图需要恰好一个 {ch}，当前有 {len(points)} 个。")
    return positions["S"][0], positions["G"][0]


class World:
    sensor_range = RANGE

    def __init__(self, rows):
        self.rows = tuple(rows)
        self.start, self.goal = markers(self.rows)
        self.width, self.height = len(self.rows[0]), len(self.rows)
        self._yaw = math.atan2(
            self.goal[1] - self.start[1], self.goal[0] - self.start[0]
        )
        self._angles = tuple(self._yaw + i * math.tau / BEAMS for i in range(BEAMS))
        self._free_at, self._wall_at = {}, {}
        self._survey = [self.start]
        self._first_rays = self._observe(self.start, 0, sweep=True)
        self._explore()

    def _trace(self, pose, angle, limit, stamp=None):
        """Traverse grid faces until the beam hits its first wall or runs out of range."""
        px, py = pose
        x, y = math.floor(px), math.floor(py)
        dx, dy = math.cos(angle), math.sin(angle)
        sx, sy = (1 if dx > 0 else -1), (1 if dy > 0 else -1)
        tx = abs(1 / dx) if abs(dx) > 1e-12 else math.inf
        ty = abs(1 / dy) if abs(dy) > 1e-12 else math.inf
        nx = abs((x + (sx > 0) - px) / dx) if math.isfinite(tx) else math.inf
        ny = abs((y + (sy > 0) - py) / dy) if math.isfinite(ty) else math.inf
        if stamp is not None:
            self._free_at.setdefault((x, y), stamp)
        while True:
            t = min(nx, ny)
            if t > limit:
                return px + dx * limit, py + dy * limit, False
            if abs(nx - ny) < 1e-10:
                cells = ((x + sx, y), (x, y + sy), (x + sx, y + sy))
                x, y = x + sx, y + sy
                nx, ny = nx + tx, ny + ty
            elif nx < ny:
                x += sx
                nx += tx
                cells = ((x, y),)
            else:
                y += sy
                ny += ty
                cells = ((x, y),)
            for cx, cy in cells:
                if self.rows[cy][cx] == "#":
                    if stamp is not None:
                        self._wall_at.setdefault((cx, cy), stamp)
                    return px + dx * t, py + dy * t, True
            if stamp is not None:
                self._free_at.setdefault((x, y), stamp)

    def cast(self, pose, angle, max_range=RANGE):
        return self._trace(pose, angle, max_range)

    def _observe(self, cell, stamp, sweep=False):
        return tuple(
            self._trace(centre(cell), angle, RANGE, i if sweep else stamp)
            for i, angle in enumerate(self._angles)
        )

    def _explore(self):
        scanned, current = {self.start}, self.start
        while not astar(self._free_at, self.start, self.goal):
            path = find_frontier(
                current, self.goal, self._free_at, self._wall_at, scanned
            )
            if not path:
                break
            for current in path[1:]:
                self._survey.append(current)
                if current not in scanned:
                    self._observe(current, BEAMS - 2 + len(self._survey))
                    scanned.add(current)
        self.route = astar(self._free_at, self.start, self.goal)
        self._survey.extend(astar(self._free_at, current, self.start)[1:])

    def frame(self, progress):
        t = min(1.0, max(0.0, progress))
        route = ()
        if t < 0.30:
            phase = "scan"
            stamp = min(BEAMS - 1, int(t / 0.30 * BEAMS))
            pose, heading = centre(self.start), self._angles[stamp]
            rays = self._first_rays[max(0, stamp - 12) : stamp + 1]
        else:
            if t < 0.65:
                phase = "map"
                pose, heading, idx = motion(self._survey, (t - 0.30) / 0.35, self._yaw)
                stamp = BEAMS - 1 + idx
            else:
                phase = "plan"
                stamp = BEAMS + len(self._survey)
                pose, heading, _ = motion(
                    self.route or (self.start,), (t - 0.80) / 0.20, self._yaw
                )
                if t >= 1 and self.route:
                    pose = centre(self.goal)
                count = 1 + int(
                    max(0.0, (t - 0.65) / 0.15) * max(0, len(self.route) - 1)
                )
                route = self.route[:count]
            # Measurements fused into the map are acquired at cell centres.
            rays = tuple(
                self.cast(pose, heading + math.radians(i * 3)) for i in range(-12, 13)
            )
        free = frozenset(p for p, when in self._free_at.items() if when <= stamp)
        occupied = frozenset(p for p, when in self._wall_at.items() if when <= stamp)
        return Frame(phase, pose, heading, rays, free, occupied, route)


def build_world(scene="hallway", map_file=None):
    if map_file is not None:
        return World(Path(map_file).read_text(encoding="utf-8-sig").splitlines())
    if scene not in SCENES:
        raise ValueError(f"未知场景 {scene!r}，可用 hallway、warehouse。")
    return World(SCENES[scene])
