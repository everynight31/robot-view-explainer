"""Off-axis pinhole view of a map plane and an optional occupancy-based A* reference."""

import heapq
import math

import cv2
import numpy as np
from PIL import Image


def plan_reference(walls, start, goal):
    """Compare point-robot paths on a conservative 4-connected grid in ROI pixels."""
    wall = np.asarray(walls, dtype=bool)
    if wall.ndim != 2 or not wall.size or start is None or goal is None:
        return []
    height, width = wall.shape
    if not 0.002 <= wall.mean() <= 0.86:
        return []
    for p in (start, goal):
        if len(p) != 2 or not all(math.isfinite(n) for n in p):
            return []
        if not 0 <= p[0] <= width - 1 or not 0 <= p[1] <= height - 1:
            return []

    # Any wall pixel blocks its whole tile, including thin barriers. A border tile
    # never extends the admissible region outside the image.
    step = max(1, math.ceil(max(width, height) / 300))
    rows, cols = math.ceil(height / step), math.ceil(width / step)
    pad = np.pad(wall, ((0, rows * step - height), (0, cols * step - width)))
    blocked = pad.reshape(rows, step, cols, step).any(axis=(1, 3))

    def tile(point):
        return int(round(point[0])) // step, int(round(point[1])) // step

    def centre(cell):
        x, y = cell
        return (
            (x * step + min((x + 1) * step, width) - 1) / 2,
            (y * step + min((y + 1) * step, height) - 1) / 2,
        )

    a, b = tile(start), tile(goal)
    if blocked[a[1], a[0]] or blocked[b[1], b[0]]:
        return []
    start, goal = tuple(map(float, start)), tuple(map(float, goal))
    if start == goal:
        return []
    if a == b:
        return [start, goal]

    def estimate(cell):
        return abs(cell[0] - b[0]) + abs(cell[1] - b[1])

    heap = [(estimate(a), 0, a)]
    cost, previous = {a: 0}, {a: None}
    while heap:
        _, neg_g, here = heapq.heappop(heap)
        if -neg_g != cost[here]:
            continue
        if here == b:
            break
        x, y = here
        for nx, ny in ((x + 1, y), (x, y + 1), (x - 1, y), (x, y - 1)):
            nxt = (nx, ny)
            if not 0 <= nx < cols or not 0 <= ny < rows or blocked[ny, nx]:
                continue
            g = cost[here] + 1
            if g < cost.get(nxt, math.inf):
                previous[nxt], cost[nxt] = here, g
                heapq.heappush(heap, (g + estimate(nxt), -g, nxt))
    if b not in previous:
        return []
    cells = [b]
    while cells[-1] != a:
        cells.append(previous[cells[-1]])
    cells.reverse()
    turns = [cells[0]]
    for left, mid, right in zip(cells, cells[1:], cells[2:]):
        if left[0] != right[0] and left[1] != right[1]:
            turns.append(mid)
    turns.append(cells[-1])
    points = []
    for point in [start, *map(centre, turns), goal]:
        if not points or points[-1] != point:
            points.append(point)
    return points


class Perspective:
    """Project a textured ground plane and constant-height wall mask with a pinhole camera."""

    def __init__(self, walls, background, size):
        self.size = tuple(map(int, size))
        wall = np.asarray(walls, dtype=bool)
        bg = np.asarray(background, dtype=np.uint8)
        if wall.ndim != 2 or min(wall.shape) < 2 or wall.shape != bg.shape[:2]:
            raise ValueError("三维投影要求地图背景与障碍掩膜大小一致。")
        h, w = wall.shape
        self._centre = np.array([(w - 1) / 2, (h - 1) / 2])
        extent = max(h, w)
        self._focal = extent * 1.85
        self._wall_h = min(w, h) * 0.057
        corners = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
        shape = np.vstack([self._camera(corners, z) for z in (0.0, self._wall_h)])
        lo, hi = shape.min(axis=0), shape.max(axis=0)
        self._scale = min(np.asarray(self.size) * 0.89 / (hi - lo))
        self._offset = np.asarray(self.size) / 2 - (lo + hi) / 2 * self._scale

        def matrix(z):
            return cv2.getPerspectiveTransform(
                corners, self._screen(corners, z).astype(np.float32)
            )

        gray = cv2.cvtColor(bg, cv2.COLOR_RGB2GRAY) if bg.ndim == 3 else bg
        floor = (np.array([210.0, 220.0, 211.0]) + gray[:, :, None] * 0.075).astype(
            np.uint8
        )
        pitch = max(5, round(extent / 21))
        floor[::pitch] = (195, 211, 202)
        floor[:, ::pitch] = (195, 211, 202)
        self._floor = cv2.warpPerspective(
            floor,
            matrix(0.0),
            self.size,
            borderValue=(239, 241, 234),
            flags=cv2.INTER_LINEAR,
        )
        # Project the wall cross section at successive heights. The union occludes
        # paths painted on the floor, including paths behind foreground walls.
        self._occluded = np.zeros(self._floor.shape[:2], bool)
        self._wall_layer = np.zeros_like(self._floor)
        mask = wall.astype(np.uint8)
        middle = self._centre.reshape(1, 2)
        wall_px = np.linalg.norm(
            self._screen(middle, self._wall_h) - self._screen(middle, 0)
        )
        levels = max(3, min(90, math.ceil(wall_px * 1.8)))
        for i in range(levels + 1):
            fraction = i / levels
            layer = cv2.warpPerspective(
                mask,
                matrix(self._wall_h * fraction),
                self.size,
                flags=cv2.INTER_NEAREST,
            ).astype(bool)
            self._occluded |= layer
            if i == levels:
                self._wall_layer[layer] = (115, 148, 144)
            else:
                self._wall_layer[layer] = np.array([63, 91, 97]) + fraction * np.array(
                    [17, 23, 21]
                )
        self._pen = max(1, round(min(self.size) / 185))

    def _camera(self, xy, z):
        x, y = (np.asarray(xy) - self._centre).T
        lateral = 0.91 * x + 0.415 * y
        near = -0.415 * x + 0.91 * y
        depth = self._focal - 0.75 * near - 0.66 * z
        return (
            np.column_stack([lateral, 0.66 * near - 0.75 * z])
            * self._focal
            / depth[:, None]
        )

    def _screen(self, xy, z=0):
        return self._camera(xy, z) * self._scale + self._offset

    def render(self, trail, current=None, reference=()):
        image = self._floor.copy()
        if reference is not None and len(reference) >= 2:
            points = self._screen(reference)
            period = max(6, self._pen * 4)
            phase = 0.0
            for a, b in zip(points, points[1:]):
                length = np.linalg.norm(b - a)
                if length < 1e-8:
                    continue
                pos = 0.0
                while pos < length - 1e-8:
                    on = phase < period * 0.55
                    span = min(length - pos, (period * 0.55 if on else period) - phase)
                    if on:
                        p, q = (a + (b - a) * t / length for t in (pos, pos + span))
                        cv2.line(
                            image,
                            tuple(np.rint(p).astype(int)),
                            tuple(np.rint(q).astype(int)),
                            (33, 124, 133),
                            self._pen,
                            cv2.LINE_AA,
                        )
                    pos += span
                    phase = (phase + span) % period
        run = []

        def stroke():
            if len(run) >= 2:
                points = np.rint(self._screen(run, self._wall_h * 0.035)).astype(
                    np.int32
                )
                cv2.polylines(
                    image, [points], False, (212, 90, 54), self._pen + 1, cv2.LINE_AA
                )

        for p in trail:
            if p is None:
                stroke()
                run.clear()
            else:
                run.append(p)
        stroke()
        if current is not None:
            xy = tuple(np.rint(self._screen([current])[0]).astype(int))
            cv2.circle(image, xy, self._pen * 3, (255, 253, 242), -1, cv2.LINE_AA)
            cv2.circle(image, xy, self._pen * 2, (212, 90, 54), -1, cv2.LINE_AA)
        image[self._occluded] = self._wall_layer[self._occluded]
        return Image.fromarray(image)
