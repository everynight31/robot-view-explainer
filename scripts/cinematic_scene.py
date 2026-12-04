"""Procedural pinhole-camera shots for measured raster maps. Returns RGB frames."""

from __future__ import annotations

import math

import cv2
import numpy as np

AA = cv2.LINE_AA
TAU = math.tau
TRACK = (255, 222, 158)
COMPARE = (101, 218, 239)
SCAN_BEAMS = 72


def ease(t):
    t = float(np.clip(t, 0, 1))
    return t * t * (3 - 2 * t)


def rgb(value):
    return tuple(int(x) for x in np.clip(value, 0, 255))


def as3(xy, z=0):
    pts = np.asarray(xy, np.float32).reshape(-1, 2)
    return np.column_stack((pts, np.broadcast_to(z, (len(pts),)))).astype(np.float32)


class Camera:
    def __init__(self, size, target, azimuth, elevation, span, center_y=0.495):
        w, h = size
        self.size = size
        self.focal = max(w * 0.92, h * 0.65)
        distance = self.focal / w * span
        ca, sa = math.cos(azimuth), math.sin(azimuth)
        ce, se = math.cos(elevation), math.sin(elevation)
        offset = np.float32([ca * ce, sa * ce, se])
        self.eye = np.asarray(target) + distance * offset
        forward = -offset
        right = np.float32([-sa, ca, 0])
        self.rotation = np.float32([right, -np.cross(right, forward), forward]).T
        self.center = np.float32([w * 0.5, h * center_y])

    def project(self, xyz):
        xyz = np.asarray(xyz, dtype=np.float32)
        p = (xyz - self.eye) @ self.rotation
        depth = p[..., 2]
        screen = self.center + p[..., :2] * (
            self.focal / np.maximum(depth[..., None], 0.002)
        )
        return np.rint(np.clip(screen, -30000, 30000)).astype(np.int32), depth


class Chassis:
    """Layered plates, four treaded drive wheels, suspension, and a spinning lidar."""

    def __init__(self):
        self.faces, self.lines = [], []
        self.spindle = []
        navy = (32, 75, 100)
        glass = (53, 126, 147)
        bright = (130, 224, 231)
        rubber = (24, 46, 64)
        alloy = (124, 176, 184)

        def face(points, color, rim):
            self.faces.append(
                (np.asarray(points, np.float32), np.array(color), tuple(rim))
            )

        def line(points, color, wide=1):
            self.lines.append((np.array(points, np.float32), color, wide))

        def plate(x0, x1, y0, y1, z0, z1, cut, top, side, edge):
            ring = [
                (x0 + cut, y0),
                (x1 - cut, y0),
                (x1, y0 + cut),
                (x1, y1 - cut),
                (x1 - cut, y1),
                (x0 + cut, y1),
                (x0, y1 - cut),
                (x0, y0 + cut),
            ]
            low, high = as3(ring, z0), as3(ring, z1)
            face(high, top, edge)
            for i, j in zip(range(8), [1, 2, 3, 4, 5, 6, 7, 0]):
                face([low[i], low[j], high[j], high[i]], side, edge)

        def cylinder(origin, axis, radius, length, n, body, cap, rim):
            origin = np.array(origin, np.float32)
            axis = np.array(axis, np.float32)
            v = np.array([1, 0, 0], np.float32)
            q = np.cross(axis, v)
            theta = np.arange(n) * TAU / n
            circle = (
                v[None, :] * np.cos(theta[:, None])
                + q[None, :] * np.sin(theta[:, None])
            ) * radius
            lo, hi = origin + circle, origin + circle + axis * length
            face(lo, cap, rim)
            face(hi, cap, rim)
            for i in range(n):
                j = (i + 1) % n
                face([lo[i], lo[j], hi[j], hi[i]], body, body)

        for ax in (-0.66, 0.66):
            for side in (-1, 1):
                y = 0.57 * side
                cylinder(
                    (ax, y, 0.32),
                    (0, side, 0),
                    0.32,
                    0.17,
                    16,
                    rubber,
                    navy,
                    (65, 130, 148),
                )
                cylinder(
                    (ax, y + side * 0.175, 0.32),
                    (0, side, 0),
                    0.215,
                    0.024,
                    16,
                    navy,
                    alloy,
                    (147, 218, 224),
                )
                cylinder(
                    (ax, y + side * 0.205, 0.32),
                    (0, side, 0),
                    0.095,
                    0.025,
                    12,
                    rubber,
                    glass,
                    bright,
                )
                for k in range(10):
                    a = k * TAU / 10
                    co, si = math.cos(a), math.sin(a)
                    line(
                        [
                            (ax + 0.12 * co, y + side * 0.205, 0.32 + 0.12 * si),
                            (ax + 0.19 * co, y + side * 0.205, 0.32 + 0.19 * si),
                        ],
                        navy,
                    )
                    line(
                        [
                            (ax + 0.32 * co, y + 0.035 * side, 0.32 + 0.32 * si),
                            (ax + 0.32 * co, y + 0.14 * side, 0.32 + 0.32 * si),
                        ],
                        (56, 104, 120),
                    )
        plate(-1.02, 1.02, -0.56, 0.56, 0.24, 0.36, 0.20, glass, navy, (101, 194, 212))
        plate(
            -0.89,
            0.89,
            -0.48,
            0.48,
            0.39,
            0.46,
            0.12,
            (82, 142, 149),
            navy,
            (129, 212, 219),
        )
        plate(
            -0.59,
            0.56,
            -0.35,
            0.35,
            0.46,
            0.57,
            0.08,
            navy,
            (44, 87, 95),
            (66, 141, 155),
        )
        for x in (-0.80, 0.80):
            for y in (-0.42, 0.42):
                cylinder(
                    (x, y, 0.42),
                    (0, 0, 1),
                    0.052,
                    0.28,
                    8,
                    alloy,
                    bright,
                    (112, 181, 191),
                )
        plate(
            -0.98,
            0.98,
            -0.535,
            0.535,
            0.70,
            0.758,
            0.22,
            (102, 163, 174),
            glass,
            (170, 237, 238),
        )
        # Embedded bezel and parallel ventilation cuts on the top deck.
        plate(
            -0.65,
            0.61,
            -0.32,
            0.32,
            0.76,
            0.78,
            0.08,
            (31, 73, 93),
            glass,
            (121, 206, 216),
        )
        for x in np.linspace(-0.5, -0.14, 6):
            line([(x, -0.23, 0.785), (x + 0.055, 0.23, 0.785)], (109, 177, 188))
        # The open upper frame keeps the sensor, wiring and drive deck visible in the hero shot.
        for x, y in ((-0.73, -0.39), (-0.73, 0.39), (0.67, -0.39), (0.67, 0.39)):
            cylinder(
                (x, y, 0.756),
                (0, 0, 1),
                0.032,
                0.942,
                8,
                (60, 120, 144),
                (165, 229, 236),
                (147, 212, 221),
            )
            cylinder((x, y, 0.76), (0, 0, 1), 0.060, 0.062, 10, navy, alloy, bright)
        plate(
            -0.85,
            0.82,
            -0.49,
            0.49,
            1.69,
            1.76,
            0.19,
            (76, 138, 153),
            (39, 91, 111),
            (158, 227, 236),
        )
        plate(
            -0.65,
            0.64,
            -0.38,
            0.38,
            1.76,
            1.78,
            0.14,
            (32, 69, 87),
            (58, 100, 114),
            (107, 169, 185),
        )
        plate(
            -0.61,
            -0.04,
            -0.26,
            0.25,
            0.78,
            0.99,
            0.06,
            (50, 93, 108),
            navy,
            (111, 185, 198),
        )
        for k in range(5):
            line(
                [(-0.54 + k * 0.09, -0.21, 0.998), (-0.51 + k * 0.09, 0.19, 0.998)],
                (128, 192, 196),
            )
        for y in (-0.30, 0.30):
            line(
                [(-0.7, y, 0.83), (-0.62, y, 1.02), (-0.66, y, 1.38), (-0.73, y, 1.67)],
                (84, 163, 186),
            )
        cylinder((0.27, 0, 1.78), (0, 0, 1), 0.20, 0.09, 18, navy, glass, bright)
        cylinder(
            (0.27, 0, 1.87), (0, 0, 1), 0.245, 0.075, 24, alloy, glass, (196, 248, 245)
        )
        cylinder(
            (0.27, 0, 1.945),
            (0, 0, 1),
            0.21,
            0.123,
            24,
            (22, 50, 67),
            navy,
            (89, 166, 186),
        )
        cylinder(
            (0.27, 0, 2.068),
            (0, 0, 1),
            0.235,
            0.045,
            24,
            glass,
            bright,
            (211, 255, 250),
        )
        for side in (-1, 1):
            line(
                [(0.83, side * 0.35, 0.77), (0.91, side * 0.25, 0.77)],
                (213, 252, 240),
                2,
            )
            line(
                [(-0.80, side * 0.37, 0.362), (0.80, side * 0.37, 0.362)],
                (115, 240, 237),
            )
        for k in range(4):
            a = TAU * k / 4
            self.spindle.append([0.27 + 0.17 * math.cos(a), 0.17 * math.sin(a), 2.117])
        # Project the entire chassis once per frame, including all wheel segments.
        self.points = np.concatenate(
            [f[0] for f in self.faces] + [s[0] for s in self.lines] + [self.spindle]
        )
        lens = [len(f[0]) for f in self.faces] + [len(s[0]) for s in self.lines] + [4]
        self.starts = np.cumsum([0] + lens[:-1])
        self.counts = lens
        self.normals = []
        for points, _, _ in self.faces:
            n = np.cross(points[1] - points[0], points[2] - points[0])
            self.normals.append(n / max(np.linalg.norm(n), 1e-9))
        self.normals = np.array(self.normals)
        self.colors = np.array([f[1] for f in self.faces])

    def draw(self, image, cam, origin, yaw, scale, tick):
        co, si = math.cos(yaw), math.sin(yaw)
        matrix = np.float32([[co, si, 0], [-si, co, 0], [0, 0, 1]])
        vertices = (self.points @ matrix) * scale + origin
        local_spin = self.points[-4:].copy()
        spin = tick * 4
        cc, ss = math.cos(spin), math.sin(spin)
        local_spin[:, :2] = (local_spin[:, :2] - [0.27, 0]) @ [[cc, ss], [-ss, cc]] + [
            0.27,
            0,
        ]
        vertices[-4:] = local_spin @ matrix * scale + origin
        points, z = cam.project(vertices)
        if np.min(z) <= 0.009:
            return
        means = np.add.reduceat(z, self.starts) / self.counts
        order = np.argsort(means)[::-1]
        light = np.array([-0.35, -0.32, 0.88])
        intensity = 0.57 + 0.45 * np.abs((self.normals @ matrix) @ light)
        colors = (
            np.clip(self.colors * intensity[:, None], 0, 255).astype(np.uint8).tolist()
        )
        face_count = len(self.faces)
        width = cam.size[0]
        # Subpixel facets collapse in the wider shots, where a single glow contour reads better.
        if np.ptp(points[:, 0]) < 17:
            cv2.fillConvexPoly(image, cv2.convexHull(points), (131, 207, 217), AA)
            return
        for i in order:
            start = self.starts[i]
            p = points[start : start + self.counts[i]]
            if i < face_count:
                cv2.fillConvexPoly(image, p, colors[i], lineType=AA)
                cv2.polylines(image, [p], True, self.faces[i][2], 1, AA)
            elif i < face_count + len(self.lines):
                _, color, thick = self.lines[i - face_count]
                cv2.polylines(
                    image, [p], False, color, max(1, round(thick * width / 760)), AA
                )
            else:
                cv2.polylines(image, [p], True, (209, 251, 237), 1, AA)


class Scene:
    """Map coordinates in source ROI pixels. All generated geometry uses the same scale."""

    def __init__(self, walls, model, size):
        self.walls = np.asarray(walls, dtype=bool)
        self.model = model
        self.size = tuple(map(int, size))
        h, w = self.walls.shape
        self.scale = float(max(w, h))
        self.wh = np.float32([w, h]) / self.scale
        self.center = self.wh * 0.5
        self.body_scale = max(0.010, min(self.wh) * 0.048)
        self.robot = Chassis()
        self.pen = max(1, round(self.size[0] / 540))
        self.goal = getattr(model, "goal", None)
        self._build_floor()
        self._build_walls()
        self._build_layers()
        # The subtle falloff keeps the center luminous and the canvas edges in the void.
        ow, oh = self.size
        yy, xx = np.ogrid[-1 : 1 : complex(0, oh), -1 : 1 : complex(0, ow)]
        self.falloff = (1 - 0.22 * np.minimum(1, (xx * xx + yy * yy) * 0.77)).astype(
            np.float32
        )

    def _build_floor(self):
        res = 1000
        self.floor_area = (-0.72, -0.72, 1.72, 1.72)
        tex = np.zeros((res, res, 3), np.uint8)
        tex[:] = (7, 13, 21)
        x0, y0, x1, y1 = self.floor_area
        pitch = 0.038
        for k in range(-20, 46):
            xy = round((k * pitch - x0) / (x1 - x0) * (res - 1))
            col = (28, 44, 54) if k % 5 == 0 else (17, 27, 38)
            cv2.line(tex, (xy, 0), (xy, res - 1), col, 1, AA)
            cv2.line(tex, (0, xy), (res - 1, xy), col, 1, AA)
        self.floor_tex = tex
        self.floor_corners = np.float32(
            [[x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0]]
        )
        self.texture_xy = np.float32(
            [[0, 0], [res - 1, 0], [res - 1, res - 1], [0, res - 1]]
        )

    def _build_walls(self):
        h, w = self.walls.shape
        mask = self.walls.astype(np.uint8)
        outlines, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        self.outlines = []
        self.wall_faces = []
        self.cloud = np.empty((0, 3), np.float32)
        rng = np.random.default_rng(16031)
        clouds = []
        for c in outlines:
            if cv2.arcLength(c, True) < max(6, self.scale * 0.017):
                continue
            # Decimate visual wall outlines without changing planning or ray geometry.
            path = (
                cv2.approxPolyDP(c, max(0.6, self.scale * 0.0016), True).reshape(-1, 2)
                / self.scale
            )
            if len(path) < 2:
                continue
            self.outlines.append(path.astype(np.float32))
            raised = min(self.wh) * 0.105
            for a, b in zip(path, np.roll(path, -1, axis=0)):
                self.wall_faces.append(as3([a, b, b, a], [0, 0, raised, raised]))
            walk = np.vstack([path, path[:1]])
            for a, b in zip(walk, walk[1:]):
                n = int(np.ceil(np.linalg.norm(b - a) * 320))
                if not n:
                    continue
                base = a + (b - a) * np.arange(n)[:, None] / n
                for level in (0, 0.14, 0.28, 0.43, 0.58, 0.73, 0.87, 1):
                    xy = base + rng.normal(0, 0.00085, (n, 2))
                    z = (level + rng.normal(0, 0.026, n)) * min(self.wh) * 0.105
                    clouds.append(as3(xy, np.maximum(0, z)))
        if clouds:
            self.cloud = np.vstack(clouds)
            if len(self.cloud) > 18000:
                self.cloud = self.cloud[rng.choice(len(self.cloud), 18000, False)]
        self.wall_faces = np.asarray(self.wall_faces, dtype=np.float32)
        self.spark = rng.random(len(self.cloud))

    def _build_layers(self):
        model = self.model
        blocked = np.asarray(model.blocked)
        clearance = np.asarray(model.clearance)
        cost = np.asarray(model.cost)
        rows, cols = blocked.shape
        self.unit = model.cell_size / self.scale
        self.z_height = min(self.wh) * 0.29
        self.zmax = max(1, int(np.max(cost)))
        self.field_vertices = []
        self.field_colors = []
        self.field_lines = []
        self.terrace_vertices = []
        self.terrace_colors = []
        inflation = max(0.001, float(model.stats["inflation_px"]))
        terr = np.where(
            (~blocked) & (clearance <= inflation),
            np.ceil(3 * np.maximum(0.01, 1 - clearance / inflation)),
            0,
        ).astype(int)
        palette = [(0, 0, 0), (39, 128, 177), (194, 102, 88), (239, 103, 158)]
        for y, x in zip(*np.nonzero(terr)):
            v = terr[y, x]
            a, b = x * self.unit, y * self.unit
            e, f = np.minimum([a + self.unit, b + self.unit], self.wh)
            z = v * 0.012 * min(self.wh)
            corners = [[a, b], [e, b], [e, f], [a, f]]
            self.terrace_vertices.append(as3(corners, z))
            self.terrace_colors.append(palette[v])
            for i, (dy, dx) in enumerate(((-1, 0), (0, 1), (1, 0), (0, -1))):
                yy, xx = y + dy, x + dx
                other = terr[yy, xx] if 0 <= yy < rows and 0 <= xx < cols else 0
                if other < v:
                    a0, a1 = corners[i], corners[(i + 1) % 4]
                    self.terrace_vertices.append(as3([a0, a1, a1, a0], [0, 0, z, z]))
                    self.terrace_colors.append(rgb(np.array(palette[v]) * 0.55))
        stride = max(1, int(np.ceil(max(rows, cols) / 58)))
        lut = np.float32(
            [
                [42, 160, 182],
                [39, 131, 209],
                [95, 108, 204],
                [171, 88, 177],
                [241, 144, 113],
            ]
        )
        for y in range(0, rows - stride, stride):
            for x in range(0, cols - stride, stride):
                window = cost[y : y + stride + 1, x : x + stride + 1]
                if np.any(window < 0):
                    continue
                cells = np.array(
                    [[x, y], [x + stride, y], [x + stride, y + stride], [x, y + stride]]
                )
                levels = cost[cells[:, 1], cells[:, 0]] / self.zmax
                coords = np.minimum((cells + 0.5) * self.unit, self.wh)
                self.field_vertices.append(as3(coords, levels * self.z_height))
                t = float(levels.mean()) * (len(lut) - 1)
                i = min(len(lut) - 2, int(t))
                self.field_colors.append(
                    rgb(lut[i] * (1 - (t - i)) + lut[i + 1] * (t - i))
                )
        for step, coords in model.contours(levels=9):
            if len(coords) > 1:
                self.field_lines.append(
                    as3(
                        np.asarray(coords) / self.scale,
                        step / self.zmax * self.z_height + 0.001,
                    )
                )
        self.terrace_vertices = np.array(self.terrace_vertices, dtype=np.float32)
        self.field_vertices = np.array(self.field_vertices, dtype=np.float32)
        self.field_level = (
            self.field_vertices[:, :, 2].mean(axis=1) / self.z_height
            if len(self.field_vertices)
            else np.zeros(0)
        )
        self.band_level = (
            self.terrace_vertices[:, :, 2].max(axis=1) / (0.012 * min(self.wh))
            if len(self.terrace_vertices)
            else np.zeros(0)
        )

    def _mesh(self, img, cam, vertices, colors, fraction, wire=False, visible=None):
        if len(vertices) == 0:
            return
        xyz = vertices.copy()
        xyz[:, :, 2] *= fraction
        uv, depth = cam.project(xyz)
        w, h = self.size
        valid = (
            (np.min(depth, axis=1) > 0.008)
            & (np.max(uv[:, :, 0], axis=1) >= 0)
            & (np.min(uv[:, :, 0], axis=1) < w)
            & (np.max(uv[:, :, 1], axis=1) >= 0)
            & (np.min(uv[:, :, 1], axis=1) < h)
        )
        if visible is not None:
            valid &= visible
        items = np.flatnonzero(valid)
        for i in items[np.argsort(depth[items].mean(axis=1))[::-1]]:
            col = colors[i]
            cv2.fillConvexPoly(img, uv[i], col, lineType=cv2.LINE_8)
            if wire:
                cv2.polylines(
                    img,
                    [uv[i]],
                    True,
                    (int(col[0] * 0.61), int(col[1] * 0.69), int(col[2] * 0.72)),
                    1,
                    AA,
                )

    def _line(self, img, cam, xyz, color, thick=1, closed=False):
        uv, z = cam.project(xyz)
        if np.all(z > 0.008) and len(uv) > 1:
            cv2.polylines(img, [uv], closed, color, thick, AA)
        elif len(uv) > 1:
            for i in range(len(uv) - 1):
                if min(z[i], z[i + 1]) > 0.008:
                    cv2.line(img, tuple(uv[i]), tuple(uv[i + 1]), color, thick, AA)

    def _point_walls(self, img, cam, intensity, tick):
        if not len(self.cloud) or intensity < 0.02:
            return
        p, d = cam.project(self.cloud)
        w, h = self.size
        visible = (
            (d > 0.02) & (p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h)
        )
        p = p[visible]
        if not len(p):
            return
        zz = self.cloud[visible, 2] / (min(self.wh) * 0.105)
        bright = (0.61 + self.spark[visible] * 0.54) * intensity
        colors = (
            np.stack([90 + 105 * zz, 170 + 15 * zz, 206 + 45 * zz], axis=1)
            * bright[:, None]
        )
        px, py = p.T
        for dx, dy, factor in ((0, 0, 1), (1, 0, 0.70), (0, 1, 0.70), (1, 1, 0.32)):
            sx = np.minimum(w - 1, px + dx)
            sy = np.minimum(h - 1, py + dy)
            img[sy, sx] = np.maximum(
                img[sy, sx], np.clip(colors * factor, 0, 255).astype(np.uint8)
            )
        if intensity > 0.38:
            for path in self.outlines:
                self._line(
                    img,
                    cam,
                    as3(path, 0.001),
                    rgb(np.array([65, 127, 157]) * intensity),
                    1,
                    True,
                )
                self._line(
                    img,
                    cam,
                    as3(path, min(self.wh) * 0.105),
                    rgb(np.array([88, 154, 171]) * intensity),
                    1,
                    True,
                )

    def _scan(self, img, cam, origin, tick, strength):
        if origin is None or strength < 0.02:
            return
        n = SCAN_BEAMS
        yaw = 0.0
        endpoints, hits = self.model.rays(
            np.asarray(origin[:2]) * self.scale, count=n, yaw=yaw
        )
        if len(endpoints) != n:
            return
        theta = np.arange(n) * TAU / n
        head = tick * 1.5
        delta = (head - theta) % TAU
        energy = (0.13 + 0.87 * np.exp(-delta / 1.25)) * strength
        z = self.body_scale * 1.99
        start, _ = cam.project([[origin[0], origin[1], z]])
        end, depth = cam.project(as3(np.asarray(endpoints) / self.scale, z))
        for i in range(n):
            j = (i + 1) % n
            if (
                hits[i]
                and hits[j]
                and min(depth[i], depth[j]) > 0.016
                and np.linalg.norm(endpoints[i] - endpoints[j]) < self.scale * 0.07
            ):
                cv2.line(
                    img,
                    tuple(end[i]),
                    tuple(end[j]),
                    rgb(
                        np.array([116, 201, 229]) * (0.38 + 0.55 * energy[i]) * strength
                    ),
                    self.pen,
                    AA,
                )
        for i, en in enumerate(energy):
            if en < 0.05 or depth[i] < 0.016:
                continue
            if en > 0.44 or (hits[i] and i % 5 == 0):
                cv2.line(
                    img,
                    tuple(start[0]),
                    tuple(end[i]),
                    rgb(np.array([109, 218, 233]) * en),
                    1,
                    AA,
                )
            if hits[i] and en > 0.10:
                cv2.circle(
                    img,
                    tuple(end[i]),
                    max(1, round(self.pen * 1.5)),
                    rgb(np.array([175, 245, 249]) * en),
                    -1,
                    AA,
                )

        if strength == 1 and np.any(hits):
            ranges = np.linalg.norm(
                endpoints - np.asarray(origin[:2]) * self.scale, axis=1
            )
            candidates = np.flatnonzero(hits & (depth > 0.016))
            if len(candidates):
                idx = candidates[
                    np.argmin(np.abs(ranges[candidates] - 0.14 * self.scale))
                ]
                a, b = start[0], end[idx]
                cv2.line(img, tuple(a), tuple(b), (232, 158, 102), self.pen + 1, AA)
                q = np.rint(a + (b - a) * (tick * 1.65 % 1.0)).astype(int)
                cv2.circle(img, tuple(q), self.pen * 2, (255, 247, 203), -1, AA)
                cv2.circle(img, tuple(b), self.pen * 3 + 1, (255, 226, 169), 1, AA)
                self.annotation = (b, f"模拟回波  {ranges[idx]:.0f} px")

    def _path(self, img, cam, trail, reference):
        if reference is not None and len(reference) > 1:
            path = np.asarray(reference) / self.scale
            step = 0.017
            covered = 0.0
            for a, b in zip(path, path[1:]):
                v = b - a
                length = np.linalg.norm(v)
                if length < 1e-8:
                    continue
                pos = 0.0
                while pos < length - 1e-8:
                    phase = (covered + pos) % step
                    visible = phase < step * 0.56
                    end = min(
                        length,
                        pos + max(1e-7, (step * 0.56 if visible else step) - phase),
                    )
                    if visible:
                        self._line(
                            img,
                            cam,
                            as3([a + v * pos / length, a + v * end / length], 0.005),
                            COMPARE,
                            self.pen * 3,
                        )
                    pos = end
                covered += length
        segments = []
        current = []
        for p in trail:
            if p is None:
                if len(current) > 1:
                    segments.append(current)
                current = []
            else:
                current.append(p)
        if len(current) > 1:
            segments.append(current)
        for p in segments:
            pts = as3(np.asarray(p) / self.scale, 0.008)
            self._line(img, cam, pts, (134, 88, 61), self.pen * 4)
            self._line(img, cam, pts, TRACK, self.pen * 2)

    def frame(self, stage, u, camera_time, trail, current, reference=(), heading=None):
        """stage is robot, scan, map, cost, field or route. u is shot progress."""
        stage = {
            "intro": "robot",
            "lidar": "scan",
            "pointcloud": "map",
            "costmap": "cost",
            "distance": "field",
            "path": "route",
            "follow": "route",
        }.get(stage, stage)
        if stage not in ("robot", "scan", "map", "cost", "field", "route"):
            raise ValueError(f"Unknown cinematic stage: {stage}")
        u = ease(u)
        tick = float(camera_time)
        self.annotation = None
        valid = [p for p in trail if p is not None]
        subject = (
            np.array(current if current is not None else valid[-1], np.float32)
            / self.scale
            if current is not None or valid
            else self.center
        )
        if heading is None:
            heading = 0.0
            if current is not None:
                for before in reversed(trail):
                    if before is None:
                        break
                    delta = np.asarray(current) - before
                    if np.linalg.norm(delta) > 0.5:
                        heading = math.atan2(delta[1], delta[0])
                        break
        aim = subject.copy()
        bh = self.body_scale
        if stage == "robot":
            az = heading + (-1.04 + 0.93 * u)
            elev = 0.22 + 0.18 * u
            span = bh * (3.0 + 1.9 * u)
            high = bh * 1.02
        elif stage == "scan":
            az = -0.42 + 0.75 * u
            elev = 0.34 + 0.25 * u
            span = 0.22 + 0.62 * u
            aim = subject * (1 - 0.5 * u) + self.center * 0.5 * u
            high = bh * 0.42
        elif stage == "map":
            az = 0.22 + 1.14 * u
            elev = 0.50 + 0.22 * u
            span = 0.86 + 0.29 * u
            aim = self.center * 0.87 + subject * 0.13
            high = 0.025
        elif stage == "cost":
            az = 1.09 + 0.85 * u
            elev = 0.61 + 0.16 * u
            span = 0.83 + 0.19 * u
            aim = self.center * 0.91 + subject * 0.09
            high = 0.025
        elif stage == "field":
            az = 1.7 + 0.90 * u
            elev = 0.53 + 0.17 * u
            span = 1.06 + 0.12 * u
            aim = self.center
            high = self.z_height * 0.40
        else:
            az = 2.39 + 0.58 * u
            elev = 0.59 - 0.12 * u
            pull = ease((u - 0.76) / 0.24)
            span = (0.76 - 0.37 * u) * (1 - pull) + 1.37 * pull
            elev += 0.42 * pull
            follow = (0.73 + 0.27 * u) * (1 - pull)
            aim = subject * follow + self.center * (1 - follow)
            high = bh * 0.60
        cam = Camera(self.size, [*aim, high], az, elev, span)
        # Compute a direct planar pinhole homography. This remains valid even when
        # the virtual floor extends behind the camera in a chassis close-up.
        src3 = self.floor_corners
        p = (src3 - cam.eye) @ cam.rotation
        uv = cam.center + p[:, :2] * cam.focal / p[:, 2:]
        H = cv2.getPerspectiveTransform(self.texture_xy, uv.astype(np.float32))
        image = cv2.warpPerspective(
            self.floor_tex, H, self.size, borderValue=(4, 8, 14)
        )
        # A homography also maps the mathematical plane behind the horizon; suppress it.
        horizon = cam.center[1] - cam.focal * math.tan(elev)
        if horizon > 0:
            image[: min(int(horizon) + 1, self.size[1])] = (4, 8, 14)
        if stage == "cost":
            self._mesh(
                image,
                cam,
                self.terrace_vertices,
                self.terrace_colors,
                0.34 + 0.66 * u,
                visible=self.band_level >= 2.98 - 2.99 * min(1.0, u * 1.65),
            )
        elif stage == "field":
            fraction = 0.18 + 0.82 * u
            reached = min(1.01, 0.07 + 1.35 * u)
            self._mesh(
                image,
                cam,
                self.field_vertices,
                self.field_colors,
                fraction,
                True,
                self.field_level <= reached,
            )
            for line in self.field_lines:
                if line[0, 2] > self.z_height * reached + 0.0011:
                    continue
                q = line.copy()
                q[:, 2] *= fraction
                self._line(image, cam, q, (148, 219, 231), 1)
        wall_strength = {
            "robot": 0.05,
            "scan": 0.5 + 0.35 * u,
            "map": 0.95,
            "cost": 0.63,
            "field": 0.37,
            "route": 0.68,
        }[stage]
        if stage in ("scan", "map", "route") and len(self.wall_faces):
            polygons, dep = cam.project(self.wall_faces)
            keep = dep.min(axis=1) > 0.018
            glass = np.zeros(image.shape[:2], np.uint8)
            for poly in polygons[keep]:
                cv2.fillConvexPoly(glass, poly, 255, cv2.LINE_8)
            lift = (18, 37, 45) if stage == "map" else (10, 21, 27)
            cv2.add(image, lift + (0,), dst=image, mask=glass)
        self._point_walls(image, cam, wall_strength, tick)
        current3 = np.array([*subject, 0], np.float32) if current is not None else None
        if current3 is not None:
            if stage in ("scan", "map", "route"):
                self._scan(
                    image,
                    cam,
                    current3,
                    tick,
                    {"scan": 1, "map": 0.45, "route": 0.20}[stage],
                )
            if stage == "robot":
                self._scan(image, cam, current3, tick, 0.20)
        if stage == "route" or (stage == "map" and current is None and len(trail)):
            self._path(image, cam, trail, reference)
        if stage in ("field", "route"):
            goal = self.goal
            if goal is None and reference is not None and len(reference):
                goal = reference[-1]
            if goal is not None:
                center = np.asarray(goal) / self.scale
                target_uv, dep = cam.project([[center[0], center[1], 0.014]])
                if stage == "field" and dep[0] > 0.02:
                    self.annotation = (target_uv[0], "终点 · 0 步")
                for r, color in ((0.013, TRACK), (0.020, (166, 133, 89))):
                    angles = np.linspace(0, TAU, 40)
                    self._line(
                        image,
                        cam,
                        as3(center + r * np.c_[np.cos(angles), np.sin(angles)], 0.009),
                        color,
                        self.pen,
                        True,
                    )
        if current3 is not None and stage != "field":
            self.robot.draw(image, cam, current3, heading, bh, tick)
        small = cv2.resize(image, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        light = np.maximum(small.astype(np.int16) - 54, 0).astype(np.uint8)
        light = cv2.GaussianBlur(light, (0, 0), 2.1)
        glow = cv2.resize(light, self.size, interpolation=cv2.INTER_LINEAR)
        image = cv2.addWeighted(image, 1.0, glow, 0.50, 0)
        image = cv2.multiply(
            image, self.falloff[:, :, None].repeat(3, axis=2), dtype=cv2.CV_8U
        )
        return image
