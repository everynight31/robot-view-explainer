"""Story-mode explainer: 看见 → 过滤 → 地图 → 规划 → 执行.

Paced like a short-video breakdown: one caption per beat, one visible change per
caption. Map, trajectory, wavefront and timing come from the input recording; the
lidar returns, filtering classes, speed profile, wheel split and serial frame are
computed from that map with stated illustrative parameters.
"""

from __future__ import annotations

import math
import struct
from bisect import bisect_right
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from cinematic_film import choose_font, pose_at
from cinematic_map import MapLayers
from cinematic_scene import AA, TAU, Camera, Scene, as3, ease, rgb
from PIL import Image, ImageDraw, ImageFont, ImageOps

COLORS = {
    "W": (242, 248, 250),
    "Y": (255, 212, 90),
    "C": (108, 226, 255),
    "R": (255, 96, 96),
    "G": (118, 236, 148),
    "P": (212, 128, 255),
    "B": (104, 168, 255),
    "O": (255, 152, 72),
    "M": (148, 172, 186),
}
CHAPTERS = (("看见", "SEE"), ("过滤", "FILTER"), ("地图", "MAP"), ("规划", "PLAN"), ("执行", "DRIVE"))
LETHAL = (255, 132, 66)
INSCRIBED = (176, 70, 204)
INFLATE = (52, 120, 232)
CLOUD = np.float32([214, 236, 246])
LAYERS = 16
BEAMS = 360
C_LIGHT = 299_792_458.0


def seg(*parts):
    return tuple((p, "W") if isinstance(p, str) else p for p in parts)


# chapter, beat key, relative length, caption builder
BEATS = (
    (0, "eye", 2.4, lambda c: seg("这是车的", ("眼睛", "Y"))),
    (0, "pulse", 2.3, lambda c: seg("打出一束", ("激光", "R"))),
    (0, "bounce", 2.5, lambda c: seg("撞到墙，", ("弹回来", "Y"))),
    (0, "points", 2.3, lambda c: seg("每次都打在", ("不同的地方", "C"))),
    (0, "fast", 2.3, lambda c: seg("转一圈，", (f"{c.rev_points:,} 个点", "Y"))),
    (0, "cloud", 2.8, lambda c: seg("场地就这么", ("扫出来了", "C"))),
    (1, "ground", 2.4, lambda c: seg(("地面", "R"), "？不要")),
    (1, "self", 2.5, lambda c: seg("自己的", ("车身", "Y"), "？也不要")),
    (1, "noise", 2.4, lambda c: seg("飘着的", ("噪点", "R"), "，删掉")),
    (1, "real", 2.4, lambda c: seg("剩下的，才是", ("真障碍", "C"))),
    (
        2,
        "voxel",
        2.6,
        lambda c: seg("压成", (f"{c.cell_cm} 厘米", "Y"), "的小方块")
        if c.cell_cm
        else seg("压成", ("小方块", "Y")),
    ),
    (2, "squash", 2.4, lambda c: seg(f"{LAYERS} 层，", ("压成 1 层", "Y"))),
    (2, "stack", 2.6, lambda c: seg("再叠上原片里的", ("静态地图", "C"))),
    (2, "inflate", 2.4, lambda c: seg("障碍外面，", ("再胖一圈", "P"))),
    (2, "merge", 2.1, lambda c: seg("合成", ("一张地图", "C"))),
    (
        2,
        "colors",
        2.8,
        lambda c: seg(("红的", "O"), "撞，", ("紫的", "P"), "蹭，", ("蓝的", "B"), "绕"),
    ),
    (3, "wave", 2.6, lambda c: seg("从", ("终点", "Y"), "往回算")),
    (3, "mountain", 2.3, lambda c: seg("离得越远，", ("山越高", "C"))),
    (3, "ball", 2.6, lambda c: seg("放个小球，", ("滚下山", "Y"))),
    (3, "road", 2.2, lambda c: seg("滚过的地方，", ("就是路", "G"))),
    (3, "round", 2.9, lambda c: seg("拐角", ("磨圆", "Y"), "，再试一遍", ("会不会撞", "R"))),
    (3, "speed", 2.9, lambda c: seg("直道冲，弯道收，", ("终点前刹车", "Y"))),
    (3, "follow", 3.4, lambda c: seg("原片里，它", ("实际这样走", "C"))),
    (4, "inside", 2.2, lambda c: seg("停一下，", ("看看车里", "C"))),
    (4, "command", 2.4, lambda c: seg("大脑说：", ("往这边走", "Y"))),
    (4, "bytes", 2.7, lambda c: seg("翻译成", (f"{c.packet_len} 个字节", "Y"))),
    (4, "wheels", 2.7, lambda c: seg("分给", (f"{c.wheel_count} 个电机", "C"), "，各推一把")),
    (4, "loop", 2.4, lambda c: seg("每秒", (f"{c.control_hz} 次", "Y"), "，一直这样")),
    (4, "arrive", 2.7, lambda c: seg("一路，走到", ("终点", "G"))),
)

NOTES = {
    "eye": "示意底盘 · 激光雷达在顶部",
    "pulse": "按提取的地图模拟单束回波",
    "bounce": "飞行时间 = 2 × 距离 ÷ 光速",
    "points": "模拟单线扫描 · 每束一个回波点",
    "fast": f"模拟 {LAYERS} 线雷达 · {BEAMS} 束/圈",
    "cloud": "沿原片轨迹多处重演扫描",
    "ground": "低于地面阈值的点",
    "self": "车身半径内的点",
    "noise": "邻域内孤立的点",
    "real": "过滤后保留的墙面回波",
    "squash": "按高度投影到同一栅格",
    "stack": "静态层取自原片地图",
    "inflate": "按栅格净空计算的膨胀带",
    "colors": "红：障碍 · 紫：车身内切 · 蓝：膨胀",
    "wave": "从终点按四邻域扩散步数",
    "mountain": "高度 = 到终点的步数",
    "ball": "沿步数下降最快的方向",
    "round": "Chaikin 平滑 · 车身半径碰撞检查",
    "speed": "示意速度曲线 · 曲率与加速度限幅",
    "follow": "原片轨迹 · 速度由相邻采样计算",
    "inside": "示意底盘",
    "command": "由原片轨迹推算的速度指令",
    "bytes": "示意串口帧 · 小端 int16",
    "loop": "示意控制频率",
    "arrive": "原片观测路线",
}


@dataclass
class Ctx:
    cell_cm: int | None
    rev_points: int
    packet_len: int
    wheel_count: int
    control_hz: int


def chaikin(points, rounds):
    p = np.asarray(points, np.float32)
    for _ in range(rounds):
        if len(p) < 3:
            break
        q = np.empty((2 * (len(p) - 1), 2), np.float32)
        q[0::2] = 0.75 * p[:-1] + 0.25 * p[1:]
        q[1::2] = 0.25 * p[:-1] + 0.75 * p[1:]
        p = np.vstack([p[:1], q, p[-1:]])
    return p


def resample(points, step):
    p = np.asarray(points, np.float32)
    seg_len = np.linalg.norm(np.diff(p, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg_len)])
    if s[-1] <= 0:
        return p[:1], np.zeros(1)
    n = max(2, int(s[-1] / step) + 1)
    t = np.linspace(0, s[-1], n)
    return np.c_[np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])].astype(np.float32), t


def along(path, s_cum, u):
    s = u * s_cum[-1]
    i = min(len(path) - 2, max(0, int(np.searchsorted(s_cum, s, side="right") - 1)))
    f = (s - s_cum[i]) / max(1e-9, s_cum[i + 1] - s_cum[i])
    return path[i] + (path[i + 1] - path[i]) * min(1.0, max(0.0, f)), i


def wrap(a):
    return (a + math.pi) % TAU - math.pi


class World:
    """3D content for each beat. Coordinates follow Scene: ROI px / scene.scale."""

    def __init__(self, walls, points, times, size, m_per_px, drive, control_hz):
        self.size = tuple(map(int, size))
        self.walls = np.asarray(walls, bool)
        self.times = list(times)
        self.points = list(points)
        valid = [i for i, p in enumerate(points) if p is not None]
        self.valid = valid
        self.start = np.float32(points[valid[0]])
        self.goal = np.float32(points[valid[-1]])
        self.model = MapLayers(walls, goal=tuple(self.goal))
        self.scene = Scene(walls, self.model, size=size)
        sc = self.scene
        self.S = sc.scale
        self.bh = sc.body_scale
        self.WH = min(sc.wh) * 0.105
        self.LZ = self.bh * 2.07
        self.nominal_scale = m_per_px is None
        h, w = self.walls.shape
        self.m_per_px = m_per_px if m_per_px else 10.0 / w
        self.drive = drive
        self.control_hz = int(control_hz)
        self.pen = max(1, round(self.size[0] / 520))
        self._robot_layer = None
        self._build_cloud()
        self._build_textures()
        self._build_plan()
        self._build_motion()
        self._recolor_field()
        ow, oh = self.size
        yy, xx = np.ogrid[-1 : 1 : complex(0, oh), -1 : 1 : complex(0, ow)]
        self.falloff = (1 - 0.30 * np.minimum(1, (xx * xx + yy * yy) * 0.7)).astype(np.float32)

    # ------------------------------------------------------------------ build
    def _build_cloud(self):
        rng = np.random.default_rng(2207)
        h, w = self.walls.shape
        k = min(9, len(self.valid))
        self.k_poses = k
        picks = [self.valid[round(i * (len(self.valid) - 1) / max(1, k - 1))] for i in range(k)]
        angles = np.deg2rad(np.linspace(-15, 15, LAYERS))
        xyz, cls, order, pose_id = [], [], [], []
        self.pose0_hits = None
        hit_cells = set()
        cell = self.model.cell_size
        for pk, idx in enumerate(picks):
            p = np.asarray(self.points[idx], np.float32)
            ends, hits = self.model.rays(p, count=BEAMS, max_range=min(w, h) * 0.62)
            if len(ends) != BEAMS:
                continue
            if self.pose0_hits is None:
                self.pose0_hits = (p, ends, hits)
            d_px = np.linalg.norm(ends - p, axis=1)
            dirs = (ends - p) / np.maximum(d_px[:, None], 1e-6)
            for i in range(BEAMS):
                d = d_px[i] / self.S
                for j, a in enumerate(angles):
                    z = self.LZ + d * math.tan(a)
                    ordv = pk + (i + j / LAYERS) / BEAMS
                    if hits[i] and 0 <= z <= self.WH:
                        e = ends[i] / self.S + rng.normal(0, 0.0012, 2)
                        xyz.append((e[0], e[1], z + rng.normal(0, 0.0015)))
                        cls.append(0)
                    elif z < 0 or (not hits[i] and a < 0):
                        r = self.LZ / math.tan(-a) if a < 0 else 0
                        if a < 0 and r < d:
                            g = p / self.S + dirs[i] * r + rng.normal(0, 0.001, 2)
                            xyz.append((g[0], g[1], abs(rng.normal(0, 0.0008))))
                            cls.append(1)
                        else:
                            continue
                    else:
                        continue
                    order.append(ordv)
                    pose_id.append(pk)
                if hits[i]:
                    hit_cells.add((int(ends[i][1] // cell), int(ends[i][0] // cell)))
        # Returns from the robot's own frame and posts near the first pose.
        n_self = 420
        ang = rng.uniform(0, TAU, n_self)
        rad = self.bh * rng.uniform(0.75, 1.15, n_self)
        s0 = self.start / self.S
        for a, r in zip(ang, rad):
            xyz.append((s0[0] + r * math.cos(a), s0[1] + r * math.sin(a), rng.uniform(0.25, 1.75) * self.bh))
            cls.append(2)
            order.append(rng.uniform(0, 0.4))
            pose_id.append(0)
        # Isolated floaters in open space.
        free = np.argwhere(~self.model.blocked & (self.model.clearance > cell * 1.5))
        if len(free):
            for r_, c_ in free[rng.choice(len(free), min(520, len(free)), replace=True)]:
                q = (np.array([c_, r_]) + rng.random(2)) * cell / self.S
                xyz.append((q[0], q[1], rng.uniform(0.15, 1.25) * self.WH))
                cls.append(3)
                order.append(rng.uniform(0, k))
                pose_id.append(0)
        self.cloud = np.asarray(xyz, np.float32)
        self.cls = np.asarray(cls, np.int8)
        self.order = np.asarray(order, np.float32) / max(1, k)
        self.pose_id = np.asarray(pose_id, np.int16)
        self.spark = rng.random(len(self.cloud)).astype(np.float32)
        self.counts = {c: int((self.cls == c).sum()) for c in range(4)}
        self.rev_points = BEAMS * LAYERS
        obs = np.zeros_like(self.model.blocked)
        for r_, c_ in hit_cells:
            if 0 <= r_ < obs.shape[0] and 0 <= c_ < obs.shape[1]:
                obs[r_, c_] = True
        self.obstacle_cells = obs & self.model.blocked | (cv2.dilate(obs.astype(np.uint8), np.ones((2, 2), np.uint8)).astype(bool) & self.model.blocked)

    def _build_textures(self):
        m = self.model
        rows, cols = m.blocked.shape
        k = max(4, int(math.ceil(1100 / max(rows, cols))))
        self.tk = k
        H, W = rows * k, cols * k
        self.tex_shape = (W, H)

        def cubes(mask, color, edge, inset=1):
            rgb_ = np.zeros((H, W, 3), np.uint8)
            a = np.zeros((H, W), np.float32)
            for r_, c_ in zip(*np.nonzero(mask)):
                y0, x0 = r_ * k + inset, c_ * k + inset
                rgb_[y0 : (r_ + 1) * k - inset, x0 : (c_ + 1) * k - inset] = color
                a[y0 : (r_ + 1) * k - inset, x0 : (c_ + 1) * k - inset] = 1
                cv2.rectangle(rgb_, (x0, y0), ((c_ + 1) * k - inset - 1, (r_ + 1) * k - inset - 1), edge, 1)
            return rgb_, a

        rng = np.random.default_rng(5)
        self.voxel_tex = []
        for j in range(LAYERS):
            drop = rng.random(m.blocked.shape) > (0.10 + 0.05 * abs(j - LAYERS / 2) / LAYERS)
            self.voxel_tex.append(cubes(self.obstacle_cells & drop, (226, 240, 246), (120, 190, 214)))
        self.obstacle_tex = cubes(self.obstacle_cells, (120, 222, 250), (40, 120, 150))
        static = cv2.resize(self.walls.astype(np.uint8) * 255, (W, H), interpolation=cv2.INTER_AREA)
        srgb = np.zeros((H, W, 3), np.uint8)
        srgb[:] = (226, 232, 238)
        self.static_tex = (srgb, static.astype(np.float32) / 255 * 0.95)
        self.inscribed = min(m.inflation_px * 0.55, self.bh * 1.1 * self.S)

    def cost_tex(self, grow=1.0, with_walls=True, bands=True):
        m = self.model
        k = self.tk
        c = m.clearance
        infl = m.inflation_px * grow
        rows, cols = c.shape
        col = np.zeros((rows, cols, 3), np.float32)
        a = np.zeros((rows, cols), np.float32)
        if bands:
            inner = (~m.blocked) & (c <= min(self.inscribed, infl))
            outer = (~m.blocked) & (c <= infl) & ~inner
            col[outer] = INFLATE
            a[outer] = (0.55 + 0.4 * (1 - c[outer] / max(infl, 1e-6)))
            col[inner] = INSCRIBED
            a[inner] = 0.95
        if with_walls:
            col[m.blocked] = LETHAL
            a[m.blocked] = 1
        big = cv2.resize(col, self.tex_shape, interpolation=cv2.INTER_NEAREST)
        ba = cv2.resize(a, self.tex_shape, interpolation=cv2.INTER_NEAREST)
        # thin cell seams like the reference's tiled look
        big[::k] *= 0.82
        big[:, ::k] *= 0.82
        return big.astype(np.uint8), ba

    def _build_plan(self):
        m = self.model
        cell = m.cell_size
        cost = m.cost
        rows, cols = cost.shape
        sx, sy = (int(v // cell) for v in self.start)
        self.plan_ok = 0 <= sy < rows and 0 <= sx < cols and cost[sy, sx] > 0
        raw = []
        if self.plan_ok:
            x, y = sx, sy
            raw.append((x, y))
            guard = 0
            while cost[y, x] > 0 and guard < rows * cols:
                guard += 1
                best = None
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                    nx, ny = x + dx, y + dy
                    if not (0 <= nx < cols and 0 <= ny < rows) or cost[ny, nx] < 0:
                        continue
                    if dx and dy and (cost[y, nx] < 0 or cost[ny, x] < 0):
                        continue
                    key = (cost[ny, nx] + (0.4 if dx and dy else 0), -m.clearance[ny, nx])
                    if cost[ny, nx] < cost[y, x] and (best is None or key < best[0]):
                        best = (key, nx, ny)
                if best is None:
                    break
                x, y = best[1], best[2]
                raw.append((x, y))
        if len(raw) < 2:
            raw_px = np.float32([self.start, self.goal])
        else:
            raw_px = (np.float32(raw) + 0.5) * cell
            raw_px[0] = self.start
            raw_px[-1] = self.goal
        self.raw_path = raw_px
        simple = cv2.approxPolyDP(raw_px.reshape(-1, 1, 2), max(1.0, cell * 0.9), False).reshape(-1, 2)
        self.simple_path = simple.astype(np.float32)
        smooth = self.simple_path
        for rounds in (4, 3, 2, 1, 0):
            cand = chaikin(self.simple_path, rounds)
            dense, _ = resample(cand, 1.0)
            ok = True
            for q in dense:
                c_ = int(q[0] // cell), int(q[1] // cell)
                if 0 <= c_[1] < rows and 0 <= c_[0] < cols and m.blocked[c_[1], c_[0]]:
                    ok = False
                    break
            if ok:
                smooth = cand
                break
        self.smooth_path, self.smooth_s = resample(smooth, max(1.0, cell * 0.5))
        self.raw_dense, self.raw_s = resample(self.raw_path, max(1.0, cell * 0.5))
        # Corner angles of the simplified path.
        self.corners = []
        p = self.simple_path
        for i in range(1, len(p) - 1):
            a1 = math.atan2(*(p[i] - p[i - 1])[::-1])
            a2 = math.atan2(*(p[i + 1] - p[i])[::-1])
            turn = abs(math.degrees(wrap(a2 - a1)))
            if turn > 8:
                self.corners.append((p[i], a1, a2, turn))
        # Speed profile on the smoothed path.
        P = self.smooth_path
        ds = np.maximum(np.diff(self.smooth_s), 1e-6) * self.m_per_px
        head = np.arctan2(np.diff(P[:, 1]), np.diff(P[:, 0]))
        kappa = np.zeros(len(P))
        if len(head) > 1:
            dh = np.abs(wrap(np.diff(head)))
            kappa[1:-1] = dh / np.maximum((ds[:-1] + ds[1:]) / 2, 1e-6)
            kappa = np.convolve(kappa, np.ones(5) / 5, mode="same")
        obs_speed = getattr(self, "obs_mean_speed", None)
        self.vmax = 1.2
        a_lat, a_lin = 0.9, 0.8
        v = np.minimum(self.vmax, np.sqrt(a_lat / np.maximum(kappa, 1e-6)))
        v[0] = v[-1] = 0
        for i in range(1, len(v)):
            v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2 * a_lin * ds[i - 1]))
        for i in range(len(v) - 2, -1, -1):
            v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * a_lin * ds[i]))
        self.speed = v
        self.speed_s = self.smooth_s * self.m_per_px
        dt = 2 * ds / np.maximum(v[:-1] + v[1:], 1e-3)
        self.plan_time = float(np.sum(dt))

    def _build_motion(self):
        t = np.asarray(self.times, np.float64)
        sp = np.full(len(t), np.nan)
        pts = self.points
        for i in range(len(t)):
            a, b = max(0, i - 2), min(len(t) - 1, i + 2)
            if pts[a] is None or pts[b] is None or t[b] <= t[a]:
                continue
            sp[i] = math.dist(pts[a], pts[b]) * self.m_per_px / (t[b] - t[a])
        self.obs_speed = sp
        good = sp[np.isfinite(sp)]
        self.obs_mean = float(np.mean(good)) if len(good) else 0.0
        self.obs_max = float(np.max(good)) if len(good) else 0.0
        # Pick a mid-route instant with motion and some turning for the drive chapter.
        best, best_i = -1, self.valid[len(self.valid) // 2]
        n = len(self.valid)
        for i in self.valid[n // 5 : max(n // 5 + 1, 4 * n // 5)]:
            if not np.isfinite(sp[i]) or i < 2 or i + 2 >= len(pts):
                continue
            if any(pts[j] is None for j in (i - 2, i, i + 2)):
                continue
            h1 = math.atan2(pts[i][1] - pts[i - 2][1], pts[i][0] - pts[i - 2][0])
            h2 = math.atan2(pts[i + 2][1] - pts[i][1], pts[i + 2][0] - pts[i][0])
            score = sp[i] * (1 + 3 * abs(wrap(h2 - h1)))
            if score > best:
                best, best_i = score, i
        i = best_i
        a, b = max(0, i - 2), min(len(pts) - 1, i + 2)
        self.exec_index = i
        p_prev, p_next = pts[a] or pts[i], pts[b] or pts[i]
        h1 = math.atan2(pts[i][1] - p_prev[1], pts[i][0] - p_prev[0])
        h2 = math.atan2(p_next[1] - pts[i][1], p_next[0] - pts[i][0])
        dt = max(1e-3, (t[b] - t[a]) / 2)
        self.exec_heading = (h1 + h2) / 2 if abs(wrap(h2 - h1)) < math.pi / 2 else h2
        vx = float(sp[i]) if np.isfinite(sp[i]) else self.obs_mean
        wz = -wrap(h2 - h1) / dt  # image y points down; counter-clockwise positive
        self.cmd = (round(vx, 3), 0.0, round(wz, 3))
        r, lx, ly, track = 0.05, 0.20, 0.20, 0.36
        if self.drive == "mecanum":
            names = ("左前", "右前", "左后", "右后")
            wv = [
                (vx - 0 - (lx + ly) * wz) / r,
                (vx + 0 + (lx + ly) * wz) / r,
                (vx + 0 - (lx + ly) * wz) / r,
                (vx - 0 + (lx + ly) * wz) / r,
            ]
        else:
            names = ("左轮", "右轮")
            wv = [(vx - wz * track / 2) / r, (vx + wz * track / 2) / r]
        self.wheel_names = names
        self.wheel_rpm = [int(round(x * 60 / TAU)) for x in wv]
        payload = struct.pack(
            "<hhh" + "h" * len(wv),
            int(vx * 1000),
            0,
            int(wz * 1000),
            *[max(-32768, min(32767, x)) for x in self.wheel_rpm],
        )
        frame = bytes([0xA5, 0x5A, len(payload) + 1, 0x01]) + payload
        frame += bytes([sum(frame) & 0xFF])
        self.packet = frame
        groups = ["hdr"] * 4 + ["vx"] * 2 + ["vy"] * 2 + ["wz"] * 2 + ["whl"] * (2 * len(wv)) + ["crc"]
        self.packet_groups = groups

    def _recolor_field(self):
        sc = self.scene
        lut = np.float32([[150, 236, 246], [86, 200, 236], [58, 150, 226], [72, 108, 210], [118, 86, 200]])
        cols = []
        for lv in sc.field_level:
            t = float(lv) * (len(lut) - 1)
            i = min(len(lut) - 2, int(t))
            cols.append(rgb(lut[i] * (1 - (t - i)) + lut[i + 1] * (t - i)))
        sc.field_colors = cols
        m = self.model
        self.wall_blocks = []
        self.wall_block_colors = []
        u = sc.unit
        hgt = self.WH * 0.42
        rows, cols_ = m.blocked.shape
        for y, x in zip(*np.nonzero(m.blocked)):
            a, b = x * u, y * u
            e, f = min(a + u, sc.wh[0]), min(b + u, sc.wh[1])
            corners = [[a, b], [e, b], [e, f], [a, f]]
            self.wall_blocks.append(as3(corners, hgt))
            self.wall_block_colors.append(LETHAL)
            for i, (dy, dx) in enumerate(((-1, 0), (0, 1), (1, 0), (0, -1))):
                yy, xx = y + dy, x + dx
                if 0 <= yy < rows and 0 <= xx < cols_ and m.blocked[yy, xx]:
                    continue
                a0, a1 = corners[i], corners[(i + 1) % 4]
                self.wall_blocks.append(as3([a0, a1, a1, a0], [0, 0, hgt, hgt]))
                self.wall_block_colors.append(rgb(np.array(LETHAL) * (0.62 if i % 2 else 0.78)))
        self.wall_blocks = np.asarray(self.wall_blocks, np.float32)

    # ------------------------------------------------------------- primitives
    def cam(self, target, az, elev, span):
        return Camera(self.size, target, az, elev, span)

    def project_f(self, cam, xyz):
        p = (np.asarray(xyz, np.float32) - cam.eye) @ cam.rotation
        d = p[..., 2]
        return cam.center + p[..., :2] * (cam.focal / np.maximum(d[..., None], 1e-4)), d

    def floor(self, cam, dim=1.0):
        sc = self.scene
        p = (sc.floor_corners - cam.eye) @ cam.rotation
        if np.any(p[:, 2] <= 1e-4):
            img = np.zeros((self.size[1], self.size[0], 3), np.uint8)
            img[:] = (4, 8, 14)
            return img
        uv = cam.center + p[:, :2] * cam.focal / p[:, 2:]
        H = cv2.getPerspectiveTransform(sc.texture_xy, uv.astype(np.float32))
        img = cv2.warpPerspective(sc.floor_tex, H, self.size, borderValue=(4, 8, 14))
        # Hide the far half-plane beyond the horizon.
        f = cam.rotation[:, 2]
        if f[2] < -1e-3:
            elev = math.asin(min(1, -f[2]))
            horizon = cam.center[1] - cam.focal * math.tan(elev)
            if horizon > 0:
                img[: min(int(horizon) + 1, self.size[1])] = (4, 8, 14)
        if dim < 1:
            img = (img * dim).astype(np.uint8)
        return img

    def plane(self, img, cam, tex, z, opacity=1.0, additive=False):
        rgb_, a = tex
        if opacity <= 0.01:
            return
        wx, wy = self.scene.wh
        corners = as3([[0, 0], [wx, 0], [wx, wy], [0, wy]], z)
        uv, d = self.project_f(cam, corners)
        if np.any(d <= 1e-3):
            return
        W, H = self.tex_shape
        src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
        M = cv2.getPerspectiveTransform(src, uv.astype(np.float32))
        x0, y0 = np.floor(uv.min(axis=0)).astype(int)
        x1, y1 = np.ceil(uv.max(axis=0)).astype(int)
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(self.size[0], x1), min(self.size[1], y1)
        if x1 <= x0 or y1 <= y0:
            return
        T = np.float32([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]]) @ M
        wr = cv2.warpPerspective(rgb_, T, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR)
        wa = cv2.warpPerspective(a, T, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR)[..., None] * opacity
        dst = img[y0:y1, x0:x1].astype(np.float32)
        if additive:
            dst += wr * wa
        else:
            dst = dst * (1 - wa) + wr * wa
        img[y0:y1, x0:x1] = np.clip(dst, 0, 255).astype(np.uint8)

    def splat(self, img, cam, xyz, colors, big=False):
        if not len(xyz):
            return
        uv, d = cam.project(xyz)
        w, h = self.size
        ok = (d > 0.01) & (uv[:, 0] >= 0) & (uv[:, 0] < w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < h - 1)
        uv, colors, d = uv[ok], colors[ok], d[ok]
        if not len(uv):
            return
        c = np.clip(colors, 0, 255).astype(np.uint8)
        x, y = uv[:, 0], uv[:, 1]
        offs = ((0, 0, 1.0), (1, 0, 0.7), (0, 1, 0.7), (1, 1, 0.4))
        if big:
            offs = offs + ((-1, 0, 0.5), (0, -1, 0.5), (2, 1, 0.25), (1, 2, 0.25))
        for dx, dy, f in offs:
            xx = np.clip(x + dx, 0, w - 1)
            yy = np.clip(y + dy, 0, h - 1)
            img[yy, xx] = np.maximum(img[yy, xx], (c * f).astype(np.uint8))

    def line3(self, img, cam, xyz, color, thick=1, closed=False):
        self.scene._line(img, cam, np.asarray(xyz, np.float32), tuple(int(v) for v in color), max(1, int(thick)), closed)

    def robot(self, img, cam, pos_px, yaw, tick, alpha=1.0):
        origin = np.float32([pos_px[0] / self.S, pos_px[1] / self.S, 0])
        if alpha >= 0.99:
            self.scene.robot.draw(img, cam, origin, yaw, self.bh, tick)
            return
        layer = img.copy()
        self.scene.robot.draw(layer, cam, origin, yaw, self.bh, tick)
        cv2.addWeighted(layer, alpha, img, 1 - alpha, 0, dst=img)

    def wheel_world(self, pos_px, yaw):
        co, si = math.cos(yaw), math.sin(yaw)
        out = []
        if self.drive == "mecanum":
            local = ((0.66, -0.80), (0.66, 0.80), (-0.66, -0.80), (-0.66, 0.80))
        else:
            local = ((0.0, -0.80), (0.0, 0.80))
        for lx, ly in local:
            x = lx * co - ly * si
            y = lx * si + ly * co
            out.append(np.float32([pos_px[0] / self.S + x * self.bh, pos_px[1] / self.S + y * self.bh, 0.32 * self.bh]))
        return out

    def ring(self, center_xy, r, z, n=48):
        a = np.linspace(0, TAU, n)
        return as3(np.asarray(center_xy)[None, :] + r * np.c_[np.cos(a), np.sin(a)], z)

    def post(self, img):
        small = cv2.resize(img, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        light = np.maximum(small.astype(np.int16) - 60, 0).astype(np.uint8)
        light = cv2.GaussianBlur(light, (0, 0), 2.4)
        glow = cv2.resize(light, self.size, interpolation=cv2.INTER_LINEAR)
        img = cv2.addWeighted(img, 1.0, glow, 0.62, 0)
        return cv2.multiply(img, self.falloff[:, :, None].repeat(3, axis=2), dtype=cv2.CV_8U)

    def heading_at(self, i):
        pts = self.points
        for j in range(i, min(len(pts) - 1, i + 8)):
            if pts[j] is not None and pts[j + 1] is not None and math.dist(pts[j], pts[j + 1]) > 0.8:
                return math.atan2(pts[j + 1][1] - pts[j][1], pts[j + 1][0] - pts[j][0])
        for j in range(i, 0, -1):
            if pts[j] is not None and pts[j - 1] is not None and math.dist(pts[j], pts[j - 1]) > 0.8:
                return math.atan2(pts[j][1] - pts[j - 1][1], pts[j][0] - pts[j - 1][0])
        return 0.0

    # ------------------------------------------------------------------ shots
    def render(self, key, u, t, local_t):
        """Return (RGB uint8 image, hud dict)."""
        hud = {"counters": [], "notes": [], "card": None, "legend": None}
        e = ease(u)
        sc = self.scene
        bh = self.bh
        s_px = self.start
        s0 = s_px / self.S
        yaw0 = self.heading_at(self.valid[0])
        center = sc.center
        cw = self.cloud
        cls = self.cls
        ann = hud["notes"]

        def cloud_colors(mask, tint=None, factor=1.0):
            base = CLOUD * (0.62 + 0.5 * self.spark[mask])[:, None] * factor
            zz = np.clip(cw[mask, 2] / self.WH, 0, 1)
            base = base * (0.75 + 0.25 * zz)[:, None]
            if tint is not None:
                base = base * 0.25 + np.float32(tint) * 0.85
            return base

        def lidar_top():
            return np.float32([s0[0] + 0.27 * bh * math.cos(yaw0), s0[1] + 0.27 * bh * math.sin(yaw0), self.LZ])

        if key in ("eye", "pulse", "bounce", "points", "fast"):
            if key == "eye":
                cam = self.cam([*s0, bh * 1.25], yaw0 - 1.15 + 0.55 * e, 0.20 + 0.10 * e, bh * (3.6 - 0.9 * e))
            elif key in ("pulse", "bounce"):
                kk = 0.0 if key == "pulse" else 1.0
                cam = self.cam([*s0, bh * 1.3], yaw0 - 0.55 + 0.25 * (kk + e) / 2, 0.30, bh * (5.4 + 1.6 * (kk + e) / 2))
            elif key == "points":
                cam = self.cam([*s0, bh * 0.8], yaw0 - 0.3 + 0.5 * e, 0.42 + 0.12 * e, bh * (7.5 + 5 * e))
            else:
                cam = self.cam([*s0, bh * 0.6], yaw0 + 0.2 + 0.9 * e, 0.55 + 0.1 * e, bh * (12.5 + 6 * e))
            img = self.floor(cam, 0.8)
            p0, ends, hits = self.pose0_hits
            lt = lidar_top()
            d_px = np.linalg.norm(ends - p0, axis=1)
            if key in ("pulse", "bounce"):
                # Choose a forward-ish beam with a mid-range wall hit.
                fwd = (np.arange(BEAMS) * TAU / BEAMS - yaw0 + math.pi) % TAU - math.pi
                score = np.where(hits, np.abs(fwd) * 2 + np.abs(d_px / self.S - bh * 4.5) / bh, 1e9)
                bi = int(np.argmin(score))
                hit3 = np.float32([ends[bi][0] / self.S, ends[bi][1] / self.S, self.LZ])
                frac = e if key == "pulse" else 1 - e
                dot = lt + (hit3 - lt) * frac
                beam_end = dot if key == "pulse" else hit3
                self.line3(img, cam, [lt, beam_end], (255, 120, 140), self.pen * 2)
                self.line3(img, cam, [lt, beam_end], (255, 230, 236), max(1, self.pen))
                uv, d = cam.project([dot])
                if d[0] > 0.01:
                    cv2.circle(img, tuple(uv[0]), self.pen * 4, (255, 240, 244), -1, AA)
                if key == "bounce" or e > 0.97:
                    uvh, dh = cam.project([hit3])
                    if dh[0] > 0.01:
                        rr = int(self.pen * (4 + 10 * (e if key == "bounce" else 0.2)))
                        cv2.circle(img, tuple(uvh[0]), rr, (255, 150, 170), self.pen, AA)
                        ann.append((uvh[0], "墙", "R"))
                range_m = d_px[bi] * self.m_per_px
                tof = 2 * range_m / C_LIGHT * 1e9
                prog = e * 0.5 if key == "pulse" else 0.5 + e * 0.5
                hud["card"] = ("tof", tof, prog)
                hud["counters"] = [(range_m, "{:.2f} m", "距离", "W"), (tof * 0.5 * e, "{:.1f} ns", "飞行时间", "Y")]
                if key == "bounce":
                    hud["counters"][1] = (tof * (e if e < 1 else 1), "{:.1f} ns", "来回用时", "Y")
            elif key in ("points", "fast"):
                if key == "points":
                    n_vis = int(BEAMS * min(1.0, 0.04 + 0.96 * e))
                    head = n_vis
                    mask = (self.pose_id == 0) & (cls == 0) & (self.order * self.k_poses < 1)
                    beam_idx = (self.order[mask] * self.k_poses * BEAMS).astype(int)
                    sel = np.flatnonzero(mask)[beam_idx < n_vis]
                    # single line: only the layer closest to the lidar height
                    sel = sel[np.abs(cw[sel, 2] - self.LZ) < self.WH * 0.12]
                    self.splat(img, cam, cw[sel], cloud_colors(sel), big=True)
                    a = head * TAU / BEAMS
                    tip = ends[min(BEAMS - 1, head)]
                    self.line3(img, cam, [lt, [tip[0] / self.S, tip[1] / self.S, self.LZ]], (255, 120, 140), self.pen * 2)
                    hud["counters"] = [(n_vis / BEAMS / 10.0, "{:.4f} s", "扫描时间", "W"), (n_vis, "{:,.0f}", "激光束", "Y")]
                else:
                    spin = local_t * 9
                    mask = (self.pose_id == 0) & (cls <= 1)
                    sel = np.flatnonzero(mask)
                    sel = sel[self.spark[sel] < 0.25 + 0.75 * e]
                    self.splat(img, cam, cw[sel], cloud_colors(sel))
                    for k_ in range(28):
                        ang = spin + k_ * TAU / 28
                        bi = int((ang % TAU) / TAU * BEAMS) % BEAMS
                        tip = ends[bi]
                        for zz in (-0.14, 0.0, 0.14):
                            q = [tip[0] / self.S, tip[1] / self.S, max(0, self.LZ + (d_px[bi] / self.S) * zz)]
                            self.line3(img, cam, [lt, q], (150, 70, 90), 1)
                    hud["counters"] = [(0.1 * e + 0.0001, "{:.4f} s", "扫描时间", "W"), (self.rev_points * (0.2 + 0.8 * e), "{:,.0f}", "激光点", "Y")]
            alpha = 1.0 if key == "eye" else 0.85
            self.robot(img, cam, s_px, yaw0, t, alpha)
            if key == "eye":
                uv, d = cam.project([lt])
                if d[0] > 0.01:
                    pulse = 0.5 + 0.5 * math.sin(local_t * 6)
                    cv2.circle(img, tuple(uv[0]), int(self.pen * (10 + 6 * pulse)), (255, 214, 120), self.pen, AA)
                    ann.append((uv[0], "激光雷达", "Y"))
            return img, hud

        if key in ("cloud", "ground", "self", "noise", "real"):
            if key == "cloud":
                cam = self.cam([*(s0 * (1 - e) + center * e), bh * 0.5], yaw0 + 1.0 + 0.7 * e, 0.55 + 0.25 * e, bh * 14 + (1.15 - bh * 14) * e)
            elif key == "self":
                cam = self.cam([*s0, bh * 1.0], yaw0 + 2.3 + 0.4 * e, 0.42, bh * (8 - 2 * e))
            else:
                base = {"ground": 0, "noise": 1, "real": 2}[key]
                az = 1.7 + 0.45 * (base + e)
                cam = self.cam([*center, 0.0], az, 0.62 - 0.06 * base, 1.05 - 0.05 * base)
            img = self.floor(cam, 0.55)
            if key == "cloud":
                vis = self.order <= 0.08 + 0.95 * e
                sel = np.flatnonzero(vis & (cls != 2))
                self.splat(img, cam, cw[sel], cloud_colors(sel))
                hud["counters"] = [(len(sel), "{:,.0f}", "点云", "W"), (self.k_poses * e, "{:.0f}", "扫描位置", "C")]
                self.robot(img, cam, s_px, yaw0, t, 0.8)
                return img, hud
            total = len(cw)
            removed = 0
            keep = np.ones(total, bool)
            flash = 0.5 + 0.5 * math.sin(local_t * 10)
            stages = ["ground", "self", "noise"]
            cur = stages.index(key) if key in stages else 3
            for si, name in enumerate(stages):
                cmask = cls == (si + 1)
                if si < cur:
                    keep &= ~cmask
                    removed += int(cmask.sum())
                elif si == cur:
                    fade = max(0.0, (e - 0.45) / 0.55)
                    if fade >= 0.999:
                        keep &= ~cmask
                    gone = int(cmask.sum() * fade)
                    removed += gone
                    sel = np.flatnonzero(cmask)
                    sel = sel[self.spark[sel] >= fade]
                    keep &= ~cmask
                    col = cloud_colors(sel, (255, 70, 70), 0.7 + 0.5 * flash)
                    xyz = cw[sel].copy()
                    if name == "ground":
                        xyz[:, 2] -= fade * 0.02
                    self.splat(img, cam, xyz, col, big=True)
            sel = np.flatnonzero(keep)
            fac = 1.0 + (0.35 * e if key == "real" else 0)
            col = cloud_colors(sel, (120, 230, 255) if key == "real" else None, fac)
            self.splat(img, cam, cw[sel], col)
            if key in ("self",):
                r = bh * 1.25
                ztop = bh * 1.95
                for k_ in range(28):
                    a = k_ * TAU / 28
                    x, y = s0[0] + r * math.cos(a), s0[1] + r * math.sin(a)
                    self.line3(img, cam, [[x, y, 0.0], [x, y, ztop]], (230, 150, 60), self.pen)
                self.line3(img, cam, self.ring(s0, r, ztop), (255, 190, 90), self.pen, True)
                self.line3(img, cam, self.ring(s0, r, 0.001), (255, 190, 90), self.pen, True)
            self.robot(img, cam, s_px, yaw0, t, 0.75)
            hud["counters"] = [(total - removed, "{:,.0f}", "剩下的点", "W"), (-removed, "{:,.0f}", "删掉的", "R")]
            return img, hud

        if key in ("voxel", "squash", "stack", "inflate", "merge"):
            orbit = {"voxel": 0, "squash": 1, "stack": 2, "inflate": 3, "merge": 4}[key]
            az = 2.2 + 0.32 * (orbit + e)
            elev = 0.66 - 0.04 * math.sin((orbit + e) * 0.9)
            if key in ('stack', 'inflate'):
                elev = 0.40 + 0.04 * e
            cam = self.cam([*center, self.WH * (2.0 if key in ('stack', 'inflate') else 0.6)], az, elev, 1.18 if key not in ('stack', 'inflate') else 1.3)
            img = self.floor(cam, 0.5)
            gap = self.WH * 1.0 / LAYERS
            if key == "voxel":
                keep = cls == 0
                sel = np.flatnonzero(keep)
                self.splat(img, cam, cw[sel], cloud_colors(sel, None, 1 - e))
                for j in range(LAYERS):
                    a = max(0.0, min(1.0, (e * 1.6 - j / LAYERS * 0.6)))
                    self.plane(img, cam, self.voxel_tex[j], j * gap * 1.35, 0.72 * a)
                hud["counters"] = [(int(self.obstacle_cells.sum() * LAYERS * e), "{:,.0f}", "小方块", "W"), (LAYERS, "{:.0f}", "层", "C")]
            elif key == "squash":
                for j in range(LAYERS):
                    z = j * gap * 1.35 * (1 - e)
                    self.plane(img, cam, self.voxel_tex[j], z, 0.72 if e < 0.95 else 0.72 * (1 - (e - 0.95) / 0.05))
                if e > 0.8:
                    self.plane(img, cam, self.obstacle_tex, 0.0005, (e - 0.8) / 0.2)
                hud["counters"] = [(LAYERS - (LAYERS - 1) * e, "{:.0f}", "层", "W"), (int(self.obstacle_cells.sum()), "{:,.0f}", "格子", "C")]
            else:
                zs = [0.0, self.WH * 2.4, self.WH * 4.8]
                if key == "merge":
                    zs = [z * (1 - e) for z in zs]
                tex_static = self.static_tex
                infl_grow = e if key == "inflate" else 1.0
                tex_infl = self.cost_tex(max(0.02, infl_grow), with_walls=False)
                vis_s = ease(e * 2) if key == "stack" else 1.0
                vis_i = 0.0 if key == "stack" else 1.0
                if key == "merge" and e > 0.75:
                    final = self.cost_tex(1.0)
                    self.plane(img, cam, final, 0.001, (e - 0.75) / 0.25)
                op = 1.0 if key != "merge" else 1 - max(0.0, (e - 0.75) / 0.25)
                self.plane(img, cam, tex_static, zs[0], 0.85 * vis_s * op)
                self.plane(img, cam, self.obstacle_tex, zs[1], 0.9 * op)
                if vis_i:
                    self.plane(img, cam, tex_infl, zs[2], 0.95 * op)
                if key != "merge":
                    wx, wy = sc.wh
                    for z, label, colk, show, fx in ((zs[0], "静态层", "W", vis_s, 0.15), (zs[1], "障碍层", "C", 1, 0.5), (zs[2], "膨胀层", "P", vis_i, 0.85)):
                        if show > 0.5:
                            uv, d = cam.project([[wx * fx, 0, z]])
                            if d[0] > 0:
                                ann.append((uv[0], label, colk))
                cells = int(self.model.inflated.sum() * (infl_grow if key == "inflate" else 1))
                hud["counters"] = [(self.model.stats["blocked_cells"], "{:,.0f}", "障碍格", "O"), (cells, "{:,.0f}", "膨胀格", "P")]
            return img, hud

        if key == "colors":
            cam = self.cam([*center, 0.0], 3.85 + 0.55 * e, 0.68 - 0.12 * e, 1.02 - 0.12 * e)
            img = self.floor(cam, 0.5)
            self.plane(img, cam, self.cost_tex(1.0, with_walls=False), 0.0008)
            sc._mesh(img, cam, self.wall_blocks, self.wall_block_colors, min(1.0, 0.2 + e * 1.6))
            hud["legend"] = True
            return img, hud

        if key in ("wave", "mountain", "ball", "road"):
            if key == "wave":
                g = self.goal / self.S
                cam = self.cam([*(g * (1 - e * 0.6) + center * e * 0.6), 0.0], 0.9 + 0.5 * e, 0.62, 0.55 + 0.6 * e)
            elif key == "mountain":
                cam = self.cam([*center, sc.z_height * 0.3], 1.4 + 0.7 * e, 0.42 - 0.08 * e, 1.05)
            elif key == "ball":
                pos, _ = along(self.raw_dense, self.raw_s, ease(u * 0.98) ** 1.5)
                tgt = pos / self.S * 0.55 + center * 0.45
                cam = self.cam([*tgt, sc.z_height * 0.35], 2.1 + 0.5 * e, 0.48, 0.82)
            else:
                cam = self.cam([*center, 0.0], 2.6 + 0.4 * e, 0.56 + 0.28 * e, 1.05 + 0.05 * e)
            img = self.floor(cam, 0.5)
            self.plane(img, cam, self.cost_tex(1.0), 0.0006, 0.85)
            frac = {"wave": 0.2 + 0.8 * e, "mountain": 1.0, "ball": 1.0, "road": 1 - e}[key]
            reached = min(1.01, 0.03 + 1.1 * e) if key == "wave" else 1.01
            if frac > 0.02:
                sc._mesh(img, cam, sc.field_vertices, sc.field_colors, frac, True, sc.field_level <= reached)
                for ln in sc.field_lines:
                    if ln[0, 2] > sc.z_height * reached + 0.0011:
                        continue
                    q = ln.copy()
                    q[:, 2] *= frac
                    self.line3(img, cam, q, (220, 250, 255), 1)
            g = self.goal / self.S
            self.line3(img, cam, [[g[0], g[1], 0], [g[0], g[1], sc.z_height * 1.5]], (255, 255, 255), self.pen * 2)
            uv, d = cam.project([[g[0], g[1], sc.z_height * 1.5]])
            if d[0] > 0:
                ann.append((uv[0], "终点", "Y"))
            if key in ("ball", "road"):
                path = self.raw_dense
                cost = self.model.cost
                cell = self.model.cell_size

                def hz(p):
                    c_ = cost[min(cost.shape[0] - 1, int(p[1] // cell)), min(cost.shape[1] - 1, int(p[0] // cell))]
                    return max(0, c_) / sc.zmax * sc.z_height * frac + 0.004

                uu = ease(u * 0.98) ** 1.5 if key == "ball" else 1.0
                pos, i = along(path, self.raw_s, uu)
                trail = [(*(q / self.S), hz(q)) for q in list(path[: i + 1]) + [pos]]
                if len(trail) > 1:
                    self.line3(img, cam, trail, (255, 255, 255), self.pen * (2 if key == "ball" else 3))
                if key == "ball":
                    b3 = np.float32([pos[0] / self.S, pos[1] / self.S, hz(pos) + bh * 0.9])
                    uvb, db = cam.project([b3])
                    if db[0] > 0:
                        rr = max(7, int(cam.focal * bh * 0.9 / db[0]))
                        cv2.circle(img, tuple(uvb[0]), rr + 3, (120, 200, 230), -1, AA)
                        cv2.circle(img, tuple(uvb[0]), rr, (255, 255, 255), -1, AA)
                    c_ = cost[min(cost.shape[0] - 1, int(pos[1] // cell)), min(cost.shape[1] - 1, int(pos[0] // cell))]
                    hud["counters"] = [(max(0, int(c_)), "{:.0f}", "离终点还有（步）", "Y")]
            if key == "wave":
                hud["counters"] = [(self.model.stats["reachable_cells"] * min(1, e * 1.1), "{:,.0f}", "算过的格子", "W")]
            elif key == "mountain":
                hud["counters"] = [(self.model.stats["goal_steps_max"] or 0, "{:,.0f}", "最远（步）", "C")]
            elif key == "road":
                L = self.raw_s[-1] * self.m_per_px
                hud["counters"] = [(L, "{:.1f} m", "路线长度", "G")]
            return img, hud

        if key in ("round", "speed"):
            cam = self.cam([*center, 0.0], 3.1 + 0.35 * (e + (1 if key == "speed" else 0)), 0.92 - 0.1 * e, 0.98)
            img = self.floor(cam, 0.5)
            self.plane(img, cam, self.cost_tex(1.0), 0.0006, 0.9)
            z = 0.006
            if key == "round":
                morph = min(1.0, e * 1.8)
                raw = self.raw_dense
                self.line3(img, cam, as3(raw / self.S, z), (120, 140, 150), self.pen)
                sm = self.smooth_path
                self.line3(img, cam, as3(sm / self.S, z + 0.001), (255, 255, 255), self.pen * 2)
                for corner, a1, a2, turn in self.corners[:5]:
                    r = 0.035
                    angs = np.linspace(a1, a1 + wrap(a2 - a1), 16)
                    c3 = corner / self.S
                    arc = as3(c3[None, :] + r * np.c_[np.cos(angs), np.sin(angs)], z)
                    self.line3(img, cam, arc, (255, 214, 90), self.pen)
                    uv, d = cam.project([[c3[0], c3[1], z]])
                    if d[0] > 0 and morph > 0.3:
                        ann.append((uv[0], f"{turn:.0f}°", "Y"))
                if e > 0.5:
                    v = (e - 0.5) / 0.5
                    pos, _ = along(self.smooth_path, self.smooth_s, v)
                    ok_col = (118, 236, 148)
                    self.line3(img, cam, self.ring(pos / self.S, bh * 1.2, z + 0.002), ok_col, self.pen * 2, True)
                    if v > 0.97:
                        uv, d = cam.project([[pos[0] / self.S, pos[1] / self.S, z]])
                        ann.append((uv[0], "不会撞", "G"))
                hud["counters"] = [(len(self.corners), "{:.0f}", "拐角", "Y"), (self.bh * 1.2 * self.S * self.m_per_px, "{:.2f} m", "车身半径", "G")]
            else:
                P = self.smooth_path
                v = self.speed / max(self.vmax, 1e-6)
                for i in range(len(P) - 1):
                    cc = np.float32([60, 140, 255]) * (1 - v[i]) + np.float32([255, 170, 80]) * v[i]
                    self.line3(img, cam, as3(P[i : i + 2] / self.S, z), cc, self.pen * 3)
                pos, i = along(P, self.smooth_s, e)
                uv, d = cam.project([[pos[0] / self.S, pos[1] / self.S, z]])
                if d[0] > 0:
                    cv2.circle(img, tuple(uv[0]), self.pen * 6, (255, 255, 255), -1, AA)
                hud["card"] = ("speed", e)
                hud["counters"] = [(float(self.speed[i]), "{:.2f} m/s", "速度", "Y")]
            return img, hud

        if key in ("follow", "arrive", "inside", "command", "bytes", "wheels", "loop"):
            n = len(self.times)
            if key == "follow":
                src_t = self.times[-1] * e
            elif key == "arrive":
                src_t = self.times[-1]
            else:
                src_t = self.times[self.exec_index]
            i, cur, heading = pose_at(self.times, self.points, src_t)
            if cur is None:
                cur = self.points[self.valid[-1]] if key == "arrive" else self.points[self.exec_index]
            if key not in ("follow", "arrive"):
                cur = self.points[self.exec_index]
                heading = self.exec_heading
            heading = heading if heading is not None else self.heading_at(i)
            c3 = np.float32(cur) / self.S
            if key == "follow":
                aim = c3 * 0.7 + center * 0.3
                cam = self.cam([*aim, bh], heading + math.pi + 0.6, 0.55, 0.62)
            elif key == "arrive":
                cam = self.cam([*(c3 * (1 - e) + center * e), bh * 0.5], 4.5 + 0.4 * e, 0.6 + 0.5 * e, 0.5 + 0.75 * e)
            else:
                k_ = {"inside": 0, "command": 1, "bytes": 2, "wheels": 3, "loop": 4}[key]
                az = heading + math.pi * 0.75 + 0.35 * (k_ + e)
                span = bh * (5.2 if key != "wheels" else 6.2)
                cam = self.cam([*c3, bh * 0.9], az, 0.5 + (0.25 if key == "wheels" else 0), span)
            img = self.floor(cam, 0.5)
            self.plane(img, cam, self.cost_tex(1.0), 0.0006, 0.8 if key in ("follow", "arrive") else 0.55)
            if key in ("follow", "arrive"):
                sc._mesh(img, cam, self.wall_blocks, self.wall_block_colors, 1.0)
                self.line3(img, cam, as3(self.smooth_path / self.S, 0.006), (90, 170, 210), self.pen)
                trail = [p for p in self.points[: i + 1] if p is not None] + [cur]
                if len(trail) > 1:
                    self.line3(img, cam, as3(np.float32(trail) / self.S, 0.008), (140, 92, 60), self.pen * 4)
                    self.line3(img, cam, as3(np.float32(trail) / self.S, 0.008), (255, 222, 158), self.pen * 2)
                g = self.goal / self.S
                self.line3(img, cam, self.ring(g, 0.016, 0.009), (255, 222, 158), self.pen, True)
                self.robot(img, cam, cur, heading, t, 1.0)
                spd = self.obs_speed[min(i, n - 1)]
                if key == "follow":
                    hud["counters"] = [(float(spd) if np.isfinite(spd) else 0.0, "{:.2f} m/s", "实时速度", "Y"), (src_t, "{:.1f} s", "原片时间", "W")]
                else:
                    L = sum(math.dist(a, b) for a, b in zip(trail, trail[1:])) * self.m_per_px
                    hud["counters"] = [(L, "{:.1f} m", "路程", "G"), (self.times[-1], "{:.1f} s", "用时", "W")]
                return img, hud
            # drive chapter
            alpha = 0.55 if key in ("inside", "bytes", "loop") else 0.85
            self.robot(img, cam, cur, heading, t, alpha)
            if key == "inside":
                core = np.float32([c3[0], c3[1], bh * 0.9])
                uv, d = cam.project([core])
                if d[0] > 0:
                    pulse = 0.5 + 0.5 * math.sin(local_t * 5)
                    cv2.rectangle(img, tuple(uv[0] - self.pen * 9), tuple(uv[0] + self.pen * 9), (255, 200, 120), self.pen, AA)
                    cv2.circle(img, tuple(uv[0]), int(self.pen * (14 + 8 * pulse)), (255, 214, 140), 1, AA)
                    ann.append((uv[0], "主控", "Y"))
            vx, vy, wz = self.cmd
            if key in ("command", "bytes", "wheels", "loop"):
                L = bh * (2.2 + 2.0 * min(1.0, vx / max(self.obs_max, 1e-3)))
                grow = min(1.0, e * 2.2) if key == "command" else 1.0
                tip = c3 + L * grow * np.float32([math.cos(heading), math.sin(heading)])
                base = c3 + bh * 1.1 * np.float32([math.cos(heading), math.sin(heading)])
                z = bh * 0.05
                self.line3(img, cam, [[*base, z], [*tip, z]], (255, 255, 255), self.pen * 3)
                left = heading + 2.6
                right = heading - 2.6
                for a in (left, right):
                    q = tip + bh * 0.6 * np.float32([math.cos(a), math.sin(a)])
                    self.line3(img, cam, [[*tip, z], [*q, z]], (255, 255, 255), self.pen * 3)
                if abs(wz) > 0.05:
                    sgn = 1 if wz > 0 else -1
                    angs = heading - sgn * np.linspace(0.4, 0.4 + 2.2 * grow, 24)
                    arc = as3(c3[None, :] + bh * 1.9 * np.c_[np.cos(angs), np.sin(angs)], bh * 0.05)
                    self.line3(img, cam, arc, (110, 226, 255), self.pen * 2)
                if key == "command":
                    hud["counters"] = [(vx * grow, "{:.2f} m/s", "前进", "Y"), (wz * grow, "{:+.2f} rad/s", "转向", "C")]
            if key == "bytes":
                hud["card"] = ("bytes", e)
                hud["counters"] = [(len(self.packet) * min(1, e * 1.6), "{:.0f}", "字节", "Y")]
            if key in ("wheels", "loop"):
                ws = self.wheel_world(cur, heading)
                maxr = max(1, max(abs(x) for x in self.wheel_rpm))
                for wpos, name, rpm in zip(ws, self.wheel_names, self.wheel_rpm):
                    grow = min(1.0, e * 2) if key == "wheels" else 1.0
                    L = bh * 1.6 * abs(rpm) / maxr * grow
                    sgn = 1 if rpm >= 0 else -1
                    d2 = sgn * np.float32([math.cos(heading), math.sin(heading)])
                    a3 = np.float32([wpos[0], wpos[1], bh * 0.05])
                    b3 = a3 + np.float32([*(d2 * L), 0])
                    col = (118, 236, 148) if rpm >= 0 else (255, 120, 120)
                    self.line3(img, cam, [a3, b3], col, self.pen * 3)
                    uv, d = cam.project([wpos])
                    cu, cd = cam.project([[c3[0], c3[1], 0.32 * bh]])
                    if d[0] > 0 and cd[0] > 0:
                        out_v = uv[0] - cu[0]
                        nrm = max(1.0, float(np.linalg.norm(out_v)))
                        lab = uv[0] + out_v / nrm * self.pen * 34
                        ann.append((lab, f"{name} {rpm:+d}", "G" if rpm >= 0 else "R", "tag"))
                hud["counters"] = [(abs(self.wheel_rpm[0]) * (min(1, e * 2) if key == "wheels" else 1), "{:.0f} rpm", "最大轮速" if False else "轮速", "G")]
            if key == "loop":
                period = 1000 / max(1, self.control_hz)
                ticks = int(local_t * self.control_hz)
                ph = (local_t * 2.5) % 1
                rr = int(self.pen * (20 + 60 * ph))
                uv, d = cam.project([[c3[0], c3[1], bh * 0.05]])
                if d[0] > 0:
                    cv2.circle(img, tuple(uv[0]), rr, rgb(np.float32([110, 226, 255]) * (1 - ph)), self.pen, AA)
                hud["counters"] = [(period, "{:.0f} ms", "控制周期", "C"), (ticks, "{:,.0f}", "已发送", "Y")]
                hud["card"] = ("bytes", 1.0 + (local_t * 4 % 1))
            return img, hud
        raise ValueError(key)


class Hud:
    def __init__(self, size, custom):
        self.w, self.h = size
        self.s = min(self.w / 720, self.h / 1100)
        self.reg = choose_font(custom)
        self.bold = choose_font(custom, True) or self.reg
        self.mono = choose_font(None, mono=True) or self.reg
        if not self.reg:
            raise ValueError("请用 --font 指定中文字体")
        y = np.arange(self.h) / self.h
        shade = np.maximum(0.62 * np.clip((0.20 - y) / 0.20, 0, 1), 0.70 * np.clip((y - 0.70) / 0.24, 0, 1))
        self.atmos = np.asarray(1 - shade, np.float32)[:, None, None]

    def n(self, v):
        return max(1, round(v * self.s))

    @lru_cache(maxsize=64)
    def font(self, face, px):
        return ImageFont.truetype(face, self.n(px))

    def text(self, d, xy, s, face, px, fill, anchor="la", stroke=0):
        d.text((int(xy[0]), int(xy[1])), s, font=self.font(face, px), fill=fill, anchor=anchor, stroke_width=self.n(stroke) if stroke else 0, stroke_fill=(6, 9, 14))

    def card_box(self, d, box, alpha=150):
        d.rounded_rectangle(box, radius=self.n(10), fill=(8, 14, 22, alpha), outline=(70, 110, 130, 160), width=1)

    def draw(self, frame, world, beat, chapter, u, local_t, hud, cue, ctx, t, length, progress):
        w, h = self.w, self.h
        img = Image.fromarray((np.asarray(frame) * self.atmos).astype(np.uint8)).convert("RGBA")
        over = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(over)
        x = self.n(34)
        y = round(h * 0.042)
        title, en = CHAPTERS[chapter]
        self.text(d, (x, y), f"{chapter + 1:02}", self.mono, 40, COLORS["C"])
        self.text(d, (x + self.n(64), y - self.n(6)), title, self.bold, 50, COLORS["W"], stroke=1)
        self.text(d, (w - x, y + self.n(6)), "ROBOT VIEW", self.mono, 20, COLORS["M"], "ra")
        d.ellipse((w - x - self.n(158), y + self.n(12), w - x - self.n(148), y + self.n(22)), fill=(255, 70, 90))
        self.text(d, (w - x, y + self.n(32)), en, self.mono, 16, (90, 120, 136), "ra")
        # counters card
        cy = round(h * 0.118)
        counters = hud.get("counters") or []
        if counters:
            k = ease(min(1.0, local_t / 0.25))
            vals = []
            for val, fmt, label, ck in counters:
                try:
                    vals.append(fmt.format(val))
                except (ValueError, TypeError):
                    vals.append(str(val))
            fv = self.font(self.mono, 44)
            fl = self.font(self.reg, 18)
            widths = [max(fv.getlength(v), fl.getlength(c[2])) + self.n(44) for v, c in zip(vals, counters)]
            cw = sum(widths) + self.n(10)
            self.card_box(d, (x, cy, x + cw, cy + self.n(100)), int(150 * k))
            xx = x + self.n(16)
            for (val, fmt, label, ck), sv, wv in zip(counters, vals, widths):
                self.text(d, (xx, cy + self.n(8)), sv, self.mono, 44, COLORS[ck] + (int(255 * k),))
                self.text(d, (xx, cy + self.n(66)), label, self.reg, 18, (150, 175, 188, int(255 * k)))
                xx += wv
        card = hud.get("card")
        ky = cy + (self.n(114) if counters else 0)
        if card:
            self.draw_card(d, world, card, x, ky)
        if hud.get("legend"):
            self.draw_legend(d, x, ky, local_t)
        # annotations
        for note in hud.get("notes", []):
            (ax, ay), label, ck = note[:3]
            if not (self.n(10) < ax < w - self.n(10) and h * 0.22 < ay < h * 0.76):
                continue
            if len(note) > 3 and note[3] == "tag":
                f = self.font(self.bold, 20)
                tw = f.getlength(label)
                col = COLORS[ck]
                d.rounded_rectangle((ax - tw / 2 - self.n(8), ay - self.n(15), ax + tw / 2 + self.n(8), ay + self.n(15)), radius=self.n(6), fill=(6, 12, 18, 200), outline=col + (220,), width=1)
                self.text(d, (ax, ay), label, self.bold, 20, col, "mm")
                continue
            dirn = 1 if ax < w * 0.6 else -1
            ex, ey = ax + dirn * self.n(26), ay - self.n(30)
            col = COLORS[ck]
            d.line([(ax, ay), (ex, ey), (ex + dirn * self.n(12), ey)], fill=col + (230,), width=self.n(2))
            d.ellipse((ax - self.n(3), ay - self.n(3), ax + self.n(3), ay + self.n(3)), fill=col + (255,))
            self.text(d, (ex + dirn * self.n(16), ey), label, self.bold, 22, col, "lm" if dirn > 0 else "rm", stroke=1)
        # caption
        self.caption(d, cue, local_t)
        note = NOTES.get(beat)
        if note:
            if beat in ("follow", "speed", "round") and world.nominal_scale:
                note += " · 尺度为示意"
            self.text(d, (x, round(h * 0.865)), note, self.reg, 16, (110, 200, 226, 210))
        # chapter progress
        by = round(h * 0.952)
        pad = x
        seg_w = (w - 2 * pad - self.n(8) * 4) / 5
        for k_ in range(5):
            a = pad + k_ * (seg_w + self.n(8))
            fill = 1.0 if k_ < chapter else (progress if k_ == chapter else 0.0)
            d.line((a, by, a + seg_w, by), fill=(48, 62, 72, 255), width=self.n(4))
            if fill > 0:
                d.line((a, by, a + seg_w * fill, by), fill=COLORS["C"] + (255,), width=self.n(4))
            self.text(d, (a, by + self.n(10)), CHAPTERS[k_][0], self.reg, 14, (120, 145, 158, 255) if k_ != chapter else COLORS["C"] + (255,))
        img.alpha_composite(over)
        return img.convert("RGB")

    def caption(self, d, parts, local_t):
        f = self.font(self.bold, 50)
        frag = [(ch, COLORS[ck]) for text, ck in parts for ch in text]
        maxw = self.w - self.n(70)
        width = lambda seq: sum(f.getlength(c) for c, _ in seq)
        rows = [frag]
        if width(frag) > maxw:
            best = min(range(1, len(frag)), key=lambda i: abs(width(frag[:i]) - width(frag) / 2) + (0 if frag[i - 1][0] in "，。？！：" else self.w))
            rows = [frag[:best], frag[best:]]
        k = ease(min(1.0, local_t / 0.18))
        lift = (1 - k) * self.n(14)
        y = self.h * 0.79 - (len(rows) - 1) * self.n(30) + lift
        for row in rows:
            xx = (self.w - width(row)) / 2
            for ch, col in row:
                d.text((round(xx), round(y)), ch, font=f, fill=col + (int(255 * k),), anchor="lm", stroke_width=self.n(3), stroke_fill=(5, 8, 12, int(255 * k)))
                xx += f.getlength(ch)
            y += self.n(62)

    def draw_card(self, d, world, card, x, y):
        kind = card[0]
        cw, ch = self.n(430), self.n(132)
        self.card_box(d, (x, y, x + cw, y + ch))
        px0, py0 = x + self.n(16), y + self.n(16)
        pw, ph = cw - self.n(32), ch - self.n(44)
        if kind == "tof":
            _, tof, prog = card
            span = max(15.0, math.ceil(tof * 1.4 / 5) * 5)
            ts = np.linspace(0, span, 220)
            emit = np.exp(-((ts - 0.6) / 0.25) ** 2)
            echo = 0.7 * np.exp(-((ts - 0.6 - tof) / 0.35) ** 2)
            shown = ts <= span * min(1, 0.08 + prog * 1.05) if prog < 1 else ts <= span
            sig = emit + (echo if prog >= 0.5 else 0)
            pts = [(px0 + tt / span * pw, py0 + ph - v * ph * 0.95) for tt, v, s in zip(ts, sig, shown) if s]
            d.line((px0, py0 + ph, px0 + pw, py0 + ph), fill=(70, 96, 108, 255), width=1)
            if len(pts) > 1:
                d.line(pts, fill=COLORS["C"] + (255,), width=self.n(2))
            for k_ in range(0, int(span) + 1, 5):
                self.text(d, (px0 + k_ / span * pw, py0 + ph + self.n(6)), f"{k_} ns", self.mono, 12, (120, 145, 158, 255), "ma")
            if prog >= 0.5:
                ex = px0 + (0.6 + tof) / span * pw
                self.text(d, (ex, py0 + self.n(4)), f"回波 {tof:.1f} ns", self.reg, 15, COLORS["Y"] + (255,), "ma")
        elif kind == "speed":
            _, prog = card
            s = world.speed_s
            v = world.speed
            vmax = world.vmax
            top = vmax * 1.15
            pts = [(px0 + si / max(s[-1], 1e-6) * pw, py0 + ph - vi / top * ph) for si, vi in zip(s, v)]
            d.line((px0, py0 + ph, px0 + pw, py0 + ph), fill=(70, 96, 108, 255), width=1)
            cap_y = py0 + ph - vmax / top * ph
            for xx in np.arange(px0, px0 + pw, self.n(10)):
                d.line((xx, cap_y, xx + self.n(5), cap_y), fill=(255, 120, 120, 220), width=1)
            self.text(d, (px0 + pw, cap_y - self.n(4)), f"封顶 {vmax:.1f} m/s", self.reg, 14, COLORS["R"] + (255,), "rb")
            if len(pts) > 1:
                d.line(pts, fill=COLORS["W"] + (255,), width=self.n(2))
            mx = px0 + prog * pw
            d.line((mx, py0, mx, py0 + ph), fill=COLORS["Y"] + (255,), width=self.n(2))
            self.text(d, (px0, py0 + ph + self.n(6)), "起点", self.reg, 13, (120, 145, 158, 255))
            self.text(d, (px0 + pw, py0 + ph + self.n(6)), f"终点 {s[-1]:.1f} m", self.reg, 13, (120, 145, 158, 255), "ra")
        elif kind == "bytes":
            _, prog = card
            pk = world.packet
            groups = world.packet_groups
            gcol = {"hdr": (150, 172, 186), "vx": COLORS["Y"], "vy": (200, 200, 120), "wz": COLORS["C"], "whl": COLORS["G"], "crc": COLORS["R"]}
            per_row = 10
            bw = pw / per_row
            shown = len(pk) if prog >= 1 else int(len(pk) * min(1.0, prog * 1.6))
            for i, (b, g) in enumerate(zip(pk, groups)):
                r_, c_ = divmod(i, per_row)
                bx, by = px0 + c_ * bw, py0 + r_ * self.n(30)
                on = i < shown
                col = gcol[g] if on else (60, 74, 84)
                d.rectangle((bx + 2, by, bx + bw - 3, by + self.n(24)), outline=col + (255,), width=1, fill=(col[0] // 6, col[1] // 6, col[2] // 6, 255) if on else None)
                if on:
                    self.text(d, (bx + bw / 2, by + self.n(12)), f"{b:02X}", self.mono, 15, col + (255,), "mm")
            # serial bit stream once the frame is complete
            if prog > 0.65:
                bits = "".join(f"{b:08b}" for b in pk)
                off = int((prog % 1 if prog > 1 else (prog - 0.65) / 0.35) * 40)
                yb = py0 + self.n(66)
                xs = px0
                step = pw / 48
                last = None
                for k_ in range(48):
                    bit = bits[(k_ + off) % len(bits)] == "1"
                    yy = yb - (self.n(10) if bit else 0)
                    if last is not None and last != yy:
                        d.line((xs, last, xs, yy), fill=COLORS["C"] + (255,), width=1)
                    d.line((xs, yy, xs + step, yy), fill=COLORS["C"] + (255,), width=1)
                    last = yy
                    xs += step
            legend = [("帧头", "hdr"), ("vx", "vx"), ("vy", "vy"), ("ω", "wz"), ("轮速", "whl"), ("校验", "crc")]
            lx = px0
            for name, g in legend:
                d.rectangle((lx, py0 + ph + self.n(8), lx + self.n(8), py0 + ph + self.n(16)), fill=gcol[g] + (255,))
                self.text(d, (lx + self.n(12), py0 + ph + self.n(4)), name, self.reg, 13, (150, 172, 186, 255))
                lx += self.n(64)

    def draw_legend(self, d, x, y, local_t):
        items = [(LETHAL, "红的", "撞上障碍"), (INSCRIBED, "紫的", "车身会蹭到"), (INFLATE, "蓝的", "能绕就绕")]
        cw = self.n(300)
        self.card_box(d, (x, y, x + cw, y + self.n(124)))
        for j, (col, a, b) in enumerate(items):
            k = ease(min(1.0, (local_t - j * 0.35) / 0.25))
            if k <= 0:
                continue
            yy = y + self.n(14) + j * self.n(36)
            d.rounded_rectangle((x + self.n(16), yy, x + self.n(44), yy + self.n(26)), radius=self.n(4), fill=col + (int(255 * k),))
            self.text(d, (x + self.n(56), yy + self.n(13)), a, self.bold, 20, col + (int(255 * k),), "lm")
            self.text(d, (x + self.n(110), yy + self.n(13)), b, self.reg, 18, (215, 228, 236, int(255 * k)), "lm")


class Clip:
    """Sequential reader for a live-action bookend, fitted to the frame."""

    def __init__(self, path, size, start=0.0):
        self.video = cv2.VideoCapture(str(path))
        self.fps = self.video.get(cv2.CAP_PROP_FPS)
        count = self.video.get(cv2.CAP_PROP_FRAME_COUNT)
        if not self.video.isOpened() or self.fps <= 0 or count < 1:
            self.video.release()
            raise ValueError(f"实拍片段未能解码：{path}")
        self.length = count / self.fps
        self.size = size
        self.last = -1
        self.rgb = None

    def at(self, t):
        goal = int(max(0, min(t, self.length - 1 / self.fps)) * self.fps)
        while self.last < goal:
            ok, frame = self.video.read()
            if not ok:
                break
            self.rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            self.last += 1
        if self.rgb is None:
            return np.zeros((self.size[1], self.size[0], 3), np.uint8)
        return np.asarray(ImageOps.fit(Image.fromarray(self.rgb), self.size, method=Image.Resampling.BILINEAR))

    def close(self):
        self.video.release()


def timeline(length, intro, outro):
    body = max(1.0, length - intro - outro)
    weights = np.array([b[2] for b in BEATS], float)
    spans = weights / weights.sum() * body
    out = []
    cursor = intro
    for (ch, key, _, cap), span in zip(BEATS, spans):
        out.append((ch, key, cap, cursor, cursor + span))
        cursor += span
    return out


def render_story(args, capture, reader, report, static_path, endpoints, destination, encode, preview=None):
    if report["mode"] == "static_trace":
        raise ValueError("故事版需要移动的机器人标记；静态路线请用 --style film")
    m_per_px = args.map_width_m / capture["walls"].shape[1] if args.map_width_m else None
    world = World(capture["walls"], capture["points"], capture["times"], args.size, m_per_px, args.drive, args.control_hz)
    hud = Hud(args.size, args.font)
    cell_cm = None
    if m_per_px:
        cell_cm = max(1, round(world.model.cell_size * m_per_px * 100))
    ctx = Ctx(cell_cm, world.rev_points, len(world.packet), len(world.wheel_rpm), world.control_hz)
    count = max(2, round(args.duration * args.fps))
    length = count / args.fps
    intro = outro = 0.0
    intro_clip = outro_clip = None
    if args.intro_video:
        intro_clip = Clip(args.intro_video, args.size)
        intro = min(args.intro_seconds, intro_clip.length, length * 0.2)
    if args.outro_video:
        outro_clip = Clip(args.outro_video, args.size)
        outro = min(args.outro_seconds, outro_clip.length, length * 0.2)
    beats = timeline(length, intro, outro)
    starts = [b[3] for b in beats]
    cues = [(a, b, cap(ctx)) for _, _, cap, a, b in beats]
    chapter_marks = sorted({beats[0][3]} | {b[3] for i, b in enumerate(beats) if i and b[0] != beats[i - 1][0]})

    def frame_at(t):
        if intro_clip is not None and t < intro:
            img = intro_clip.at(t)
            if t > intro - 0.18:
                k = (t - (intro - 0.18)) / 0.18
                img = cv2.addWeighted(img, 1 - k, np.full_like(img, 255), k, 0)
            return Image.fromarray(img)
        bi = min(len(beats) - 1, max(0, bisect_right(starts, t) - 1))
        ch, key, cap, a, b = beats[bi]
        if t > beats[-1][4] and outro_clip is not None:
            bi = len(beats) - 1
            ch, key, cap, a, b = beats[bi]
        span = max(1e-6, b - a)
        u = min(1.0, max(0.0, (t - a) / span))
        local_t = t - a
        img, info = world.render(key, u, t, local_t)
        img = world.post(img)
        if bi > 0 and local_t < 0.12 and beats[bi - 1][0] != ch:
            img = cv2.addWeighted(img, 1.0, np.full_like(img, 255), 0.6 * (1 - local_t / 0.12), 0)
        ch_beats = [x for x in beats if x[0] == ch]
        progress = (t - ch_beats[0][3]) / max(1e-6, ch_beats[-1][4] - ch_beats[0][3])
        frame = hud.draw(img, world, key, ch, u, local_t, info, cap(ctx), ctx, t, length, min(1, progress))
        if outro_clip is not None and t >= length - outro:
            k = min(1.0, (t - (length - outro)) / 0.4)
            live = outro_clip.at(t - (length - outro))
            frame = Image.fromarray(cv2.addWeighted(live, k, np.asarray(frame), 1 - k, 0))
        return frame

    if preview:
        out = []
        for sec in preview:
            t = min(length - 1 / args.fps, max(0.0, float(sec)))
            path = Path(destination).with_name(f"{Path(destination).stem}_t{t:05.1f}.png")
            frame_at(t).save(path)
            out.append(str(path))
        for c in (intro_clip, outro_clip):
            if c is not None:
                c.close()
        return {"preview": out, "beats": [{"key": k, "start_s": round(a, 2)} for _, k, _, a, _ in beats]}

    audio_path = None
    audio_status = {"mode": "silent"}
    if not args.silent:
        from cinematic_audio import build_audio

        audio_path = Path(destination).with_name("mix.wav")
        audio_status = build_audio(
            [(a, b, "".join(t for t, _ in parts)) for a, b, parts in cues],
            length,
            audio_path,
            narration=args.narration,
            voice=args.voice,
            ffmpeg=args.ffmpeg,
            music=not args.no_music,
            marks=chapter_marks,
        )

    def frames():
        for fi in range(count):
            yield frame_at(fi / args.fps)

    try:
        encode(frames(), destination, args.size, args.fps, args.ffmpeg, audio=audio_path)
    finally:
        for c in (intro_clip, outro_clip):
            if c is not None:
                c.close()
    return {
        "style": "story",
        "duration_s": length,
        "fps": args.fps,
        "frame_count": count,
        "size": args.size,
        "intro_s": round(intro, 3),
        "outro_s": round(outro, 3),
        "chapters": [
            {"title": CHAPTERS[c][0], "start_s": round(min(b[3] for b in beats if b[0] == c), 3), "end_s": round(max(b[4] for b in beats if b[0] == c), 3)}
            for c in range(len(CHAPTERS))
        ],
        "beats": [{"key": k, "chapter": CHAPTERS[c][0], "start_s": round(a, 3), "end_s": round(b, 3), "caption": "".join(t for t, _ in cap(ctx)), "note": NOTES.get(k)} for c, k, cap, a, b in beats],
        "simulation": {
            "lidar": {"layers": LAYERS, "beams_per_rev": BEAMS, "vertical_fov_deg": [-15, 15], "scan_poses": int(min(9, len(world.valid))), "points": {"wall": world.counts[0], "ground": world.counts[1], "self": world.counts[2], "noise": world.counts[3]}},
            "map": {"cell_size_px": world.model.cell_size, "cell_cm": cell_cm, "inflation_px": world.model.inflation_px, "inscribed_px": round(world.inscribed, 2), "obstacle_cells_seen": int(world.obstacle_cells.sum())},
            "plan": {
                "method": "steepest descent on 4-neighbour goal wavefront, Chaikin smoothing, curvature/acceleration-limited speed",
                "length_m": round(float(world.smooth_s[-1] * world.m_per_px), 3),
                "corners_deg": [round(c[3], 1) for c in world.corners],
                "vmax_mps": world.vmax,
                "profile_time_s": round(world.plan_time, 2),
                "scale": "nominal 10 m map width" if world.nominal_scale else "from --map-width-m",
            },
            "drive": {"type": args.drive, "command": {"vx_mps": world.cmd[0], "vy_mps": world.cmd[1], "wz_radps": world.cmd[2]}, "source_time_s": round(world.times[world.exec_index], 3), "wheel_rpm": dict(zip(world.wheel_names, world.wheel_rpm)), "serial_frame_hex": world.packet.hex(" ").upper(), "control_hz": world.control_hz},
        },
        "audio": audio_status,
        "data_note": "地图、轨迹、终点波前与路线回放取自输入视频；激光回波、过滤分类、速度曲线、轮速分配与串口帧按示意参数由地图和轨迹推算，不代表原机器人的实际实现。",
    }
