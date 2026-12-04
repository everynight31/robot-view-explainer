"""Read a stationary coloured route without inventing its direction or timestamps."""

from __future__ import annotations

import math
import re

import cv2
import numpy as np


def _skeleton(binary):
    # Two Zhang–Suen thinning subiterations preserve connectivity and remove pen width.
    a = np.pad(binary.astype(np.uint8), 1)
    while True:
        changed = False
        for step in (0, 1):
            core = a[1:-1, 1:-1]
            n = (
                a[:-2, 1:-1],
                a[:-2, 2:],
                a[1:-1, 2:],
                a[2:, 2:],
                a[2:, 1:-1],
                a[2:, :-2],
                a[1:-1, :-2],
                a[:-2, :-2],
            )
            count = sum(n)
            transitions = sum(
                ((n[i] == 0) & (n[(i + 1) % 8] == 1)).astype(np.uint8) for i in range(8)
            )
            triplets = ((0, 2, 4), (2, 4, 6)) if step == 0 else ((0, 2, 6), (0, 4, 6))
            keep = (core == 1) & (count >= 2) & (count <= 6) & (transitions == 1)
            for i, j, k in triplets:
                keep &= n[i] * n[j] * n[k] == 0
            if keep.any():
                core[keep] = 0
                changed = True
        if not changed:
            return a[1:-1, 1:-1]


def read_trace(rgb, color=None):
    h, w = rgb.shape[:2]
    factor = min(1.0, 960 / max(h, w))
    small = (
        cv2.resize(rgb, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
        if factor < 1
        else rgb
    )
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    hue, sat, val = cv2.split(hsv)
    chroma = (sat >= 55) & (val >= 55)
    if color:
        if not re.fullmatch(r"#?[a-fA-F0-9]{6}", color):
            raise ValueError("路径颜色格式为 #RRGGBB")
        ref = np.array([[list(bytes.fromhex(color.lstrip("#")))]], dtype=np.uint8)
        target = int(cv2.cvtColor(ref, cv2.COLOR_RGB2HSV)[0, 0, 0])
        hues = [target]
    else:
        hist = np.bincount((hue[chroma] // 10).ravel(), minlength=18)
        hues = [int(i * 10 + 5) for i in np.argsort(hist)[::-1][:5] if hist[i] > 0]
    candidates = []
    for center in hues:
        delta = np.abs(hue.astype(np.int16) - center)
        mask = (chroma & (np.minimum(delta, 180 - delta) <= 11)).astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for i in range(1, n):
            x, y, bw, bh, area = stats[i]
            span = math.hypot(bw, bh)
            if (
                area < 12
                or area > mask.size * 0.15
                or span < max(12, min(mask.shape) * 0.075)
            ):
                continue
            # Prefer long thin components to compact pins, logos and solid map regions.
            if area / span > max(12, min(mask.shape) * 0.045):
                continue
            candidates.append(
                (
                    span + math.sqrt(area),
                    center,
                    (x, y, bw, bh),
                    (labels[y : y + bh, x : x + bw] == i),
                )
            )
    if not candidates:
        raise ValueError(
            "没有识别到连续的彩色轨迹线。请裁出地图或用 --trace-color 指定线条颜色。"
        )
    _, center, (x, y, bw, bh), shape = max(candidates, key=lambda a: a[0])
    ys, xs = np.nonzero(_skeleton(shape))
    pixels = {(int(a + x), int(b + y)) for a, b in zip(xs, ys)}
    if len(pixels) < 5:
        raise ValueError("轨迹骨架太短，无法绘制")

    def neighbors(p):
        a, b = p
        for dx, dy in (
            (1, 0),
            (0, 1),
            (-1, 0),
            (0, -1),
            (1, 1),
            (1, -1),
            (-1, 1),
            (-1, -1),
        ):
            q = (a + dx, b + dy)
            if q not in pixels:
                continue
            if dx and dy and ((a + dx, b) in pixels or (a, b + dy) in pixels):
                continue
            yield q

    graph = {p: set(neighbors(p)) for p in pixels}
    ends = sorted(p for p in pixels if len(graph[p]) == 1)
    nodes = sorted(p for p in pixels if len(graph[p]) != 2)
    node_set = set(nodes)
    scale_x = w / small.shape[1]
    scale_y = h / small.shape[0]

    def native(p):
        return ((p[0] + 0.5) * scale_x - 0.5, (p[1] + 0.5) * scale_y - 0.5)

    lines = []
    length = 0.0
    for start in nodes + sorted(pixels):
        while graph[start]:
            row = [start]
            pos = start
            while graph[pos]:
                nxt = min(graph[pos])
                graph[pos].remove(nxt)
                graph[nxt].remove(pos)
                length += math.dist(native(pos), native(nxt))
                row.append(nxt)
                pos = nxt
                if pos == start or pos in node_set:
                    break
            pts = np.array(row, dtype=np.float32).reshape(-1, 1, 2)
            compact = cv2.approxPolyDP(pts, 0.7, False).reshape(-1, 2)
            lines.append([native(p) for p in compact.tolist()])
    if not lines:
        raise ValueError("没有可绘制的路径段")
    endpoints = (
        [native(p) for p in ends]
        if len(ends) == 2 and not any(len(list(neighbors(p))) > 2 for p in pixels)
        else []
    )
    # These coordinates are geometry only; traversal order is undetermined.
    return lines, endpoints, length, int(center)
