"""Read fixed-overhead map recordings. All measurements use pixels relative to the ROI."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Sample:
    t: float
    x: float | None
    y: float | None
    confidence: float


@dataclass
class VideoData:
    background_bgr: np.ndarray
    walls: np.ndarray
    samples: list[Sample]
    fps: float
    duration: float
    frame_size: tuple[int, int]
    roi: tuple[int, int, int, int]
    summary: dict


def _box(roi, width, height):
    if roi is None:
        return 0, 0, width, height
    if isinstance(roi, str):
        roi = tuple(float(v) for v in roi.split(","))
    if len(roi) != 4 or not all(math.isfinite(v) for v in roi):
        raise ValueError("地图裁切区域需要四个有限数值 x,y,width,height")
    normalized = all(0 <= v <= 1 for v in roi) and any(
        isinstance(v, float) for v in roi
    )
    if normalized:
        roi = [v * n for v, n in zip(roi, (width, height, width, height))]
    x, y, w, h = map(round, roi)
    if x < 0 or y < 0 or w < 12 or h < 12 or x + w > width or y + h > height:
        raise ValueError("地图裁切区域超出原片边界或小于 12×12 像素")
    return x, y, w, h


def _median_image(images):
    # Bound temporary allocations on large source maps.
    result = np.empty_like(images[0])
    for y in range(0, len(result), 64):
        segment = slice(y, y + 64)
        result[segment] = np.median(np.stack([i[segment] for i in images]), axis=0)
    return result


def _diff(a, b):
    return cv2.absdiff(a, b).max(axis=2)


def _hue_distance(hue, target):
    delta = np.abs(hue.astype(np.int16) - target)
    return np.minimum(delta, 180 - delta)


def _color(hex_rgb):
    if hex_rgb is None:
        return None
    if not re.fullmatch(r"#?[a-fA-F0-9]{6}", hex_rgb):
        raise ValueError("机器人标记颜色格式为 #RRGGBB")
    rgb = list(bytes.fromhex(hex_rgb.lstrip("#")))
    return tuple(map(int, cv2.cvtColor(np.uint8([[rgb]]), cv2.COLOR_RGB2HSV)[0, 0]))


def _compact(mask, diff, shape):
    # A compact solid robot symbol can have a border, hole or arrowhead.
    contours, _ = cv2.findContours(
        mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    result = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if (
            w * h < 10
            or w * h > max(32, shape[0] * shape[1] * 0.024)
            or min(w, h) / max(w, h) < 0.38
        ):
            continue
        area = cv2.contourArea(contour)
        if area < 4 or area / (w * h) < 0.30:
            continue
        moment = cv2.moments(contour)
        point = (moment["m10"] / moment["m00"], moment["m01"] / moment["m00"])
        perimeter = cv2.arcLength(contour, True)
        roundness = min(1.0, 4 * math.pi * area / max(perimeter * perimeter, 1.0))
        sub = mask[y : y + h, x : x + w]
        changed = (diff[y : y + h, x : x + w][sub] > 22).mean()
        confidence = (
            0.26 * roundness + 0.20 * min(1.0, area / (w * h) * 1.4) + 0.54 * changed
        )
        result.append((confidence, point, float(changed)))
    return result


def _mask(hsv, diff, target):
    hue, sat, val = cv2.split(hsv)
    if target is None:  # No recurring chromatic symbol. Use an actual changed blob.
        return diff > 40
    center, saturation, value = target
    if saturation < 36:
        return (sat < 50) & (np.abs(val.astype("int16") - value) < 36)
    return (
        (_hue_distance(hue, center) <= 11)
        & (sat >= max(38, saturation * 0.45))
        & (val >= 32)
    )


def _autocolor(images, background):
    votes = defaultdict(list)
    for image in images:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        diff = _diff(image, background)
        selected = (diff > 24) & (hsv[:, :, 1] > 65) & (hsv[:, :, 2] > 45)
        if not selected.any():
            continue
        # Align candidates across adjacent hue bins with circular smoothing.
        hist = np.bincount(hsv[:, :, 0][selected], minlength=180)
        smooth = sum(np.roll(hist, k) for k in range(-6, 7))
        for _ in range(5):
            hue = int(np.argmax(smooth))
            if smooth[hue] < 6:
                break
            near = _hue_distance(np.arange(180), hue) <= 15
            band = np.flatnonzero(near)
            center = int(band[np.argmax(hist[band])])
            coarse = ((center + 5) // 10 * 10) % 180
            mask = _mask(hsv, diff, (center, 80, 180))
            candidates = _compact(mask, diff, hsv.shape[:2])
            if candidates:
                score, point, changed = max(candidates, key=lambda item: item[0])
                if changed > 0.33 and score > 0.55:
                    votes[coarse].append((score, point))
            smooth[near] = 0
    viable = []
    for hue, rows in votes.items():
        pts = np.array([point for _, point in rows])
        if len(pts) >= 2 and np.linalg.norm(np.ptp(pts, axis=0)) >= 3:
            viable.append((sum(score for score, _ in rows), hue))
    if not viable:
        return None
    return (max(viable)[1], 80, 180)


def _walls(background, invert, target=None):
    gray = cv2.cvtColor(background, cv2.COLOR_BGR2GRAY)
    if int(gray.max()) - int(gray.min()) < 18:
        return np.zeros(gray.shape, dtype=bool)
    flag = cv2.THRESH_BINARY if invert else cv2.THRESH_BINARY_INV
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_OTSU | flag)
    hsv = cv2.cvtColor(background, cv2.COLOR_BGR2HSV)
    # Detect thin coloured strokes by separation from a broad wall core. Grayscale
    # occupancy-grid strokes may themselves be just one pixel thick and stay intact.
    diameter = max(5, min(19, round(min(gray.shape) * 0.023))) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
    core = cv2.erode(binary, kernel)
    support = cv2.dilate(core, kernel, iterations=2) > 0
    chroma = background.max(axis=2).astype(np.int16) - background.min(axis=2)
    coloured = chroma > 14
    # Include low-chroma antialiasing pixels immediately adjacent to the stroke.
    near_colour = cv2.dilate(coloured.astype("uint8"), np.ones((3, 3), np.uint8)) > 0
    # In map editors narrow partitions often use the same ink as broad walls.
    # Recover those partitions by their colour, even when erosion removed them.
    core_pixels = background[core > 0]
    wall_ink = np.zeros(gray.shape, dtype=bool)
    if core_pixels.size:
        quantized = (core_pixels.astype(np.int32) // 16) @ np.array([256, 16, 1])
        counts = np.bincount(quantized, minlength=4096)
        colors = background.astype(np.int16)
        for code in np.argsort(counts)[-6:][::-1]:
            if counts[code] < max(12, len(core_pixels) * 0.035):
                break
            ink = np.median(core_pixels[quantized == code], axis=0).astype(np.int16)
            wall_ink |= np.max(np.abs(colors - ink), axis=2) <= 18
    walls = (binary > 0) & (support | ~near_colour | wall_ink)
    # At the end of a static recorded line there may be a saturated round robot
    # marker. Group by marker colour, not occupancy connectivity to its trailing line.
    if target is not None and target[1] >= 36:
        mark = _mask(hsv, None, target)
    else:
        mark = hsv[:, :, 1] > 135
    contours, _ = cv2.findContours(
        mark.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    overlay = np.zeros(gray.shape, dtype="uint8")
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if (
            min(w, h) < 3
            or max(w, h) > min(gray.shape) * 0.065
            or min(w, h) / max(w, h) < 0.65
        ):
            continue
        perimeter = cv2.arcLength(contour, True)
        area = cv2.contourArea(contour)
        # A strongly saturated round symbol alone is insufficient evidence for
        # removal unless adjacent to a thin chromatic stroke or a recognised target.
        pad = 3 + max(w, h) // 2
        patch = (
            slice(max(0, y - pad), y + h + pad),
            slice(max(0, x - pad), x + w + pad),
        )
        trail = (binary[patch] > 0) & coloured[patch] & ~support[patch]
        if 4 * math.pi * area / max(1.0, perimeter**2) >= 0.73 and (
            target is not None or trail.any()
        ):
            cv2.drawContours(overlay, [contour], -1, 255, cv2.FILLED)
    if overlay.any():
        overlay = cv2.dilate(overlay, np.ones((3, 3), np.uint8))
        walls[overlay > 0] = False
    return walls


def extract_video(
    path, *, roi=None, marker_color=None, sample_fps=6.0, invert=False, track=True
):
    """Extract a stationary map and sparse observations without filling missing detections."""
    if not math.isfinite(sample_fps) or not 0 < sample_fps <= 120:
        raise ValueError("视频采样率需要在 (0,120] 之间")
    explicit = _color(marker_color)
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError("无法打开视频，请检查文件或转码为 H.264 MP4")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not math.isfinite(fps) or fps <= 0 or count <= 0:
            raise ValueError("视频缺少可读取的帧数或帧率，请先转码为固定帧率 MP4")
        ok, frame = cap.read()
        if not ok or frame is None:
            raise ValueError("首帧解码失败")
        height, width = frame.shape[:2]
        box = _box(roi, width, height)
        x, y, w, h = box

        def crop(image):
            return image[y : y + h, x : x + w]

        small_wh = (
            max(1, round(w * min(1.0, 1024 / max(w, h)))),
            max(1, round(h * min(1.0, 1024 / max(w, h)))),
        )

        def small(image):
            if small_wh == (w, h):
                return image
            return cv2.resize(image, small_wh, interpolation=cv2.INTER_AREA)

        images = []
        for index in sorted(
            set(np.linspace(0, count - 1, min(7, count)).round().astype(int))
        ):
            if index == 0:
                images.append(crop(frame).copy())
            else:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
                ok, item = cap.read()
                if ok:
                    images.append(crop(item).copy())
        background = _median_image(images)
        bg_small = small(background)
        refs = [small(item) for item in images]
        del images
        changed = float(
            np.median([float((_diff(image, bg_small) > 40).mean()) for image in refs])
        )
        if changed > 0.30:
            raise ValueError(
                "地图区域在镜头间明显变化，请提供固定俯视地图或用 ROI 裁出稳定区域"
            )
        target = explicit or (_autocolor(refs, bg_small) if track else None)
        mode = (
            "disabled"
            if not track
            else "explicit_color"
            if explicit
            else "moving_color"
            if target
            else "compact_motion"
        )
        del refs
        walls = _walls(background, invert, target)
        stride = max(1.0, fps / sample_fps)
        indices = sorted(
            {
                min(count - 1, round(step * stride))
                for step in range(math.ceil(count / stride))
            }
            | {count - 1}
        )
        output = []
        previous = None
        misses = 0
        if track:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        frame_idx = -1
        for idx in indices:
            best = None
            if track:
                while frame_idx < idx:
                    if not cap.grab():
                        raise ValueError(
                            f"第 {frame_idx + 1} 帧解码失败，请检查文件完整性或重新转码"
                        )
                    frame_idx += 1
                ok, image = cap.retrieve()
                if not ok:
                    raise ValueError(f"第 {idx} 帧解码失败")
                resized = small(crop(image))
                hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
                diff = _diff(resized, bg_small)
                mask = _mask(hsv, diff, target)
                candidates = []
                for conf, point, changed_fraction in _compact(
                    mask, diff, hsv.shape[:2]
                ):
                    distance = (
                        math.dist(point, previous) if previous is not None else math.inf
                    )
                    near = distance < max(5.0, min(small_wh) * 0.025) and misses <= 1
                    if changed_fraction < 0.22 and explicit is None and not near:
                        continue
                    # Neutral motion fallback can include a vanished object's footprint.
                    # Require the current candidate to differ from its local surround.
                    if target is None:
                        px, py = map(round, point)
                        coord = np.where(
                            mask[max(0, py - 3) : py + 4, max(0, px - 3) : px + 4]
                        )
                        if not len(coord[0]):
                            continue
                        radius = max(14, round(min(small_wh) * 0.10))
                        patch = resized[
                            max(0, py - radius) : py + radius + 1,
                            max(0, px - radius) : px + radius + 1,
                        ]
                        if (
                            np.max(
                                np.abs(
                                    resized[py, px].astype(float)
                                    - np.median(patch, axis=(0, 1))
                                )
                            )
                            < 22
                        ):
                            continue
                    quality = max(conf, 0.64 if explicit or near else 0.0)
                    if quality >= 0.52:
                        rank = quality + (
                            0.1 * math.exp(-distance / max(10.0, min(small_wh) * 0.09))
                            if previous is not None
                            else 0.0
                        )
                        candidates.append((rank, quality, point))
                if candidates:
                    candidates.sort(key=lambda row: row[0], reverse=True)
                    if (
                        len(candidates) == 1
                        or candidates[0][0] - candidates[1][0] > 0.045
                    ):
                        _, quality, point = candidates[0]
                        best = (point, quality)
            if best is None:
                output.append(Sample(idx / fps, None, None, 0.0))
                misses += 1
            else:
                previous, quality = best
                px, py = previous
                output.append(
                    Sample(
                        idx / fps,
                        (px + 0.5) * w / small_wh[0] - 0.5,
                        (py + 0.5) * h / small_wh[1] - 0.5,
                        round(float(quality), 3),
                    )
                )
                misses = 0
        # Purely static artwork cannot establish a time-ordered trajectory automatically.
        valid = [s for s in output if s.x is not None]
        if track and explicit is None and valid:
            span = math.hypot(
                max(s.x for s in valid) - min(s.x for s in valid),
                max(s.y for s in valid) - min(s.y for s in valid),
            )
            if len(valid) < 2 or span < max(3.0, min(w, h) * 0.008):
                output = [Sample(s.t, None, None, 0.0) for s in output]
                valid = []
        summary = {
            "detector": mode,
            "detected": len(valid),
            "sample_count": len(output),
            "coverage": round(len(valid) / len(output), 4),
            "frame_count": count,
            "mean_confidence": round(sum(s.confidence for s in valid) / len(valid), 4)
            if valid
            else None,
            "marker_hue_opencv": target[0] if target and target[1] >= 36 else None,
            "median_changed_area_fraction": round(changed, 4),
            "wall_fraction": round(float(walls.mean()), 4),
        }
        return VideoData(
            background, walls, output, fps, count / fps, (width, height), box, summary
        )
    finally:
        cap.release()


analyze_video = extract_video
