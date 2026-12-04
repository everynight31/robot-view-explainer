"""Full-frame chapter edit for a fixed-map navigation recording."""

from __future__ import annotations

import math
from bisect import bisect_right
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from cinematic_map import MapLayers
from cinematic_scene import SCAN_BEAMS, Scene
from PIL import Image, ImageDraw, ImageFont, ImageOps

# Each chapter has its own camera shot in Scene; these durations also drive speech.
ORDER = (
    ("robot", "机器人视角", 5),
    ("scan", "扫描", 5),
    ("map", "建图", 5),
    ("cost", "障碍膨胀", 5),
    ("field", "距离场", 6),
    ("route", "路径回放", 8),
)
WHITE = (239, 247, 249)
MUTED = (153, 178, 190)
CYAN = (126, 227, 246)
GOLD = (255, 220, 141)
PINK = (248, 146, 183)


def cue_lines(report, valid_goal):
    static = report["mode"] == "static_trace"
    ref = bool(report["reference"]["path_xy_px"])
    metrics = report["metrics"]
    measured = metrics.get("observed_length", 0.0)
    projected = report["reference"].get("length") or 0.0
    ratio = round((measured / projected - 1) * 100) if projected else 0
    complete = not static and metrics["available_samples"] == metrics["sample_count"]
    return [
        (
            ("这台机器人，", "怎么绕过障碍", "？")
            if not static
            else ("这张地图里，", "哪条路", "能走通？")
        ),
        (
            ("沿着", "原片标记", "，找到它的位置。")
            if not static
            else ("把画好的", "彩色路线", "提取出来。")
        ),
        (
            ("从机器人这里", "发出射线", "。")
            if not static
            else ("沿着可见路线，", "查看障碍", "的位置。")
        ),
        (
            ("光束撞上墙，", "回波点", "就留在这里。")
            if not static
            else ("路线的拐角，", "贴着轮廓", "显现出来。")
        ),
        ("在俯视图上，", "提取障碍", "的轮廓。"),
        ("把墙体抬高，", "通道", "就显出来了。"),
        ("沿着墙边，", "一圈圈", "往外扩。"),
        ("颜色不同，留给车身的", "余量", "也不同。"),
        (
            ("从终点出发，", "每次扩一格", "。")
            if valid_goal
            else ("把所有分支", "铺回地图", "。")
            if static
            else ("在这张图上，", "检查连通区域", "。")
        ),
        (
            ("离终点越远，", "地形越高", "。")
            if valid_goal
            else ("静态线条保留形状，", "没有先后顺序", "。")
            if static
            else ("断开的区域，", "保留空白", "。")
        ),
        (
            ("亮线画出它", "实际走过", "的路线。")
            if not static
            else ("亮线描出原片里的", "完整路线", "。")
        ),
        (
            ("这次观测路线，比对照", "长了百分之" + chinese_number(ratio), "。")
            if ref and complete and 1 <= ratio <= 99
            else ("青色虚线是", "A 星搜索", "给出的对照。")
            if ref
            else ("交叉和转弯，都留在", "原来的位置", "。")
        ),
    ]


def chinese_number(n):
    digits = "零一二三四五六七八九"
    if n < 10:
        return digits[n]
    return (
        (digits[n // 10] if n >= 20 else "") + "十" + (digits[n % 10] if n % 10 else "")
    )


def script(duration, lines, compact=False):
    shots = []
    cues = []
    cursor = 0.0
    for i, (stage, title, span) in enumerate(ORDER):
        start = cursor
        cursor += span * duration / 34
        shots.append((stage, title, start, cursor))
        if compact:
            cues.append((start, cursor, lines[2 * i + 1]))
        else:
            midpoint = (start + cursor) / 2
            cues.extend(
                [(start, midpoint, lines[2 * i]), (midpoint, cursor, lines[2 * i + 1])]
            )
    return shots, cues


def choose_font(custom, bold=False, mono=False):
    if custom and not mono:
        return str(custom)
    paths = (
        [
            "C:/Windows/Fonts/consola.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "/System/Library/Fonts/Menlo.ttc",
        ]
        if mono
        else [
            "C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc",
            "/System/Library/Fonts/PingFang.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-"
            + ("Bold" if bold else "Regular")
            + ".ttc",
            "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        ]
    )
    return next(
        (p for p in paths if Path(p).is_file()), str(custom) if custom else None
    )


class Titles:
    def __init__(self, size, custom):
        self.w, self.h = size
        self.s = min(self.w / 720, self.h / 1000)
        self.reg = choose_font(custom)
        self.bold = choose_font(custom, True) or self.reg
        self.mono = choose_font(custom, mono=True) or self.reg
        if not self.reg:
            raise ValueError("请用 --font 指定中文字体")
        y = np.arange(self.h) / self.h
        shade = np.maximum(
            0.55 * np.clip((0.245 - y) / 0.23, 0, 1),
            0.74 * np.clip((y - 0.72) / 0.23, 0, 1),
        )
        self.atmosphere = np.asarray(1 - shade, dtype=np.float32)[:, None, None]

    def n(self, value):
        return max(1, round(value * self.s))

    @lru_cache(maxsize=32)
    def font(self, face, px):
        return ImageFont.truetype(face, self.n(px))

    def label(self, d, x, y, text, role, px, color, anchor="lt", stroke=False):
        d.text(
            (int(x), int(y)),
            text,
            font=self.font(role, px),
            fill=color,
            anchor=anchor,
            stroke_width=self.n(1) if stroke else 0,
            stroke_fill=(9, 13, 19),
        )

    def subtitle(self, d, text):
        frag = []
        for k, part in enumerate(text):
            for ch in part:
                frag.append((ch, GOLD if k == 1 else WHITE))
        f = self.font(self.bold, 40)
        max_width = self.w - self.n(88)
        width = lambda seq: sum(f.getlength(ch) for ch, col in seq)
        if width(frag) > max_width:
            target = width(frag) / 2
            candidates = [
                i for i in range(1, len(frag)) if frag[i][0] not in "？。，！、"
            ]
            fitting = [
                i
                for i in candidates
                if max(width(frag[:i]), width(frag[i:])) <= max_width
            ]
            punctuation = [i for i in fitting if frag[i - 1][0] in "，。？！"]
            words = [
                i for i in fitting if i in (len(text[0]), len(text[0]) + len(text[1]))
            ]
            cut = min(
                punctuation or words or fitting or candidates,
                key=lambda i: abs(width(frag[:i]) - target),
            )
            rows = [frag[:cut], frag[cut:]]
        else:
            rows = [frag]
        baseline = self.h * 0.865 - (len(rows) - 1) * self.n(48) * 0.5
        for row in rows:
            x = (self.w - width(row)) / 2
            for ch, color in row:
                d.text(
                    (round(x), round(baseline)),
                    ch,
                    anchor="lm",
                    font=f,
                    fill=color,
                    stroke_width=self.n(1.5),
                    stroke_fill=(13, 16, 22),
                )
                x += f.getlength(ch)
            baseline += self.n(49)

    def apply(
        self,
        frame,
        shot_idx,
        title,
        t,
        duration,
        cue,
        metric,
        detail,
        chart,
        inset,
        lens_note,
        annotation=None,
    ):
        w, h = self.w, self.h
        rgb = np.asarray(frame, dtype=np.uint8)
        image = Image.fromarray((rgb * self.atmosphere).astype(np.uint8))
        d = ImageDraw.Draw(image)
        x = self.n(42)
        y = round(h * 0.066)
        # The chapter header stays still as the camera moves under it.
        d.line((x, y, x, y + self.n(46)), fill=CYAN, width=self.n(3))
        self.label(
            d, x + self.n(16), y + self.n(2), f"{shot_idx + 1:02}", self.mono, 30, CYAN
        )
        self.label(d, x + self.n(78), y - 1, title, self.bold, 42, WHITE)
        self.label(
            d,
            w - x,
            y + self.n(11),
            f"{int(t) // 60:02d}:{int(t) % 60:02d}",
            self.mono,
            21,
            MUTED,
            "rt",
        )
        y2 = y + self.n(72)
        self.label(d, x, y2, detail, self.reg, 19, MUTED)
        self.label(
            d,
            x,
            y2 + self.n(32),
            metric,
            self.mono if metric.isascii() else self.bold,
            32,
            WHITE,
        )
        if chart is not None and len(chart) > 1:
            values = np.clip(np.asarray(chart, dtype=float), 0, 1)
            cw, ch = self.n(160), self.n(31)
            px, py = x, y2 + self.n(84)
            d.line((px, py + ch, px + cw, py + ch), fill=(57, 83, 93), width=1)
            pts = [
                (px + i * cw / (len(values) - 1), py + (1 - v) * ch)
                for i, v in enumerate(values)
            ]
            d.line(pts, fill=CYAN, width=self.n(2))
        if inset is not None:
            thumb = ImageOps.contain(
                inset, (self.n(157), self.n(95)), method=Image.Resampling.BILINEAR
            )
            ix = w - x - thumb.width
            iy = y2
            image.paste(thumb, (ix, iy))
            d.rectangle(
                (ix - 1, iy - 1, ix + thumb.width, iy + thumb.height),
                outline=(80, 110, 123),
            )
            self.label(
                d,
                w - x,
                iy + thumb.height + self.n(5),
                "原片地图",
                self.reg,
                14,
                MUTED,
                "rt",
            )
        self.label(d, x, h * 0.788, lens_note, self.reg, 18, CYAN)
        if annotation is not None:
            (ax, ay), text = annotation
            if self.n(20) < ax < w - self.n(20) and h * 0.28 < ay < h * 0.72:
                direction = 1 if ax < w * 0.58 else -1
                ex = int(ax + direction * self.n(25))
                ey = int(ay - self.n(33))
                d.line(
                    [(int(ax), int(ay)), (ex, ey), (ex + direction * self.n(9), ey)],
                    fill=GOLD,
                    width=self.n(1),
                )
                self.label(
                    d,
                    ex + direction * self.n(14),
                    ey,
                    text,
                    self.reg,
                    18,
                    WHITE,
                    "lm" if direction > 0 else "rm",
                    True,
                )
        self.subtitle(d, cue)
        pad = x
        by = round(h * 0.947)
        spans = np.array([z[2] for z in ORDER]) / 34
        current = 0.0
        for k, span in enumerate(spans):
            a = pad + round(current * (w - 2 * pad))
            b = pad + round((current + span) * (w - 2 * pad)) - self.n(5)
            d.line((a, by, b, by), fill=(53, 65, 75), width=self.n(3))
            fill = max(0.0, min(1.0, (t / duration - current) / span))
            if fill > 0:
                d.line(
                    (a, by, a + (b - a) * fill, by),
                    fill=(CYAN if k == shot_idx else (98, 139, 150)),
                    width=self.n(3),
                )
            current += span
        return image


class Opening:
    def __init__(self, path, length):
        self.video = cv2.VideoCapture(str(path))
        self.fps = self.video.get(cv2.CAP_PROP_FPS)
        count = self.video.get(cv2.CAP_PROP_FRAME_COUNT)
        if not self.video.isOpened() or self.fps <= 0 or count < 1:
            self.video.release()
            raise ValueError("实拍片头未能解码")
        self.stop = min(length, count / self.fps)
        self.last = -1
        self.rgb = None

    def blend(self, scene, t):
        if t >= self.stop:
            return scene
        goal = int(t * self.fps)
        while self.last < goal:
            ok, frame = self.video.read()
            if not ok:
                return scene
            self.rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            self.last += 1
        shot = ImageOps.fit(
            Image.fromarray(self.rgb),
            (scene.shape[1], scene.shape[0]),
            method=Image.Resampling.BILINEAR,
        )
        a = min(1.0, (self.stop - t) / min(0.45, self.stop * 0.4))
        return cv2.addWeighted(np.asarray(shot), a, scene, 1 - a, 0)


def pose_at(times, points, t):
    i = max(0, bisect_right(times, t) - 1)
    a = points[i]
    heading = None
    if a is None:
        return i, None, None
    b = points[min(i + 1, len(points) - 1)]
    if b is not None and times[i] < t and i + 1 < len(times):
        fraction = min(1.0, (t - times[i]) / (times[i + 1] - times[i]))
        current = tuple(a[k] + (b[k] - a[k]) * fraction for k in (0, 1))
    else:
        current = a
    # A stopped robot retains its most recent observable heading within this segment.
    for j in range(i, min(i + 1, len(points) - 1) + 1):
        if (
            j + 1 < len(points)
            and points[j] is not None
            and points[j + 1] is not None
            and math.dist(points[j], points[j + 1]) > 1
        ):
            heading = math.atan2(
                points[j + 1][1] - points[j][1], points[j + 1][0] - points[j][0]
            )
            return i, current, heading
    for j in range(i, 0, -1):
        if points[j - 1] is None:
            break
        if math.dist(points[j], points[j - 1]) > 1:
            heading = math.atan2(
                points[j][1] - points[j - 1][1], points[j][0] - points[j - 1][0]
            )
            break
    return i, current, heading


def render_film(
    args, capture, reader, report, static_path, endpoints, destination, encode
):
    static = report["mode"] == "static_trace"
    wall = capture["walls"]
    times = capture["times"]
    points = capture["points"]
    ref = report["reference"]["path_xy_px"]
    target = endpoints[-1] if endpoints and not static else None
    model = MapLayers(wall, goal=target)
    scene = Scene(wall, model, size=args.size)
    ui = Titles(args.size, args.font)
    stats = model.stats
    valid_goal = stats["goal_steps_max"] is not None and stats["goal_steps_max"] > 0
    count = max(2, round(args.duration * args.fps))
    length = count / args.fps
    lines = cue_lines(report, valid_goal)
    shots, cues = script(length, lines, compact=length < 22)
    shot_starts = [q[2] for q in shots]
    cue_starts = [q[0] for q in cues]
    audio_path = None
    audio_status = {"mode": "silent"}
    if not args.silent:
        from cinematic_audio import build_audio

        audio_path = Path(destination).with_name("mix.wav")
        audio_status = build_audio(
            [(a, b, "".join(parts)) for a, b, parts in cues],
            length,
            audio_path,
            narration=args.narration,
            voice=args.voice,
            ffmpeg=args.ffmpeg,
        )
    valid = [i for i, p in enumerate(points) if p is not None]
    base = valid[0] if valid else 0
    anchor_time = times[base]
    last_source = times[-1]
    probe_count = SCAN_BEAMS
    w, h = wall.shape[1], wall.shape[0]
    unit = report["metrics"]["unit"]
    total = report["metrics"].get("line_length" if static else "observed_length", 0.0)
    note = (
        "底盘结构示意",
        "根据地图重演扫描",
        "由原片轮廓重建 · 高度示意",
        "障碍距离变换 · 示意安全带",
        "以回放终点计算 · 四邻域波前",
        "原片轨迹   /   A* 离线对照" if ref else "原片轨迹",
    )

    @lru_cache(maxsize=64)
    def scan_profile(sample_index):
        p = points[sample_index]
        if p is None:
            return None
        rays, hits = model.rays(p, count=probe_count)
        if len(rays) != probe_count:
            return None
        return np.linalg.norm(rays - np.array(p), axis=1) / max(1.0, min(w, h) * 0.46)

    opening = (
        Opening(args.intro_video, shots[0][3] * 0.48) if args.intro_video else None
    )

    def frames():
        for frame_index in range(count):
            t = frame_index / args.fps
            chapter = min(len(shots) - 1, bisect_right(shot_starts, t) - 1)
            stage, title, start, stop = shots[chapter]
            u = min(1.0, (t - start) / max(1 / args.fps, stop - start - 1 / args.fps))
            shot = stage
            label = note[chapter]
            if static:
                source_time = last_source
                i = len(times) - 1
                current = heading = None
                trail = static_path
                if stage in ("robot", "scan"):
                    shot = "map"
                    title = "原片路线" if stage == "robot" else "轮廓"
                    label = "从原片读取线形 · 方向未知"
            else:
                source_time = last_source * u if stage == "route" else anchor_time
                i, current, heading = pose_at(times, points, source_time)
                if stage == "route":
                    trail = points[: i + 1]
                    if current is not None and current != points[i]:
                        trail = trail + [current]
                else:
                    trail = ()
            if stage == "field" and not valid_goal:
                shot = "map"
                title = "连通区域"
                label = "地图连通性 · 无可用波前"
            rgb = scene.frame(
                shot,
                u,
                t,
                trail,
                current,
                ref if stage == "route" else (),
                heading=heading,
            )
            if opening is not None and chapter == 0:
                rgb = opening.blend(np.asarray(rgb), t)
            chart = None
            inset = None
            if stage == "robot":
                detail = "原片地图尺寸"
                metric = f"{w} x {h} px"
            elif stage == "scan" and not static:
                detail = "示意扫描 / 射线数"
                metric = f"{probe_count} 束"
                profile = scan_profile(i)
                if profile is not None:
                    head = int((t * 1.5 % (2 * math.pi)) * probe_count / (2 * math.pi))
                    chart = np.roll(profile, -head)
            elif stage == "map" or (stage == "scan" and static):
                detail = "原片障碍像素占比"
                metric = f"{100 * float(wall.mean()):.1f}%"
                inset = reader.at(
                    capture["last_index"] if static else capture["indices"][i]
                )
            elif stage == "cost":
                detail = "膨胀半径 / 地图像素"
                metric = f"{stats['inflation_px']:.1f} px"
            elif stage == "field":
                detail = "可达区域 / 最大步数" if valid_goal else "栅格尺寸"
                metric = (
                    f"{stats['goal_steps_max']} 步"
                    if valid_goal
                    else f"{model.cols} x {model.rows}"
                )
            else:
                detail = "整条可见路线" if static else "原片回放时间"
                metric = (
                    f"{total:.1f} {unit}"
                    if static
                    else f"{source_time:05.2f} / {capture['duration']:.2f} s"
                )
                inset = reader.at(
                    capture["last_index"] if static else capture["indices"][i]
                )
                if current is None and not static:
                    label = "原片标记缺失 · 轨迹在此断开"
            cue = cues[max(0, bisect_right(cue_starts, t) - 1)][2]
            yield ui.apply(
                rgb,
                chapter,
                title,
                t,
                length,
                cue,
                metric,
                detail,
                chart,
                inset,
                label,
                scene.annotation,
            )

    try:
        encode(
            frames(), destination, args.size, args.fps, args.ffmpeg, audio=audio_path
        )
    finally:
        if opening is not None:
            opening.video.release()
    return {
        "duration_s": length,
        "fps": args.fps,
        "frame_count": count,
        "size": args.size,
        "chapters": [
            {
                "shot": s,
                "title": (
                    "连通区域"
                    if s == "field" and not valid_goal
                    else "原片路线"
                    if static and s == "robot"
                    else "轮廓"
                    if static and s == "scan"
                    else title
                ),
                "start_s": round(a, 4),
                "end_s": round(b, 4),
            }
            for s, title, a, b in shots
        ],
        "captions": [
            {"start_s": round(a, 4), "end_s": round(b, 4), "text": "".join(txt)}
            for a, b, txt in cues
        ],
        "map_layers": stats,
        "scan_ray_count": probe_count if not static else 0,
        "audio": audio_status,
        "opening": args.intro_video.name
        if args.intro_video
        else "illustrative_chassis",
        "data_note": "三维底盘、扫描与墙高为示意。地图和观测路径取自输入视频，膨胀与波前在提取的网格上另行计算。",
    }
