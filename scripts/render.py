"""Render synchronized, robot-centered LiDAR and occupancy-grid teaching clips."""

import argparse
import math
import os
import shutil
import subprocess
import sys
import tempfile
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path

try:
    from PIL import GifImagePlugin, Image, ImageDraw, ImageFont
except ImportError:
    raise SystemExit(
        "Install Pillow in this Python environment: python -m pip install Pillow"
    )

from world import RANGE, build_world

PAPER = "#F5F2EA"
INK = "#163431"
MUTED = "#4E655D"
PANEL = "#102E2B"
WELL = "#102622"
GRID = "#2A4941"
RAY = "#38806F"
MINT = "#8DE8BD"
FREE = "#446E60"
WALL = "#D2E9D8"
GOLD = "#F4B860"
WHITE = "#F3F5E9"

COPY = {
    "zh": {
        "project": "机器人视角",
        "hallway": "走廊",
        "warehouse": "仓库",
        "custom": "自定义场景",
        "titles": [
            "激光如何发现障碍？",
            "机器人怎样记住空间？",
            "机器人怎样找到路线？",
            "沿着已知通路前进",
            "已知地图中没有通路",
        ],
        "captions": [
            "激光遇到障碍会返回回波。亮点的位置给出障碍的方向和距离。",
            "一束光能穿过的格子标为可通行，命中处标为障碍。遮挡后方仍是未知。",
            "A* 从起点搜索到目标，只沿已知可通行格上下左右移动。",
            "机器人沿算好的路线逐格前进。激光视图随车转向，地图的方向保持固定。",
            "已知的可通行格连不到目标。机器人停在起点，地图中未知的格子仍保留。",
        ],
        "sensor": "激光回波",
        "map": "占据栅格",
        "forward": "车头朝上",
        "fixed": "地图朝向固定",
        "unknown": "未知",
        "free": "可通行",
        "wall": "障碍",
        "goal": "目标",
        "range": "量程",
        "cells": "格",
        "robot": "机器人",
    },
    "en": {
        "project": "Robot view",
        "hallway": "Hallway",
        "warehouse": "Warehouse",
        "custom": "Custom scene",
        "titles": [
            "How does a laser find a wall?",
            "How does the robot build a map?",
            "How does the robot find a route?",
            "Following the mapped route",
            "No route on the observed map",
        ],
        "captions": [
            "A beam returns when it hits an obstacle. Each bright point gives a direction and distance.",
            "Cells crossed by a beam are marked free. Its first hit marks an obstacle. Hidden cells stay unknown.",
            "A* searches from start to goal using only observed free cells and four-way moves.",
            "The robot follows the planned route. Its scan rotates with the robot while the map stays fixed.",
            "The observed free cells do not connect to the goal. The robot stays at the start and unknown cells remain unknown.",
        ],
        "sensor": "Laser returns",
        "map": "Occupancy grid",
        "forward": "Robot forward is up",
        "fixed": "World-fixed view",
        "unknown": "Unknown",
        "free": "Free",
        "wall": "Obstacle",
        "goal": "Goal",
        "range": "Range",
        "cells": "cells",
        "robot": "Robot",
    },
}


def choose_font(lang, override):
    win_fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    cjk = [
        win_fonts / "msyh.ttc",
        win_fonts / "simhei.ttf",
        "/System/Library/Fonts/PingFang.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    ]
    latin = [
        win_fonts / "segoeui.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "DejaVuSans.ttf",
    ]
    for item in (
        [override] if override else (cjk + latin if lang == "zh" else latin + cjk)
    ):
        try:
            font = ImageFont.truetype(str(item), 20)
        except OSError:
            continue
        if lang != "zh" or bytes(font.getmask("扫")) != bytes(font.getmask("障")):
            return str(item), lang
        if override:
            raise ValueError(
                "The supplied font lacks Chinese glyphs. Choose a CJK font or use --lang en."
            )
        if item in latin:
            print(
                "Chinese font unavailable; rendering English. Pass --font for Chinese.",
                file=sys.stderr,
            )
            return str(item), "en"
    raise ValueError(
        "No usable font found. Pass --font with a readable .ttf, .ttc or .otf file."
    )


@lru_cache(maxsize=512)
def sized_font(path, size):
    return ImageFont.truetype(path, size)


def stage(progress, has_route):
    if progress < 0.30:
        return 0
    if progress < 0.65:
        return 1
    if not has_route:
        return 4
    return 2 if progress < 0.80 else 3


class Painter:
    def __init__(self, world, dimensions, font, lang, scene):
        self.world = world
        self.width, self.height = dimensions
        self.scale = min(self.width, self.height) / 660
        self.font_path = font
        self.copy = COPY[lang]
        self.lang = lang
        self.scene = scene

    def text(self, xy, words, size, color, limit, anchor="lm"):
        size = max(1, round(size))
        font = sized_font(self.font_path, size)
        length = font.getlength(words)
        if length > limit:
            font = sized_font(self.font_path, max(1, int(size * limit / length)))
        self.draw.text(xy, words, font=font, fill=color, anchor=anchor)

    def robot(self, x, y, heading, size):
        tip = (x + math.cos(heading) * size, y + math.sin(heading) * size)
        wings = [
            (
                x + math.cos(heading + turn) * size * 0.78,
                y + math.sin(heading + turn) * size * 0.78,
            )
            for turn in (-2.35, 2.35)
        ]
        self.draw.polygon(
            [tip, *wings], fill=MINT, outline=WELL, width=max(1, round(size * 0.10))
        )

    def panel(self, box, title, tag):
        x, y, right, bottom = box
        s, width = self.scale, right - x
        d = self.draw
        d.rounded_rectangle(box, radius=round(14 * s), fill=PANEL)
        pad = 19 * s
        self.text((x + pad, y + 25 * s), title, 20 * s, WHITE, width * 0.46)
        self.text((right - pad, y + 25 * s), tag, 13 * s, MINT, width * 0.42, "rm")
        d.line(
            (x + pad, y + 46 * s, right - pad, y + 46 * s),
            fill=GRID,
            width=max(1, round(s)),
        )
        return x + pad, y + 55 * s, right - pad, bottom - 38 * s

    def sensor_panel(self, box, frame):
        c, s = self.copy, self.scale
        left, top, right, bottom = self.panel(box, c["sensor"], c["forward"])
        cx, cy = (left + right) / 2, (top + bottom) / 2
        radius = min(right - left, bottom - top) * 0.47
        reach = RANGE
        d = self.draw
        d.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill=WELL)
        for fraction in (0.25, 0.50, 0.75, 1):
            r = radius * fraction
            d.ellipse(
                (cx - r, cy - r, cx + r, cy + r), outline=GRID, width=max(1, round(s))
            )
        d.line((cx - radius, cy, cx + radius, cy), fill=GRID)
        d.line((cx, cy - radius, cx, cy + radius), fill=GRID)
        co, si = math.cos(frame.heading), math.sin(frame.heading)
        hits = []
        for ex, ey, hit in frame.rays:
            dx, dy = ex - frame.pose[0], ey - frame.pose[1]
            rx = cx + (-dx * si + dy * co) * radius / reach
            ry = cy - (dx * co + dy * si) * radius / reach
            d.line((cx, cy, rx, ry), fill=RAY if hit else GRID, width=max(1, round(s)))
            if hit:
                hits.append((rx, ry))
        dot = max(1, 1.8 * s)
        for rx, ry in hits:
            d.ellipse((rx - dot, ry - dot, rx + dot, ry + dot), fill=MINT)
        self.robot(cx, cy, -math.pi / 2, 10 * s)
        self.text(
            (left, box[3] - 20 * s),
            f"{c['range']}  {reach:g} {c['cells']}",
            13 * s,
            WHITE,
            right - left,
        )

    def map_panel(self, box, frame):
        c, s = self.copy, self.scale
        left, top, right, bottom = self.panel(box, c["map"], c["fixed"])
        world = self.world
        cell = min((right - left) / world.width, (bottom - top) / world.height)
        x = (left + right - world.width * cell) / 2
        y = (top + bottom - world.height * cell) / 2
        d = self.draw

        def center(pos):
            return (x + (pos[0] + 0.5) * cell, y + (pos[1] + 0.5) * cell)

        d.rectangle(
            (x, y, x + world.width * cell, y + world.height * cell),
            fill=WELL,
            outline=GRID,
        )
        for cells, color in ((frame.free, FREE), (frame.occupied, WALL)):
            for col, row in cells:
                d.rectangle(
                    (
                        x + col * cell,
                        y + row * cell,
                        x + (col + 1) * cell,
                        y + (row + 1) * cell,
                    ),
                    fill=color,
                )
        if cell >= 4:
            for col in range(world.width + 1):
                d.line(
                    (x + col * cell, y, x + col * cell, y + world.height * cell),
                    fill=GRID,
                )
            for row in range(world.height + 1):
                d.line(
                    (x, y + row * cell, x + world.width * cell, y + row * cell),
                    fill=GRID,
                )
        if len(frame.route) > 1:
            d.line(
                [center(p) for p in frame.route],
                fill=GOLD,
                width=max(2, round(cell * 0.22)),
                joint="curve",
            )
        gx, gy = center(world.goal)
        r = max(2, cell * 0.35)
        d.polygon(
            [(gx, gy - r), (gx + r, gy), (gx, gy + r), (gx - r, gy)],
            fill=GOLD,
            outline=INK,
        )
        self.robot(
            x + frame.pose[0] * cell,
            y + frame.pose[1] * cell,
            frame.heading,
            max(3, cell * 0.54),
        )
        items = [("unknown", WELL), ("free", FREE), ("wall", WALL), ("goal", GOLD)]
        dx = (right - left) / len(items)
        base = box[3] - 20 * s
        for i, (key, color) in enumerate(items):
            lx = left + i * dx
            unit = max(2, 4 * s)
            if key == "goal":
                d.polygon(
                    [
                        (lx, base),
                        (lx + unit, base - unit),
                        (lx + unit * 2, base),
                        (lx + unit, base + unit),
                    ],
                    fill=color,
                )
            else:
                d.rectangle(
                    (lx, base - unit, lx + unit * 2, base + unit),
                    fill=color,
                    outline=RAY,
                )
            self.text(
                (lx + unit * 2 + 5 * s, base),
                c[key],
                13 * s,
                WHITE,
                dx - unit * 2 - 7 * s,
            )

    def subtitle(self, text, left, top, right, bottom):
        size = max(1, round(21 * self.scale))
        font = sized_font(self.font_path, size)
        sep = "" if self.lang == "zh" else " "
        tokens = list(text) if self.lang == "zh" else text.split()
        lines = [""]
        for token in tokens:
            candidate = lines[-1] + sep + token if lines[-1] else token
            if lines[-1] and font.getlength(candidate) > right - left:
                lines.append(token)
            else:
                lines[-1] = candidate
        line_h = min(size * 1.48, (bottom - top) / len(lines))
        mid = (top + bottom - line_h * (len(lines) - 1)) / 2
        for i, line in enumerate(lines):
            self.text(
                (left, mid + i * line_h),
                line,
                min(size, line_h * 0.8),
                INK,
                right - left,
            )

    def image(self, t, duration):
        frame = self.world.frame(t)
        w, h, s, c = self.width, self.height, self.scale, self.copy
        image = Image.new("RGB", (w, h), PAPER)
        self.draw = d = ImageDraw.Draw(image)
        margin = 28 * s
        header = 112 * s
        foot = h - 94 * s
        phase = stage(t, bool(self.world.route))
        self.text(
            (margin, 31 * s),
            c["project"] + "  /  " + c[self.scene],
            16 * s,
            MUTED,
            (w - 2 * margin) * 0.66,
        )
        self.text(
            (w - margin, 31 * s),
            f"{t * duration:04.1f} / {duration:g} s",
            15 * s,
            MUTED,
            w * 0.27,
            "rm",
        )
        self.text((margin, 77 * s), c["titles"][phase], 40 * s, INK, w - 2 * margin)
        gap = 14 * s
        if w >= h * 1.12:
            split = w * 0.48
            boxes = [
                (margin, header, split - gap / 2, foot),
                (split + gap / 2, header, w - margin, foot),
            ]
        else:
            split = (header + foot) / 2
            boxes = [
                (margin, header, w - margin, split - gap / 2),
                (margin, split + gap / 2, w - margin, foot),
            ]
        self.sensor_panel(boxes[0], frame)
        self.map_panel(boxes[1], frame)
        self.subtitle(
            c["captions"][phase], margin, foot + 6 * s, w - margin, h - 22 * s
        )
        line_y = h - 11 * s
        d.line(
            (margin, line_y, w - margin, line_y),
            fill="#CCD4C8",
            width=max(2, round(3 * s)),
        )
        d.line(
            (margin, line_y, margin + (w - 2 * margin) * t, line_y),
            fill=MUTED,
            width=max(2, round(3 * s)),
        )
        return image


def gif_palette():
    from PIL import ImageColor

    base = [
        ImageColor.getrgb(color)
        for color in (
            PAPER,
            INK,
            MUTED,
            PANEL,
            WELL,
            GRID,
            RAY,
            MINT,
            FREE,
            WALL,
            GOLD,
            WHITE,
            "#CCD4C8",
        )
    ]
    colors = list(base)
    for bg in (base[0], base[3]):
        for fg in base:
            for weight in (0.15, 0.30, 0.45, 0.60, 0.75, 0.88):
                colors.append(
                    tuple(round(a + (b - a) * weight) for a, b in zip(bg, fg))
                )
    palette = Image.new("P", (1, 1))
    flat = [v for rgb in colors for v in rgb]
    palette.putpalette(flat + [0] * (768 - len(flat)))
    return palette


def write_gif(path, frames, fps):
    palette = gif_palette()
    with path.open("wb") as out:
        for i, frame in enumerate(frames):
            indexed = frame.quantize(palette=palette, dither=Image.Dither.NONE)
            if i == 0:
                header, _ = GifImagePlugin.getheader(
                    indexed, info={"loop": 0, "optimize": False}
                )
                out.writelines(header)
            ticks = round((i + 1) * 100 / fps) - round(i * 100 / fps)
            out.writelines(GifImagePlugin.getdata(indexed, duration=ticks * 10))
        out.write(b";")


def write_mp4(path, frames, size, fps, executable):
    binary = shutil.which(executable)
    if not binary:
        raise ValueError(
            "MP4 needs FFmpeg. Install ffmpeg, pass --ffmpeg PATH, or choose .gif."
        )
    width, height = size
    command = [
        binary,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{width}x{height}",
        "-framerate",
        str(fps),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with (
        tempfile.TemporaryFile() as errors,
        subprocess.Popen(command, stdin=subprocess.PIPE, stderr=errors) as process,
    ):
        try:
            for frame in frames:
                process.stdin.write(frame.tobytes())
            process.stdin.close()
        except BrokenPipeError:
            pass
        except BaseException:
            process.kill()
            raise
        if process.wait():
            errors.seek(0)
            raise ValueError(
                "FFmpeg: " + errors.read().decode(errors="replace").strip()
            )


def timestamp(seconds):
    ms = round(seconds * 1000)
    return (
        f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}"
    )


def subtitles(path, duration, frame_count, fps, captions, has_route):
    # Changes begin on the first rendered frame that actually shows the cue.
    starts = []
    for i in range(frame_count):
        phase = stage(i / (frame_count - 1), has_route)
        if not starts or phase != starts[-1][1]:
            starts.append((i / fps, phase))
    entries = []
    for index, (start, phase) in enumerate(starts):
        end = starts[index + 1][0] if index + 1 < len(starts) else duration
        entries.append(
            f"{index + 1}\n{timestamp(start)} --> {timestamp(end)}\n{captions[phase]}\n"
        )
    path.write_text("\n".join(entries), encoding="utf-8")


def dimensions(value):
    try:
        width, height = map(int, value.lower().split("x"))
    except (ValueError, TypeError):
        raise argparse.ArgumentTypeError("Use WIDTHxHEIGHT, e.g. 1280x720.")
    if not (
        240 <= min(width, height) <= max(width, height) <= 4096
        and 0.45 <= width / height <= 2.25
    ):
        raise argparse.ArgumentTypeError(
            "Both dimensions must be 240–4096, aspect ratio 0.45–2.25."
        )
    return width, height


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    scenes = parser.add_mutually_exclusive_group()
    scenes.add_argument("--scene", choices=["hallway", "warehouse"], default="hallway")
    scenes.add_argument(
        "--map", dest="map_file", type=Path, help="UTF-8 ASCII floor plan"
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="MP4, animated GIF or PNG still"
    )
    parser.add_argument(
        "--duration", type=float, default=12, help="duration in seconds"
    )
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--size", type=dimensions, default=(1280, 720))
    parser.add_argument(
        "--portrait", action="store_true", help="put the shorter dimension first"
    )
    parser.add_argument("--lang", choices=["zh", "en"], default="zh")
    parser.add_argument("--font", help="TTF, OTF or TTC font file")
    parser.add_argument(
        "--srt", type=Path, help="optional external captions for a clip"
    )
    parser.add_argument("--ffmpeg", default="ffmpeg", help="FFmpeg executable or path")
    parser.add_argument(
        "--force", action="store_true", help="replace existing requested outputs"
    )
    args = parser.parse_args()
    if (
        not math.isfinite(args.duration)
        or args.duration <= 0
        or not 1 <= args.fps <= 60
    ):
        parser.error(
            "Duration must be positive and finite, and FPS must be between 1 and 60."
        )
    if args.portrait:
        args.size = tuple(sorted(args.size))
    ext = args.output.suffix.lower()
    if ext not in (".png", ".mp4", ".gif"):
        parser.error("--output accepts .mp4, .gif or .png")
    if ext != ".png" and round(args.fps * args.duration) < 2:
        parser.error(
            "A clip must contain at least two frames. Increase --duration or --fps."
        )
    if ext == ".mp4" and any(x % 2 for x in args.size):
        parser.error("H.264 video needs even width and height.")
    if args.srt and (ext == ".png" or args.srt.suffix.lower() != ".srt"):
        parser.error("--srt requires a clip and a .srt destination.")
    return args


def main():
    args = parse_args()
    paths = [args.output] + ([args.srt] if args.srt else [])
    for target in paths:
        if target.is_dir() or (target.exists() and not args.force):
            raise ValueError(
                f"Destination already exists: {target}. Use --force to replace a file."
            )
        if args.map_file and target.resolve() == args.map_file.resolve():
            raise ValueError("Output path conflicts with input map.")
    font, lang = choose_font(args.lang, args.font)
    world = build_world(scene=args.scene, map_file=args.map_file)
    painter = Painter(
        world, args.size, font, lang, "custom" if args.map_file else args.scene
    )
    count = max(2, round(args.duration * args.fps))
    duration = count / args.fps
    frames = (painter.image(i / (count - 1), duration) for i in range(count))
    with ExitStack() as stack:
        staging = []
        for dest in paths:
            dest.parent.mkdir(parents=True, exist_ok=True)
            folder = stack.enter_context(tempfile.TemporaryDirectory(dir=dest.parent))
            staging.append(Path(folder) / dest.name)
        ext = args.output.suffix.lower()
        if ext == ".png":
            painter.image(0.85, args.duration).save(staging[0], format="PNG")
        elif ext == ".gif":
            write_gif(staging[0], frames, args.fps)
        else:
            write_mp4(staging[0], frames, args.size, args.fps, args.ffmpeg)
        if args.srt:
            subtitles(
                staging[1],
                duration,
                count,
                args.fps,
                COPY[lang]["captions"],
                bool(world.route),
            )
        for source, dest in zip(staging, paths):
            if args.force:
                os.replace(source, dest)
            elif os.name == "nt":
                os.rename(source, dest)
            else:
                os.link(source, dest)
    for path in paths:
        print(path.resolve())


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as err:
        raise SystemExit(str(err))
