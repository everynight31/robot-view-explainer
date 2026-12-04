"""Import a fixed-map robot recording and export a perspective explainer and measurement JSON."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from bisect import bisect_right
from contextlib import contextmanager
from itertools import pairwise
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
from perspective import Perspective, plan_reference
from PIL import Image, ImageDraw, ImageFont, ImageOps
from trace_input import read_trace
from video_input import analyze_video


def dimensions(value):
    try:
        width, height = (int(v) for v in value.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError("画幅格式如 1280x720") from None
    if not (
        480 <= width <= 3840
        and 480 <= height <= 3840
        and width % 2 == 0
        and height % 2 == 0
    ):
        raise argparse.ArgumentTypeError("宽和高应为 480–3840 之间的偶数")
    return width, height


def roi_value(value):
    try:
        x, y, w, h = (int(v) for v in value.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(
            "ROI 格式为 x,y,width,height，单位为原片像素"
        ) from None
    if min(x, y) < 0 or min(w, h) <= 0:
        raise argparse.ArgumentTypeError("ROI 需要非负原点与正宽高")
    return x, y, w, h


def encoder_path(explicit):
    if explicit:
        return explicit
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        raise ValueError(
            "需要 FFmpeg。安装 requirements.txt 中的 imageio-ffmpeg，或传入 --ffmpeg。"
        ) from None


def fonts(path, scale):
    candidates = (
        [path]
        if path
        else [
            "C:/Windows/Fonts/msyh.ttc",
            "/System/Library/Fonts/PingFang.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf",
            "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        ]
    )
    for item in candidates:
        if item and Path(item).is_file():
            return {
                k: ImageFont.truetype(str(item), max(9, round(v * scale)))
                for k, v in {
                    "title": 36,
                    "section": 23,
                    "body": 21,
                    "small": 17,
                }.items()
            }
    raise ValueError(
        "请用 --font 指定可读中文的 TTF / TTC / OTF 字体，例如 Noto Sans CJK。"
    )


def paint_text(painter, pos, text, font, color, anchor="lm"):
    painter.text(pos, text, font=font, fill=color, anchor=anchor)


def report_for(samples, points, image_size, scale_m):
    unit = "m" if scale_m is not None else "px"
    scale = scale_m / image_size[0] if scale_m is not None else 1.0
    distance = 0.0
    durations = 0.0
    cumulative = []
    entries = []
    previous = None
    for stamp, point in zip(samples, points):
        if previous and point is not None:
            distance += math.dist(previous[1], point) * scale
            durations += stamp - previous[0]
        previous = (stamp, point) if point is not None else None
        cumulative.append(distance)
        entries.append(
            {
                "t_s": round(stamp, 5),
                "xy_px": None if point is None else [round(float(v), 3) for v in point],
            }
        )
    values = {
        "unit": unit,
        "observed_length": round(distance, 3),
        "observed_time_s": round(durations, 3),
        "mean_speed": round(distance / durations, 3) if durations else None,
        "available_samples": sum(p is not None for p in points),
        "sample_count": len(points),
    }
    return cumulative, entries, values


class Layout:
    paper = "#f7f5ef"
    ink = "#142d36"
    subtle = "#49616b"
    track = "#d45a36"
    reference = "#217c85"

    def __init__(self, output_size, font):
        self.size = output_size
        w, h = output_size
        self.k = min(w / 1280, h / 720)
        self.fonts = fonts(font, self.k)
        self.margin = self.px(34)
        self.top = self.px(128)
        self.bottom = h - self.px(130)
        self.left_width = round((w - 2 * self.margin - self.px(22)) * 0.60)
        self.right_x = self.margin + self.left_width + self.px(22)
        self.right_width = w - self.margin - self.right_x
        self.panel_height = self.bottom - self.top

    def px(self, n):
        return round(n * self.k)

    def card(
        self,
        perspective,
        raw_image,
        history,
        current,
        reference,
        stamp,
        duration,
        metric,
        unit,
        subtitle,
        static=False,
    ):
        w, h = self.size
        out = Image.new("RGB", self.size, self.paper)
        d = ImageDraw.Draw(out)
        m = self.margin
        f = self.fonts
        paint_text(d, (m, self.px(46)), "机器人路径解析", f["title"], self.ink)
        paint_text(
            d,
            (w - m, self.px(46)),
            f"{stamp:05.2f} / {duration:05.2f} s",
            f["section"],
            self.subtle,
            "rm",
        )
        d.line((m, self.px(82), w - m, self.px(82)), fill="#d1d6ce", width=self.px(2))
        paint_text(d, (m, self.px(107)), "三维透视", f["section"], self.ink)
        paint_text(
            d,
            (self.right_x, self.px(107)),
            "原片地图与检测轨迹",
            f["section"],
            self.ink,
        )
        out.paste(perspective, (m, self.top))
        d.rectangle((self.right_x, self.top, w - m, self.bottom), fill="#eaece5")
        fitted = ImageOps.contain(
            raw_image,
            (self.right_width, self.panel_height),
            method=Image.Resampling.BILINEAR,
        )
        x = self.right_x + (self.right_width - fitted.width) // 2
        y = self.top + (self.panel_height - fitted.height) // 2
        # Draw inside the resized map so coordinates stay aligned across letterboxing.
        sx, sy = fitted.width / raw_image.width, fitted.height / raw_image.height
        ink = ImageDraw.Draw(fitted)

        def projected(p):
            return (round(p[0] * sx), round(p[1] * sy))

        if len(reference) > 1:
            # Thin separated dashes keep coincident measured and reference paths distinguishable.
            for a, b in pairwise(reference):
                a, b = projected(a), projected(b)
                length = math.dist(a, b)
                for i in range(0, math.ceil(length), self.px(12) or 1):
                    j = min(length, i + self.px(6))
                    if length:
                        ink.line(
                            tuple(
                                (a[n] + (b[n] - a[n]) * t / length)
                                for t in (i, j)
                                for n in (0, 1)
                            ),
                            fill=self.reference,
                            width=max(1, self.px(2)),
                        )
        prev = None
        for p in history:
            if prev is not None and p is not None:
                ink.line(
                    (projected(prev), projected(p)),
                    fill=self.track,
                    width=max(2, self.px(3)),
                )
            prev = p
        if current is not None:
            cx, cy = projected(current)
            r = self.px(6)
            ink.ellipse(
                (cx - r, cy - r, cx + r, cy + r),
                fill=self.track,
                outline="white",
                width=max(1, self.px(2)),
            )
        out.paste(fitted, (x, y))
        y = self.bottom + self.px(23)

        def legend(x, color, text, dashed=False):
            if dashed:
                for step in (0, 12):
                    d.line(
                        (x + self.px(step), y, x + self.px(step + 8), y),
                        fill=color,
                        width=max(1, self.px(3)),
                    )
            else:
                d.line((x, y, x + self.px(22), y), fill=color, width=max(1, self.px(4)))
            paint_text(d, (x + self.px(30), y), text, f["small"], self.subtle)

        legend(m, self.track, "视频轨迹")
        if len(reference) > 1:
            legend(m + self.px(136), self.reference, "A* 离线对照", True)
        unit_text = "米" if unit == "m" else "像素"
        paint_text(
            d,
            (w - m, y),
            f"{'路线长度' if static else '已观测路程'}  {metric:.1f} {unit_text}",
            f["small"],
            self.ink,
            "rm",
        )
        paint_text(d, (m, self.bottom + self.px(75)), subtitle, f["body"], self.ink)
        bar_y = h - self.px(16)
        d.rectangle((m, bar_y, w - m, bar_y + self.px(3)), fill="#d1d6ce")
        d.rectangle(
            (
                m,
                bar_y,
                m + round((w - 2 * m) * min(1, stamp / max(0.001, duration))),
                bar_y + self.px(3),
            ),
            fill=self.track,
        )
        return out


class SourceFrames:
    def __init__(self, path, box):
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise ValueError(f"无法读取视频 {path}")
        self.box = box
        self.index = -1
        self.image = None

    def at(self, index):
        if index < self.index:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            self.index = index - 1
        if index > self.index + 24 and self.cap.set(cv2.CAP_PROP_POS_FRAMES, index):
            self.index = index - 1
        while self.index < index:
            ok, bgr = self.cap.read()
            if not ok:
                raise ValueError(f"原片第 {index + 1} 帧无法解码")
            self.index += 1
            if self.index == index:
                x, y, w, h = self.box
                self.image = Image.fromarray(
                    cv2.cvtColor(bgr[y : y + h, x : x + w], cv2.COLOR_BGR2RGB)
                )
        return self.image

    def close(self):
        self.cap.release()


def encoding(frames, destination, size, fps, ffmpeg, audio=None):
    w, h = size
    command = [
        encoder_path(ffmpeg),
        "-nostdin",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{w}x{h}",
        "-framerate",
        str(fps),
        "-i",
        "pipe:0",
        *(
            [
                "-i",
                str(audio),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:a",
                "aac",
                "-b:a",
                "160k",
            ]
            if audio
            else ["-an"]
        ),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(destination),
    ]
    with tempfile.TemporaryFile() as errors:
        proc = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=errors)
        try:
            for frame in frames:
                proc.stdin.write(frame.tobytes())
            proc.stdin.close()
            status = proc.wait()
        except (OSError, BrokenPipeError):
            proc.kill()
            proc.wait()
            errors.seek(0)
            message = errors.read().decode("utf-8", errors="replace")
            raise ValueError(message.strip() or "FFmpeg 编码失败") from None
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        if status:
            errors.seek(0)
            raise ValueError(errors.read().decode("utf-8", errors="replace").strip())


def publish_pair(files, replace_existing):
    # Serialize cooperating publishers and restore both previous files on failure.
    lock = files[0][1].with_suffix(".mp4.lock")
    try:
        handle = lock.open("x")
    except FileExistsError:
        raise ValueError(f"另一个导出占用了 {lock}，请选择其他文件名") from None
    handle.close()
    backups = []
    installed = []
    try:
        if not replace_existing and any(dest.exists() for _, dest in files):
            raise ValueError("渲染期间出现了同名输出，请换名")
        for temp, dest in files:
            if dest.exists():
                backup = temp.with_suffix(".previous")
                os.replace(dest, backup)
                backups.append((backup, dest))
        for temp, dest in files:
            os.replace(temp, dest)
            installed.append(dest)
    except BaseException:
        for dest in reversed(installed):
            dest.unlink(missing_ok=True)
        for backup, dest in reversed(backups):
            os.replace(backup, dest)
        raise
    else:
        for backup, _ in backups:
            backup.unlink(missing_ok=True)
    finally:
        lock.unlink(missing_ok=True)


@contextmanager
def output_staging(parent):
    # Inherit the destination folder ACL so published media can be opened by viewers.
    folder = parent / (".robot-view-" + uuid4().hex)
    folder.mkdir()
    try:
        yield folder
    finally:
        for name in ("video.mp4", "analysis.json", "mix.wav"):
            (folder / name).unlink(missing_ok=True)
        # If restoring a previous version failed, leave its backup available.
        if not any(folder.iterdir()):
            folder.rmdir()


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, help="固定俯视地图视频")
    p.add_argument(
        "--output", type=Path, required=True, help="输出 MP4，同目录保存同名 JSON"
    )
    p.add_argument("--roi", type=roi_value, help="地图矩形 x,y,w,h，以原片左上角为原点")
    p.add_argument(
        "--mode",
        choices=("auto", "marker", "trace"),
        default="auto",
        help="移动标记或画在图上的静态路线",
    )
    p.add_argument("--marker-color", help="机器人标记颜色，例如 #ed643d")
    p.add_argument("--trace-color", help="静态轨迹线颜色，例如 #758fa6")
    p.add_argument("--invert-map", action="store_true", help="用亮墙、暗地面提取障碍")
    p.add_argument(
        "--map-width-m", type=float, help="裁出地图的实际宽度（米），像素需等比例"
    )
    p.add_argument(
        "--sample-fps", type=float, default=10, help="每秒用于轨迹跟踪的帧数"
    )
    p.add_argument(
        "--style",
        choices=("story", "film", "analysis"),
        default="story",
        help="story：五章故事版（默认）；film：六镜头精简版；analysis：同步分析双视图",
    )
    p.add_argument("--fps", type=int, help="默认短片 24 fps，分析视图 15 fps")
    p.add_argument(
        "--duration", type=float, help="短片时长（秒），故事版默认 60，精简版默认 34"
    )
    p.add_argument(
        "--voice",
        choices=("auto", "required", "none"),
        default="auto",
        help="本机中文旁白，none 只保留声音设计",
    )
    p.add_argument("--silent", action="store_true", help="生成无声短片")
    p.add_argument("--narration", type=Path, help="已按成片剪好的自有旁白 WAV")
    p.add_argument(
        "--intro-video", type=Path, help="可选自有实拍片段，用作开场转入三维模型"
    )
    p.add_argument(
        "--outro-video", type=Path, help="可选自有实拍片段，故事版结尾从三维切回实拍"
    )
    p.add_argument(
        "--intro-seconds", type=float, default=2.0, help="故事版片头实拍时长，默认 2 秒"
    )
    p.add_argument(
        "--outro-seconds", type=float, default=2.5, help="故事版片尾实拍时长，默认 2.5 秒"
    )
    p.add_argument(
        "--drive",
        choices=("mecanum", "diff"),
        default="mecanum",
        help="故事版执行章的底盘示意：麦克纳姆四轮或差速两轮",
    )
    p.add_argument(
        "--control-hz", type=int, default=40, help="故事版执行章的示意控制频率"
    )
    p.add_argument("--no-music", action="store_true", help="故事版不加背景配乐")
    p.add_argument(
        "--preview",
        type=lambda v: [float(x) for x in v.split(",") if x.strip()],
        help="只导出这些秒数的 PNG 预览，例如 3,15,40，不生成视频",
    )
    p.add_argument(
        "--size", type=dimensions, help="默认短片 720x1280，分析视图 1280x720"
    )
    p.add_argument("--font", help="中文字体路径")
    p.add_argument("--ffmpeg", help="FFmpeg 可执行文件")
    p.add_argument("--no-reference", action="store_true", help="不绘制 A* 离线对照")
    p.add_argument("--force", action="store_true", help="覆盖已有成片和 JSON")
    return p.parse_args()


def run(args):
    story = args.style == "story" and args.mode != "trace"
    film = args.style in ("film", "story")
    args.size = args.size or ((720, 1280) if film else (1280, 720))
    args.fps = args.fps if args.fps is not None else (24 if film else 15)
    if not story and (args.outro_video or args.preview):
        raise ValueError("片尾实拍与 --preview 适用于 --style story")
    if story and not (1 <= args.control_hz <= 1000):
        raise ValueError("--control-hz 应在 1–1000 之间")
    if film:
        args.duration = (60.0 if story else 34.0) if args.duration is None else args.duration
        low = 30 if story else 12
        if not low <= args.duration <= 180:
            raise ValueError(f"该风格时长支持 {low}–180 秒")
        if args.narration and (args.silent or args.voice == "none"):
            raise ValueError("使用自有旁白时，请移除静音或关闭旁白选项")
        if args.silent and args.voice == "required":
            raise ValueError("静音与必须生成旁白不能同时使用")
        for asset in (args.narration, args.intro_video, args.outro_video):
            if asset and not asset.is_file():
                raise ValueError(f"找不到素材 {asset}")
    elif (
        args.duration is not None
        or args.narration
        or args.intro_video
        or args.voice != "auto"
    ):
        raise ValueError("旁白、片头和成片时长选项适用于 --style story 或 film")
    if not film and args.size[0] < args.size[1]:
        raise ValueError("双视图分析请使用横屏")
    output = args.output.resolve()
    source = args.input.resolve()
    json_path = output.with_suffix(".json")
    if not source.is_file():
        raise ValueError(f"找不到输入视频 {source}")
    if output.suffix.lower() != ".mp4" or output == source or json_path == source:
        raise ValueError("成片需要使用不同于输入的 MP4 路径")
    if output.is_dir() or json_path.is_dir():
        raise ValueError("输出目标与已有目录重名，请指定文件名")
    if not args.force and not args.preview and (output.exists() or json_path.exists()):
        raise ValueError("输出 MP4 或 JSON 已存在，请换名或使用 --force")
    if not (0 < args.sample_fps <= 60 and 1 <= args.fps <= 60):
        raise ValueError("采样率应在 (0,60] 之间，成片帧率应在 [1,60] 之间")
    if args.map_width_m is not None and not (
        math.isfinite(args.map_width_m) and args.map_width_m > 0
    ):
        raise ValueError("--map-width-m 需要有限的正数")
    layout = None if film else Layout(args.size, args.font)
    capture = load_analysis(source, args)
    box = capture["box"]
    samples = capture["times"]
    points = capture["points"]
    background = capture["background"]
    walls = capture["walls"]
    fps_source = capture["fps"]
    duration = capture["duration"]
    reader = SourceFrames(source, box)
    try:
        trace = args.mode == "trace" or (
            args.mode == "auto" and not any(p is not None for p in points)
        )
        if story and trace:
            # The story chapters need a moving robot; a drawn route uses the film edit.
            story = False
            if args.preview:
                raise ValueError("静态路线没有移动标记，--preview 仅适用于故事版")
        static_path = []
        branches = []
        observed = [p for p in points if p is not None]
        image_size = (box[2], box[3])
        cumulative, entries, metrics = report_for(
            samples, points, image_size, args.map_width_m
        )
        for entry, confidence in zip(entries, capture["confidence"]):
            entry["confidence"] = confidence
        if trace:
            last = reader.at(capture["last_index"])
            branches, endpoints, extent, hue = read_trace(
                np.asarray(last), args.trace_color
            )
            for branch in branches:
                if static_path:
                    static_path.append(None)
                static_path.extend(branch)
            scale = (
                args.map_width_m / image_size[0]
                if args.map_width_m is not None
                else 1.0
            )
            metrics = {
                "unit": "m" if args.map_width_m else "px",
                "line_length": round(extent * scale, 3),
                "time_order_known": False,
                "hue_opencv": hue,
            }
            entries = []
        else:
            if len(observed) < 2:
                raise ValueError(
                    "无法连续定位机器人。请裁出地图、指定标记颜色，或选择 --mode trace 读取路线。"
                )
            endpoints = [observed[0], observed[-1]]
        reference = []
        ref_note = "用户选择省略对照" if args.no_reference else "端点或可通行区域不足"
        if not args.no_reference and len(endpoints) == 2:
            reference, ref_note = reference_for(walls, endpoints)
        reference = [tuple(map(float, p)) for p in reference]
        unit_scale = args.map_width_m / image_size[0] if args.map_width_m else 1.0
        reference_length = (
            sum(math.dist(a, b) for a, b in pairwise(reference)) * unit_scale
            if reference
            else None
        )
        unit_text = "米" if args.map_width_m else "像素"
        if not film:
            perspective = Perspective(
                walls, background, size=(layout.left_width, layout.panel_height)
            )
            static_image = (
                perspective.render(static_path, None, reference) if trace else None
            )
        frame_count = max(1, round(duration * args.fps))

        def frames():
            for i in range(frame_count):
                stamp = (
                    (duration - 1 / fps_source)
                    if i == frame_count - 1
                    else min(duration, i / args.fps)
                )
                stamp = max(0.0, stamp)
                idx = max(0, bisect_right(samples, stamp + 1e-8) - 1)
                if trace:
                    frame = reader.at(
                        min(round(stamp * fps_source), capture["last_index"])
                    )
                    display = static_image
                    history = static_path
                    current = None
                    metric = metrics["line_length"]
                    if stamp < duration * 0.5:
                        subtitle = "将彩色线细化为中心线，可以保留弯道和分叉。"
                    else:
                        subtitle = "虚拟相机投影出地面与墙体。静态路线只给出形状，无法推算速度。"
                else:
                    frame = reader.at(capture["indices"][idx])
                    history = points[: idx + 1]
                    current = points[idx]
                    display = perspective.render(history, current, reference)
                    metric = cumulative[idx]
                    if current is None:
                        subtitle = "这一段没有可靠的位置观测，轨迹在此断开。"
                    elif stamp < duration * 0.33:
                        subtitle = "逐帧取机器人标记的轮廓中心，把连续的位置连成橙线。"
                    elif stamp < duration * 0.68:
                        subtitle = (
                            "把俯视图中的障碍沿高度方向拉伸，再把橙线投影到同一地面。"
                        )
                    elif reference:
                        subtitle = f"A* 在空闲网格中沿四个方向搜索，得到约 {reference_length:.1f} {unit_text}的对照路线。"
                    else:
                        subtitle = "累计路程只计算相邻且连续的观测，缺失区间留空。"
                yield layout.card(
                    display,
                    frame,
                    history,
                    current,
                    reference,
                    stamp,
                    duration,
                    metric,
                    metrics["unit"],
                    subtitle,
                    static=trace,
                )

        report = {
            "source": source.name,
            "source_size_px": capture["source_size"],
            "source_fps": fps_source,
            "duration_s": round(duration, 5),
            "map_roi_xywh_px": list(box),
            "mode": "static_trace" if trace else "marker_track",
            "coordinates": "ROI pixels, origin top-left, x right, y down",
            "tracking": capture["diagnostics"],
            "map_width_m": args.map_width_m,
            "algorithms": {
                "trajectory": (
                    "按色相分割路线，细化到中心线，在分叉处分段。"
                    if trace
                    else "结合背景差分或指定颜色提取紧凑轮廓，以轮廓质心记录位置。无法确定的采样保留为空。"
                ),
                "geometry": "按地图明暗提取障碍，以固定示意墙高拉伸，通过虚拟针孔相机作透视投影。",
                "comparison": "以含障碍像素的网格为不可通行区域，A* 按累计步数与到终点的曼哈顿距离排序，沿四邻域搜索。",
            },
            "metrics": metrics,
            "samples": entries,
            "static_polylines_xy_px": branches,
            "reference": {
                "method": "A* offline comparison",
                "status": ref_note,
                "length": round(reference_length, 3) if reference else None,
                "unit": metrics["unit"],
                "path_xy_px": reference,
            },
            "interpretation": [
                "三维透视使用二维地图与统一示意墙高，不含实测深度。",
                "A* 是本工具在提取地图上运行的对照，不代表原机器人的控制器。",
                "静态路线无速度和时序；移动轨迹缺失的位置不跨段计入距离。",
            ],
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        if story and args.preview:
            from story_film import render_story

            result = render_story(
                args, capture, reader, report, static_path, endpoints, output, encoding,
                preview=args.preview,
            )
            for path in result["preview"]:
                print(path)
            return
        with output_staging(output.parent) as tmp:
            video_tmp = Path(tmp) / "video.mp4"
            json_tmp = Path(tmp) / "analysis.json"
            if story:
                from story_film import render_story

                report["film"] = render_story(
                    args,
                    capture,
                    reader,
                    report,
                    static_path,
                    endpoints,
                    video_tmp,
                    encoding,
                )
                frame_count = report["film"]["frame_count"]
            elif film:
                from cinematic_film import render_film

                report["film"] = render_film(
                    args,
                    capture,
                    reader,
                    report,
                    static_path,
                    endpoints,
                    video_tmp,
                    encoding,
                )
                frame_count = report["film"]["frame_count"]
            else:
                encoding(frames(), video_tmp, args.size, args.fps, args.ffmpeg)
            json_tmp.write_text(
                json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
                encoding="utf-8",
            )
            publish_pair(((video_tmp, output), (json_tmp, json_path)), args.force)
        print(f"{report['mode']} | {frame_count} frames | {output}\n{json_path}")
    finally:
        reader.close()


def load_analysis(source, args):
    data = analyze_video(
        source,
        roi=args.roi,
        marker_color=args.marker_color,
        sample_fps=args.sample_fps,
        invert=args.invert_map,
        track=args.mode != "trace",
    )
    samples = data.samples
    points = [
        None if s.x is None or s.y is None else (float(s.x), float(s.y))
        for s in samples
    ]
    count = int(data.summary["frame_count"])
    return {
        "box": data.roi,
        "times": [s.t for s in samples],
        "points": points,
        "indices": [min(count - 1, round(s.t * data.fps)) for s in samples],
        "confidence": [s.confidence for s in samples],
        "duration": data.duration,
        "fps": data.fps,
        "source_size": list(data.frame_size),
        "last_index": count - 1,
        "diagnostics": data.summary,
        "background": cv2.cvtColor(data.background_bgr, cv2.COLOR_BGR2RGB),
        "walls": data.walls,
    }


def reference_for(walls, endpoints):
    density = float(np.mean(walls))
    if density > 0.88 or density < 0.0001:
        return [], "障碍图缺少可辨识的墙或可通行区域"
    path = plan_reference(walls, *endpoints)
    return (
        (path, "已在提取地图上求解")
        if len(path) > 1
        else ([], "端点不在同一可通行区域或未找到连通路线")
    )


if __name__ == "__main__":
    try:
        run(parse_args())
    except (ValueError, OSError, cv2.error) as exc:
        print(f"视频处理失败：{exc}", file=sys.stderr)
        sys.exit(2)
